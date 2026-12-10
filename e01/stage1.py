"""Stage 1 neural feasibility (round 19): B11 (8 bits, privileged decision-class supervision) and B10 (10 bits, feature-predictive).

Declared protocol: research/experiments/E01/m2/stage1_protocol.md (committed before execution). Development units only: the
12 held-out units are never enumerated here. One seed per condition, fixed step limits, no validation-based selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX

from . import distractors as D
from . import e0
from . import inference as I
from . import split as SP
from . import world as W

LIB = (("cyc", (2, 2, 2), 3), ("cyc", (1,), 1), ("cyc", (2,), 1))    # cyc222x3+cyc1x1+cyc2x1, D_dist = 1 bit
DST = D.states(LIB)
HOR = W.H
NACT = 7
STEPS = dict(B11=3000, B10=3000)           # declared before execution
BATCH, LR, WD, CLIP, NCAND = 32, 2e-3, 1e-4, 1.0, 16
CAP_CPU_S, CAP_GPU_S = 3 * 3600, 3600
NK = (5, 5, 3, 3)                           # carry, front key, front floor, distractor symbol
UTIL = I.UTILITIES_OBS
KEY_IDX, TILE_IDX, KEY_T, FLOOR_T = e0.KEY_IDX, e0.TILE_IDX, e0.KEY_T, e0.FLOOR_T


# ---------------- development data (train and validation units only) ----------------

def build_dev():
    bank = W.structured_bank()
    HL = W.HIDDEN_LAYOUTS
    T = W.script_length(HL)
    scripts = {f"{L.name}/{n}": W.build_script(L, n, T) for L in HL for n in L.paths}
    by_name = {L.name: L for L in HL}
    configs = [(f"{L.name}/{n}", za, zb, zq, zt) for L in HL for n in L.paths for za in W.KEY_COLOURS for zb in W.KEY_COLOURS
               if SP.split_of((L.name, za, zb)) != "test" for zq in W.TILE_COLOURS for zt in W.TILE_COLOURS]
    R, K, F = len(configs), len(bank), len(W.FEATURE_NAMES)
    actions = np.zeros((R, T), dtype=np.int64)
    obs_keys = np.zeros((R, T + 1), dtype=np.uint64)
    fut = np.zeros((R, K), dtype=np.uint64)
    Y = np.zeros((R, K, F), dtype=np.int8)
    base = np.zeros((R, T + 1, 7, 7, 3), dtype=np.uint8)
    lab = np.zeros((R, K, HOR, 3), dtype=np.uint8)
    for i, (n, za, zb, zq, zt) in enumerate(configs):
        actions[i] = scripts[n]
        env, imgs = W.explore(by_name[n.split("/")[0]], (za, zb, zq, zt), scripts[n])
        base[i] = np.stack(imgs)
        obs_keys[i] = [I._h(im.tobytes()) for im in imgs]
        for k, seq in enumerate(bank):
            fi, feat, _, _ = W.run_candidate(env, seq)
            fut[i, k] = I._h(*[im.tobytes() for im in fi])
            Y[i, k] = feat
            for j, im in enumerate(fi):
                c, f = im[3, 6], im[3, 5]
                lab[i, k, j] = (KEY_IDX.index(c[1]) if c[0] == KEY_T else 4, KEY_IDX.index(f[1]) if f[0] == KEY_T else 4,
                                TILE_IDX.index(f[1]) if f[0] == FLOOR_T else 2)
    S = I.Support(by_name, T, bank, scripts, configs, actions, obs_keys, fut, Y, None, None, None)
    units = [(c[0].split("/")[0], c[1], c[2]) for c in configs]
    return S, base, lab, units


def build_dev_cached(path="checkpoints_stage1/dev_cache.pkl"):
    """Deterministic derived data (simulator rollouts of development units); a crash must not cost another 11 CPU-minutes."""
    import pickle
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    out = build_dev()
    pickle.dump(out, open(path, "wb"))
    return out


def tiles():
    out = []
    for s in range(3):
        cell = (OBJECT_TO_IDX["ball"], COLOR_TO_IDX[D.SYMBOL_COLOURS[s]], 0)
        out.append(np.transpose(e0._tile(cell, False, True), (2, 0, 1)))
    return np.stack(out)                      # (3, 3, 8, 8) uint8


def render_all(base):
    R, T1 = base.shape[:2]
    rgb = np.zeros((R, T1, 3, 56, 56), dtype=np.uint8)
    for i in range(R):
        for t in range(T1):
            rgb[i, t] = np.transpose(e0.render_rgb(base[i, t]), (2, 0, 1))
    return rgb


def revealed_sets(S):
    """Per exploration script: which of (za, zb) its histories identify. A factor is unrevealed for a script if it varies
    inside ANY history group of the training support (same actions and same observations)."""
    rev = {}
    for _, idx in I.groups(I.hist_keys(S)).items():
        scr = S.configs[idx[0]][0]
        r = rev.setdefault(scr, [True, True])
        for f in (0, 1):
            if len({S.configs[i][1 + f] for i in idx}) > 1:
                r[f] = False
    return rev


class Split:
    def set_classes(self, rev):
        """Support-independent privileged decision class: (layout, za if the history reveals it, zb if it reveals it)."""
        self.cls_tuple = [] if rev is None else [(c[0].split('/')[0], c[1] if rev[c[0]][0] else None, c[2] if rev[c[0]][1] else None) for c in self.S.configs]

    def __init__(self, S, base_rgb, lab, units, idx, device, name, rev=None):
        self.name, self.idx = name, np.array(idx)
        self.S = I.subset_configs(S, idx)
        self.units = [units[i] for i in idx]
        self.rgb = torch.from_numpy(base_rgb[idx]).to(device)
        self.act = torch.from_numpy(self.S.actions).to(device)
        self.lab = torch.from_numpy(lab[idx]).to(device)
        self.U = I.utility_tables(self.S, UTIL)                       # (G, R, K) realised utilities
        self.orc = I.oracles(self.S, self.U)
        self.R = self.S.R
        self.bayes_tuple = [tuple(int(x) for x in self.orc["choices"]["h"][:, r]) for r in range(self.R)]   # support-dependent: reported only
        self.set_classes(rev)
        T = self.S.T
        ap = torch.full((self.R, T + 1), NACT, dtype=torch.long)
        ap[:, 1:] = torch.from_numpy(self.S.actions)
        self.aprev = ap.to(device)


# ---------------- model ----------------

class Core(nn.Module):
    def __init__(self, d, L):
        super().__init__()
        self.enc = e0.Encoder([], width=128)
        self.cell = nn.GRUCell(128 + NACT + 1, d)
        self.d, self.L = d, L

    def quant(self, z):
        u = (torch.tanh(z) + 1) / 2 * (self.L - 1)
        return (u + (torch.round(u) - u).detach()) / (self.L - 1) * 2 - 1, torch.round(u).long()

    def step(self, e, aprev, h):
        return self.quant(self.cell(torch.cat([e, Fn.one_hot(aprev, NACT + 1).float()], 1), h))

    def forward(self, frames, aprev):
        B, T1 = frames.shape[:2]
        e = self.enc.embed(frames.flatten(0, 1)).view(B, T1, -1)
        h = torch.zeros(B, self.d, device=frames.device)
        codes = []
        for t in range(T1):
            h, c = self.step(e[:, t], aprev[:, t], h)
            codes.append(c)
        return h, torch.stack(codes, 1), e


class B11Net(nn.Module):
    def __init__(self, d, L, ncls):
        super().__init__()
        self.core = Core(d, L)
        self.head = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, ncls))


class B10Net(nn.Module):
    def __init__(self, d, L):
        super().__init__()
        self.core = Core(d, L)
        self.emb = nn.Embedding(NACT, 16)
        self.mlp = nn.Sequential(nn.Linear(d + HOR * 16, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, HOR * sum(NK)))

    def head(self, h, cand):                                # h (B, d) code values, cand (B, C, H): the head sees only these
        B, C, _ = cand.shape
        x = torch.cat([h[:, None].expand(B, C, -1), self.emb(cand).flatten(2)], 2)
        return self.mlp(x).view(B, C, HOR, sum(NK))


def frames_of(sp, idx, ds, tl, sym):
    f = sp.rgb[idx].float() / 255.0
    T1 = f.shape[1]
    f[:, :, :, 0:8, 0:8] = tl[sym[ds][:, :T1]]
    return f


def components(logits):
    out, o = [], 0
    for k in NK:
        out.append(logits[..., o:o + k]); o += k
    return out


def loss_b10(logits, labels):                               # labels (B, C, H, 4)
    tot = 0.0
    for q, (lg, k) in enumerate(zip(components(logits), NK)):
        tot = tot + Fn.cross_entropy(lg.reshape(-1, k), labels[..., q].reshape(-1)) / math.log(k)
    return tot / len(NK)


# ---------------- training ----------------

def train(kind, model, tr, device, steps, seed, tl, sym, bankT, cls_id, log):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    T = tr.S.T
    ycls = torch.tensor([cls_id[t] for t in tr.cls_tuple], device=device)
    model.train()
    t0, c0 = time.time(), time.process_time()
    for step in range(steps):
        idx = torch.randint(0, tr.R, (BATCH,), generator=g).to(device)
        ds = torch.randint(0, len(DST), (BATCH,), generator=g).to(device)
        h, codes, _ = model.core(frames_of(tr, idx, ds, tl, sym), tr.aprev[idx])
        if kind == "B11":
            lg = model.head(h)
            loss = Fn.cross_entropy(lg, ycls[idx])
            acc = float((lg.argmax(1) == ycls[idx]).float().mean())
        else:
            k = torch.randint(0, bankT.shape[0], (BATCH, NCAND), generator=g).to(device)
            lab = tr.lab[idx[:, None], k].long()                                    # (B, C, H, 3)
            dl = sym[ds][:, T + 1:T + 1 + HOR][:, None, :].expand(BATCH, NCAND, HOR)
            loss = loss_b10(model.head(h, bankT[k]), torch.cat([lab, dl[..., None]], 3))
            acc = float("nan")
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step(); sched.step()
        if step % 100 == 0 or step == steps - 1:
            log.append(dict(step=step, loss=round(float(loss), 5), batch_acc=acc))
    if device.type == "mps":
        torch.mps.synchronize()
    model.eval()
    return dict(wall_seconds=round(time.time() - t0, 1), cpu_seconds=round(time.process_time() - c0, 1))


# ---------------- evaluation ----------------

@torch.no_grad()
def encode_rows(model, sp, device, tl, sym, bs=100):
    """Codes and code values for every (configuration, distractor state) row of a split."""
    hs, cs, rows = [], [], []
    for ds_i in range(len(DST)):
        for i0 in range(0, sp.R, bs):
            idx = torch.arange(i0, min(sp.R, i0 + bs), device=device)
            ds = torch.full((len(idx),), ds_i, device=device)
            h, codes, _ = model.core(frames_of(sp, idx, ds, tl, sym), sp.aprev[idx])
            hs.append(h.cpu()); cs.append(codes[:, -1].cpu())
            rows += [(int(i), ds_i) for i in idx.cpu()]
    return torch.cat(hs), torch.cat(cs).numpy(), np.array(rows)


def code_tuple(c):
    return tuple(int(x) for x in c)


def partition_value(codes, cfg, U):
    """Exact Bayes value of the partition of (config, ds) rows by code, on U (G,R,K): per code, per objective, best candidate."""
    G = U.shape[0]
    groups = {}
    for n, c in enumerate(codes):
        groups.setdefault(code_tuple(c), []).append(cfg[n])
    tot = 0.0
    for idx in groups.values():
        s = U[:, idx, :].sum(1)                               # (G, K)
        tot += float(s.max(1).sum())
    return tot / (len(codes) * G), len(groups)


def evaluate_b11(model, tr, va, device, tl, sym, cls_id, seed_note):
    out = {}
    htr, ctr, rtr = encode_rows(model, tr, device, tl, sym)
    hva, cva, rva = encode_rows(model, va, device, tl, sym)
    G = tr.U.shape[0]
    table = {}
    grp = {}
    for n, c in enumerate(ctr):
        grp.setdefault(code_tuple(c), []).append(rtr[n, 0])
    for c, idx in grp.items():
        table[c] = tr.U[:, idx, :].sum(1).argmax(1)           # (G,) best candidate per objective for this code
    fallback = tr.U.sum(1).argmax(1)
    def readout(U, codes, rows):
        vals, fb = [], 0
        for n, c in enumerate(codes):
            ch = table.get(code_tuple(c))
            if ch is None:
                ch, fb = fallback, fb + 1
            vals.append([U[g, rows[n, 0], ch[g]] for g in range(G)])
        return np.array(vals, dtype=float), fb / len(codes)
    vr_tr, fb_tr = readout(tr.U, ctr, rtr)
    vr_va, fb_va = readout(va.U, cva, rva)
    f = lambda x: float(x)
    V = lambda o: {k: f(o[k]) for k in ("V_s", "V_h", "V_o")}
    ov_tr, ov_va = V(tr.orc), V(va.orc)
    out["oracle_train_support"], out["oracle_val_support"] = ov_tr, ov_va
    out["EVM_val"] = ov_va["V_h"] - ov_va["V_o"]
    out["EVM_train"] = ov_tr["V_h"] - ov_tr["V_o"]
    vtr_code, ntr_codes = partition_value(ctr, rtr[:, 0], tr.U)
    vva_code, nva_codes = partition_value(cva, rva[:, 0], va.U)
    out["readout_value"] = dict(train=float(vr_tr.mean()), val=float(vr_va.mean()))
    out["code_partition_value"] = dict(train_support=vtr_code, validation_only=vva_code)
    for nm, ov, rv, cv, evm in (("train", ov_tr, float(vr_tr.mean()), vtr_code, out["EVM_train"]), ("val", ov_va, float(vr_va.mean()), vva_code, out["EVM_val"])):
        out[f"recovery_{nm}"] = dict(readout=(rv - ov["V_o"]) / evm if evm > 0 else None, code_partition=(cv - ov["V_o"]) / evm if evm > 0 else None,
                                     regret=ov["V_h"] - rv, representation_loss=ov["V_h"] - cv, readout_loss=cv - rv)
    out["codes"] = dict(distinct_train=ntr_codes, distinct_val=nva_codes, capacity_2_pow_B=int(model.core.L ** model.core.d),
                        unseen_code_fraction_val=fb_va, readout_fallback_fraction_val=fb_va, readout_fallback_fraction_train=fb_tr)
    # decision-class accuracy and coverage
    with torch.no_grad():
        pred = model.head(hva.to(device)).argmax(1).cpu().numpy()
    vcls = np.array([cls_id.get(va.cls_tuple[r], -1) for r, _ in rva])
    out["decision_class"] = dict(train_classes=len(cls_id), val_classes=len(set(va.cls_tuple)),
                                 val_config_coverage_by_train_classes=float(np.mean([t in cls_id for t in va.cls_tuple])),
                                 val_classes_unseen_in_train=sorted({str(t) for t in va.cls_tuple if t not in cls_id}),
                                 accuracy_val=float((pred == vcls).mean()),
                                 accuracy_val_on_seen_classes=float((pred == vcls)[vcls >= 0].mean()) if (vcls >= 0).any() else None)
    ptr = model.head(htr.to(device)).argmax(1).cpu().numpy()
    ytr = np.array([cls_id[tr.cls_tuple[r]] for r, _ in rtr])
    out["decision_class"]["accuracy_train"] = float((ptr == ytr).mean())
    # per unit: realised utility of the readout vs oracle choices
    per = {}
    ch_h, ch_o = va.orc["choices"]["h"], va.orc["choices"]["o"]
    for u in sorted(set(va.units)):
        cfgs = [r for r in range(va.R) if va.units[r] == u]
        mask = np.isin(rva[:, 0], cfgs)
        ru = float(vr_va[mask].mean())
        vh = float(np.mean([[va.U[g, r, ch_h[g, r]] for g in range(G)] for r in cfgs]))
        vo = float(np.mean([[va.U[g, r, ch_o[g, r]] for g in range(G)] for r in cfgs]))
        per["/".join(u)] = dict(readout=ru, V_h=vh, V_o=vo)
    out["per_unit_val"] = per
    out["_codes_val"], out["_rows_val"] = cva, rva
    return out


@torch.no_grad()
def evaluate_b10(model, tr, va, device, tl, sym, bankT, bank, seed):
    out = {}
    T = va.S.T
    hva, cva, rva = encode_rows(model, va, device, tl, sym)
    htr, ctr, rtr = encode_rows(model, tr, device, tl, sym)
    G = va.U.shape[0]
    Kb = bankT.shape[0]
    # naive predictor from training configurations (state-free): per (candidate, step, target) marginal, add-0.5 smoothing
    labtr = tr.lab.cpu().numpy()                                           # (R, K, H, 3)
    nk = (5, 5, 3)
    naive = []
    for q in range(3):
        cnt = np.zeros((Kb, HOR, nk[q]))
        for c in range(nk[q]):
            cnt[..., c] = (labtr[..., q] == c).sum(0)
        naive.append((cnt + 0.5) / (cnt + 0.5).sum(-1, keepdims=True))
    dsyms = np.stack([[D.symbol(LIB, s, T + 1 + j) for j in range(HOR)] for s in DST])      # (5, H)
    cnt = np.zeros((HOR, 3))
    for j in range(HOR):
        for c in range(3):
            cnt[j, c] = (dsyms[:, j] == c).sum()
    naive_d = (cnt + 0.5) / (cnt + 0.5).sum(-1, keepdims=True)
    labva = va.lab.cpu().numpy()
    ce_model = [0.0] * 4
    ce_naive = [0.0] * 4
    n = 0
    chunk = 100
    probs_final = np.zeros((len(rva), Kb, 5), dtype=np.float32)
    for a in range(0, len(rva), chunk):
        sel = np.arange(a, min(len(rva), a + chunk))
        h = hva[sel].to(device)
        lg = model.head(h, bankT[None].expand(len(sel), -1, -1))           # (n, K, H, 16)
        comps = components(lg)
        cfg = rva[sel, 0]
        dsi = rva[sel, 1]
        for q in range(4):
            lp = torch.log_softmax(comps[q], -1).cpu().numpy()             # (n, K, H, k)
            if q < 3:
                y = labva[cfg][:, :, :, q].astype(np.int64)                                  # (n, K, H)
                ce_model[q] += float(-np.take_along_axis(lp, y[..., None], -1).sum())
                ce_naive[q] += float(-np.log(np.take_along_axis(np.broadcast_to(naive[q][None], (len(sel),) + naive[q].shape), y[..., None], -1)).sum())
            else:
                y = dsyms[dsi][:, None, :].repeat(Kb, 1)                    # (n, K, H)
                ce_model[q] += float(-np.take_along_axis(lp, y[..., None], -1).sum())
                ce_naive[q] += float(-np.log(naive_d[np.arange(HOR)[None, None, :], y]).sum())
        probs_final[sel] = torch.softmax(comps[0][:, :, -1], -1).cpu().numpy()
        n += len(sel) * Kb * HOR
    ks = NK
    out["val_cross_entropy_normalised"] = dict(model=float(np.mean([ce_model[q] / n / math.log(ks[q]) for q in range(4)])),
                                               naive=float(np.mean([ce_naive[q] / n / math.log(ks[q]) for q in range(4)])),
                                               per_target_model={nm: ce_model[q] / n / math.log(ks[q]) for q, nm in enumerate(("carry", "front_key", "front_floor", "distractor"))},
                                               per_target_naive={nm: ce_naive[q] / n / math.log(ks[q]) for q, nm in enumerate(("carry", "front_key", "front_floor", "distractor"))})
    # downstream decisions from predicted final carried-item distribution
    Ucol = np.array([[float(UTIL[g_name](np.eye(5, dtype=int)[c][:5].tolist() if c < 4 else [0, 0, 0, 0, 0])) for c in range(5)] for g_name in UTIL])   # (G, 5)
    eu = np.einsum("nkc,gc->ngk", probs_final, Ucol)
    ch = eu.argmax(2)                                                         # (n, G)
    vals = np.array([[va.U[g, rva[n_, 0], ch[n_, g]] for g in range(G)] for n_ in range(len(rva))], dtype=float)
    # naive (state-free) decision: carry marginal of the naive predictor at the final step
    nv_eu = np.einsum("kc,gc->gk", naive[0][:, -1, :], Ucol)
    nch = nv_eu.argmax(1)
    nvals = np.array([[va.U[g, rva[n_, 0], nch[g]] for g in range(G)] for n_ in range(len(rva))], dtype=float)
    ov = {k: float(va.orc[k]) for k in ("V_s", "V_h", "V_o")}
    evm = ov["V_h"] - ov["V_o"]
    out["oracle_val_support"], out["EVM_val"] = ov, evm
    out["downstream_value_val"] = dict(model_readout=float(vals.mean()), naive_state_free=float(nvals.mean()),
                                       recovery_of_memory_value=(float(vals.mean()) - ov["V_o"]) / evm if evm > 0 else None,
                                       regret_vs_V_h=ov["V_h"] - float(vals.mean()))
    vva_code, nva = partition_value(cva, rva[:, 0], va.U)
    vtr_code, ntr = partition_value(ctr, rtr[:, 0], tr.U)
    otr = {k: float(tr.orc[k]) for k in ("V_s", "V_h", "V_o")}
    out["code_partition_value"] = dict(train_support=vtr_code, validation_only=vva_code,
                                       recovery_validation_only=(vva_code - ov["V_o"]) / evm if evm > 0 else None,
                                       recovery_train_support=(vtr_code - otr["V_o"]) / (otr["V_h"] - otr["V_o"]))
    out["codes"] = dict(distinct_train=ntr, distinct_val=nva, capacity_2_pow_B=int(model.core.L ** model.core.d))
    # train cross-entropy on a random subset for the train-versus-validation comparison
    rng = np.random.default_rng(0)
    sel = rng.choice(len(rtr), 400, replace=False)
    ce = [0.0] * 3
    cntn = 0
    labtr_t = labtr
    for a in range(0, len(sel), 100):
        s2 = sel[a:a + 100]
        lg = model.head(htr[s2].to(device), bankT[None].expand(len(s2), -1, -1))
        comps = components(lg)
        for q in range(3):
            lp = torch.log_softmax(comps[q], -1).cpu().numpy()
            y = labtr_t[rtr[s2, 0]][:, :, :, q]
            ce[q] += float(-np.take_along_axis(lp, y[..., None], -1).sum())
        cntn += len(s2) * Kb * HOR
    out["train_cross_entropy_normalised_first3_targets"] = float(np.mean([ce[q] / cntn / math.log(nk[q]) for q in range(3)]))
    out["_codes_val"] = cva
    return out


# ---------------- checks ----------------

@torch.no_grad()
def capacity_checks(model, sp_list, device, tl, sym):
    res = {}
    allc = []
    for sp in sp_list:
        _, c, _ = encode_rows(model, sp, device, tl, sym)
        allc.append(c)
    allc = np.concatenate(allc)
    res["distinct_codes_dev_rows"] = len({code_tuple(c) for c in allc})
    res["capacity_2_pow_B"] = int(model.core.L ** model.core.d)
    res["within_capacity"] = res["distinct_codes_dev_rows"] <= res["capacity_2_pow_B"]
    res["code_values_on_grid"] = bool(set(np.unique(allc)).issubset(set(range(model.core.L))))
    # code-only replay: recompute step t from the previous QUANTISED code, the frame embedding and the action only
    sp = sp_list[0]
    idx = torch.arange(0, min(64, sp.R), device=device)
    ds = torch.zeros(len(idx), dtype=torch.long, device=device)
    h, codes, e = model.core(frames_of(sp, idx, ds, tl, sym), sp.aprev[idx])
    L = model.core.L
    bad = 0
    tot = 0
    for t in range(1, codes.shape[1]):
        h_prev = codes[:, t - 1].float() / (L - 1) * 2 - 1
        _, c2 = model.core.step(e[:, t], sp.aprev[idx][:, t], h_prev)
        bad += int((c2 != codes[:, t]).any(1).sum())
        tot += len(idx)
    res["code_only_replay_mismatches"] = bad
    res["code_only_replay_checked"] = tot
    z = torch.randn(2000, model.core.d, device=device) * 2
    u = (torch.tanh(z) + 1) / 2 * (L - 1)
    near = torch.round(u) + (u - torch.round(u)) * 0.5
    res["bin_perturbation_invariant"] = bool((torch.round(near) == torch.round(u)).all())
    return res


def device_consistency(tr, tl_np, sym_np, bankT_np, cls_id, steps=20):
    """CPU versus MPS on identical initial weights and identical batches."""
    out = dict(mps_available=bool(torch.backends.mps.is_available()))
    if not out["mps_available"]:
        return out
    res = {}
    models, batches = {}, None
    for dev in ("cpu", "mps"):
        d = torch.device(dev)
        torch.manual_seed(123)
        m = B11Net(4, 4, len(cls_id)).to(d)
        models[dev] = m
    # same initial weights
    models["mps"].load_state_dict({k: v.to("mps") for k, v in models["cpu"].state_dict().items()})
    g = torch.Generator().manual_seed(5)
    idx = torch.randint(0, tr["R"], (BATCH,), generator=g)
    ds = torch.randint(0, len(DST), (BATCH,), generator=g)
    outs = {}
    for dev in ("cpu", "mps"):
        d = torch.device(dev)
        sp = tr["views"][dev]
        sym = torch.from_numpy(sym_np).to(d)
        tl = torch.from_numpy(tl_np).float().to(d) / 255.0
        h, codes, _ = models[dev].core(frames_of(sp, idx.to(d), ds.to(d), tl, sym), sp.aprev[idx.to(d)])
        outs[dev] = (models[dev].head(h).detach().cpu(), codes.cpu())
    res["max_abs_logit_diff"] = float((outs["cpu"][0] - outs["mps"][0]).abs().max())
    res["code_agreement"] = float((outs["cpu"][1] == outs["mps"][1]).float().mean())
    # short training loss comparison
    losses = {}
    ycls = {dev: torch.tensor([cls_id[t] for t in tr["cls_tuple"]], device=dev) for dev in ("cpu", "mps")}
    for dev in ("cpu", "mps"):
        d = torch.device(dev)
        sp = tr["views"][dev]
        sym = torch.from_numpy(sym_np).to(d)
        tl = torch.from_numpy(tl_np).float().to(d) / 255.0
        m = B11Net(4, 4, len(cls_id)).to(d)
        m.load_state_dict({k: v.to(d) for k, v in models["cpu"].state_dict().items()})
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        g = torch.Generator().manual_seed(9)
        ls = []
        m.train()
        for _ in range(steps):
            ix = torch.randint(0, sp.R, (BATCH,), generator=g).to(d)
            dss = torch.randint(0, len(DST), (BATCH,), generator=g).to(d)
            h, _, _ = m.core(frames_of(sp, ix, dss, tl, sym), sp.aprev[ix])
            loss = Fn.cross_entropy(m.head(h), ycls[dev][ix])
            opt.zero_grad(); loss.backward(); opt.step()
            ls.append(float(loss.detach()))
        losses[dev] = float(np.mean(ls[-5:]))
    res["loss_last5_cpu"], res["loss_last5_mps"] = losses["cpu"], losses["mps"]
    res["loss_relative_difference"] = abs(losses["cpu"] - losses["mps"]) / max(losses["cpu"], 1e-9)
    res["passes"] = res["max_abs_logit_diff"] <= 5e-3 and res["code_agreement"] >= 0.999 and res["loss_relative_difference"] <= 0.10
    out.update(res)
    return out


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/experiments/E01/m2/stage1")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0, c0 = time.time(), time.process_time()
    res = dict(protocol="research/experiments/E01/m2/stage1_protocol.md", torch=torch.__version__, threads=torch.get_num_threads(),
               steps=STEPS if not a.smoke else dict(B11=30, B10=30), smoke=a.smoke, library="cyc222x3+cyc1x1+cyc2x1",
               manifest_sha256_test_units=json.load(open("research/experiments/E01/m2/split_manifest.json"))["sha256_test_units"])
    man_path = "research/experiments/E01/m2/split_manifest.json"
    assert SP.verify_manifest(man_path)
    S, base, lab, units = build_dev_cached()
    test_units = {tuple(u) for u in json.load(open(man_path))["units"]["test"]}
    assert not (set(units) & test_units), "a held-out unit was enumerated"
    res["test_units_enumerated"] = 0
    res["build_seconds"] = round(time.time() - t0, 1)
    rgb = render_all(base)
    tl_np, bank = tiles(), S.bank
    T = S.T
    sym_np = np.array([[D.symbol(LIB, s, t) for t in range(T + 1 + HOR)] for s in DST])
    tr_idx = [i for i, u in enumerate(units) if SP.split_of(u) == "train"]
    va_idx = [i for i, u in enumerate(units) if SP.split_of(u) == "val"]
    assert not {units[i] for i in tr_idx} & {units[i] for i in va_idx}
    res["data"] = dict(train_units=len({units[i] for i in tr_idx}), val_units=len({units[i] for i in va_idx}), train_configs=len(tr_idx),
                       val_configs=len(va_idx), T=T, K=len(bank), H=HOR)
    # tile paste equals the E0/MiniGrid overlay render
    im0 = base[0, 3]
    chk = all(np.array_equal(np.transpose(e0.render_rgb(D.overlay(im0, [s_])), (2, 0, 1)), _pasted(rgb[0, 3], tl_np, s_)) for s_ in range(3))
    res["overlay_paste_equals_render"] = bool(chk)
    mps_ok = torch.backends.mps.is_available() and a.device in ("auto", "mps")
    dev_cpu = torch.device("cpu")
    tr_c = Split(S, rgb, lab, units, tr_idx, dev_cpu, "train")
    rev = revealed_sets(tr_c.S)
    res["revealed_by_script"] = {k: v for k, v in rev.items()}
    tr_c.set_classes(rev)
    va_c = Split(S, rgb, lab, units, va_idx, dev_cpu, "val", rev)
    res["oracles"] = dict(train=dict(V_s=float(tr_c.orc["V_s"]), V_h=float(tr_c.orc["V_h"]), V_o=float(tr_c.orc["V_o"])),
                          val=dict(V_s=float(va_c.orc["V_s"]), V_h=float(va_c.orc["V_h"]), V_o=float(va_c.orc["V_o"])))
    cls_tuples = sorted(set(tr_c.cls_tuple), key=repr)
    cls_id = {t: i for i, t in enumerate(cls_tuples)}
    res["decision_classes_train"] = len(cls_id)
    res["bayes_tuple_classes"] = dict(train=len(set(tr_c.bayes_tuple)), val=len(set(va_c.bayes_tuple)), val_configs_in_train_tuples=float(np.mean([t in set(tr_c.bayes_tuple) for t in va_c.bayes_tuple])))
    bank_np = np.array(bank, dtype=np.int64)
    use = "cpu"
    cons = dict(skipped=True)
    if mps_ok:
        dm = torch.device("mps")
        tr_m = Split(S, rgb, lab, units, tr_idx, dm, "train", rev)
        cons = device_consistency(dict(R=tr_c.R, cls_tuple=tr_c.cls_tuple, views=dict(cpu=tr_c, mps=tr_m)), tl_np, sym_np, bank_np, cls_id)
        if cons.get("passes"):
            use = "mps"
    res["device_consistency"] = cons
    res["device_used"] = use if a.device == "auto" else a.device
    dev = torch.device(res["device_used"])
    tr = tr_c if dev.type == "cpu" else tr_m
    va = va_c if dev.type == "cpu" else Split(S, rgb, lab, units, va_idx, dev, "val", rev)
    tl = torch.from_numpy(tl_np).float().to(dev) / 255.0
    sym = torch.from_numpy(sym_np).to(dev)
    bankT = torch.from_numpy(bank_np).to(dev)
    steps = res["steps"]
    # ---- B11
    os.makedirs("checkpoints_stage1", exist_ok=True)
    models = {}
    for kind, d_, L_ in (("B11", 4, 4), ("B10", 5, 4)):
        torch.manual_seed(0)
        m = (B11Net(d_, L_, len(cls_id)) if kind == "B11" else B10Net(d_, L_)).to(dev)
        log = []
        tm = train(kind, m, tr, dev, steps[kind], 0, tl, sym, bankT, cls_id, log)
        ck = f"checkpoints_stage1/{kind}_s0{'_smoke' if a.smoke else ''}.pt"
        torch.save(m.state_dict(), ck)
        r = dict(kind=kind, bits=d_ * int(math.log2(L_)), d=d_, levels=L_, parameters=e0.n_params(m), train=tm, curve=log, checkpoint=ck,
                 checkpoint_sha256=hashlib.sha256(open(ck, "rb").read()).hexdigest(), device=str(dev))
        if kind == "B11":
            ev = evaluate_b11(m, tr, va, dev, tl, sym, cls_id, "")
        else:
            ev = evaluate_b10(m, tr, va, dev, tl, sym, bankT, bank, 0)
        ev.pop("_codes_val", None); ev.pop("_rows_val", None)
        r["eval"] = ev
        r["checks"] = capacity_checks(m, [tr, va], dev, tl, sym)
        r["checks"]["forward_interface"] = "Core.forward(frames, aprev)"
        res[kind] = r
        models[kind] = m
        spent_cpu = time.process_time() - c0
        if spent_cpu > CAP_CPU_S:
            res["stopped"] = f"CPU cap reached after {kind}"
            break
    res["resources"] = dict(wall_seconds=round(time.time() - t0, 1), cpu_seconds=round(time.process_time() - c0, 1),
                            gpu_training_wall_seconds=round(sum(res[k]["train"]["wall_seconds"] for k in ("B11", "B10") if k in res) if res["device_used"] == "mps" else 0.0, 1),
                            peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1),
                            caps=dict(cpu_seconds=CAP_CPU_S, gpu_seconds=CAP_GPU_S))
    json.dump(res, open(os.path.join(a.out, "stage1_results.json" if not a.smoke else "stage1_smoke.json"), "w"), indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("device_used", "resources", "oracles")}, indent=1))


def _pasted(img_rgb, tl_np, s):
    x = img_rgb.copy()
    x[:, 0:8, 0:8] = tl_np[s]
    return x


if __name__ == "__main__":
    main()
