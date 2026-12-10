"""Stage 1c (round 21): one bounded floating-point diagnostic.

Identical to Stage 1b (e01.stage1_stab) except that the quantiser is removed from the recurrent update: the state carried between
steps is the GRU output (floating point, in (-1, 1)). Same encoder, layer norm, recurrent dimensions (4 for B11, 5 for B10), heads,
objectives, initial weights (asserted equal to Stage 1b), data, seed, optimiser, schedule, batch and 3,000-step limit.
A floating-point state of d dimensions has no bit budget and is NOT an 8-bit or 10-bit model; no capacity claim is made.
Protocol: research/experiments/E01/m2/stage1c_protocol.md (committed before execution).
"""
from __future__ import annotations

import json
import math
import os
import resource
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from . import distractors as D
from . import e0
from . import split as SP
from . import stage1 as S1
from . import stage1_stab as SB

OUT = "research/experiments/E01/m2/stage1"
PANEL_N, MON_EVERY = 128, 50
CKPTS = (0, 50, 200, 1000, 2000)           # plus the final state after the last update
PROBE_TRAIN_ROWS = 1500


class FloatCore(nn.Module):
    """Same modules, created in the same order as SB.StabCore (identical initial weights); no quantiser."""

    def __init__(self, d):
        super().__init__()
        self.enc = e0.Encoder([], width=128)
        self.ln = nn.LayerNorm(128)
        self.cell = nn.GRUCell(128 + S1.NACT + 1, d)
        self.d, self.L = d, 1                      # L is unused (no quantiser); kept only so shared evaluation code does not fail

    def forward(self, frames, aprev, diag=False):
        B, T1 = frames.shape[:2]
        raw = self.enc.embed(frames.flatten(0, 1))
        e = self.ln(raw).view(B, T1, -1)
        h = torch.zeros(B, self.d, device=frames.device)
        zs = []
        for t in range(T1):
            h = self.cell(torch.cat([e[:, t], Fn.one_hot(aprev[:, t], S1.NACT + 1).float()], 1), h)
            zs.append(h)
        dummy = torch.zeros(B, T1, self.d, dtype=torch.long, device=frames.device)    # no codes exist; placeholder for shared code
        if diag:
            return h, dummy, e, torch.stack(zs, 1), raw
        return h, dummy, e

    @torch.no_grad()
    def gate_diag(self, frames, aprev):
        """Manual GRU re-implementation (checked against nn.GRUCell) returning gate, pre-activation and saturation statistics."""
        B, T1 = frames.shape[:2]
        raw = self.enc.embed(frames.flatten(0, 1))
        e = self.ln(raw).view(B, T1, -1)
        W_ih, W_hh, b_ih, b_hh = self.cell.weight_ih, self.cell.weight_hh, self.cell.bias_ih, self.cell.bias_hh
        h = torch.zeros(B, self.d, device=frames.device)
        gi_all, gh_all, r_all, u_all, n_all, dh = [], [], [], [], [], []
        maxdiff = 0.0
        for t in range(T1):
            x = torch.cat([e[:, t], Fn.one_hot(aprev[:, t], S1.NACT + 1).float()], 1)
            gi, gh = x @ W_ih.T + b_ih, h @ W_hh.T + b_hh
            i_r, i_z, i_n = gi.chunk(3, 1)
            h_r, h_z, h_n = gh.chunk(3, 1)
            r, u = torch.sigmoid(i_r + h_r), torch.sigmoid(i_z + h_z)
            n = torch.tanh(i_n + r * h_n)
            hn = (1 - u) * n + u * h
            maxdiff = max(maxdiff, float((hn - self.cell(x, h)).abs().max()))
            dh.append((hn - h).abs().mean()); h = hn
            gi_all.append(gi); gh_all.append(gh); r_all.append(r); u_all.append(u); n_all.append(n)
        cat = lambda L: torch.stack(L, 1)
        r, u, n = cat(r_all), cat(u_all), cat(n_all)
        sat = lambda g: float(((g < 0.02) | (g > 0.98)).float().mean())
        return dict(manual_vs_grucell_max_abs_diff=maxdiff, input_preact_std=float(cat(gi_all).std()), recurrent_preact_std=float(cat(gh_all).std()),
                    reset_gate_saturated_fraction=sat(r), update_gate_saturated_fraction=sat(u), candidate_tanh_saturated_fraction=float((n.abs() > 0.99).float().mean()),
                    mean_abs_state_change_per_step=float(torch.stack(dh).mean()), final_state_saturated_fraction=float((h.abs() > 0.99).float().mean()))


class FloatB11(S1.B11Net):
    def __init__(self, d, L, ncls):
        super().__init__(d, L, ncls)
        self.core = FloatCore(d)


class FloatB10(S1.B10Net):
    def __init__(self, d, L):
        super().__init__(d, L)
        self.core = FloatCore(d)


@torch.no_grad()
def panel_stats(model, tr, pidx, pds, tl, sym):
    fr, ap = S1.frames_of(tr, pidx, pds, tl, sym), tr.aprev[pidx]
    h, _, e, zs, raw = model.core(fr, ap, diag=True)
    sd = h.std(0)
    out = dict(final_state_std_mean_over_dims=float(sd.mean()), final_state_std_per_dim=[round(float(x), 5) for x in sd],
               final_state_mean_abs=float(h.abs().mean()), raw_embedding_abs_mean=float(raw.abs().mean()), normalised_embedding_abs_mean=float(e.abs().mean()))
    out.update(model.core.gate_diag(fr, ap))
    return out


# ---------------- row encoding and probes ----------------

@torch.no_grad()
def encode_pairs(model, sp, cfg, dsi, device, tl, sym, bs=100):
    hs = []
    for a in range(0, len(cfg), bs):
        idx = torch.as_tensor(cfg[a:a + bs], device=device)
        ds = torch.as_tensor(dsi[a:a + bs], device=device)
        hs.append(model.core(S1.frames_of(sp, idx, ds, tl, sym), sp.aprev[idx])[0].cpu())
    return torch.cat(hs)


def fit_probe(Xtr, ytr, Xva, yva, kind, seed=0):
    """Train-fit softmax probe (linear or one hidden layer of 64); returns validation accuracy against the train-majority baseline."""
    vocab = sorted(set(ytr), key=repr)
    ix = {v: i for i, v in enumerate(vocab)}
    ytr_i = torch.tensor([ix[v] for v in ytr])
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True)
    sd = torch.where(sd < 1e-8, torch.ones_like(sd), sd)
    A, B = (Xtr - mu) / sd, (Xva - mu) / sd
    torch.manual_seed(seed)
    net = nn.Linear(A.shape[1], len(vocab)) if kind == "linear" else nn.Sequential(nn.Linear(A.shape[1], 64), nn.ReLU(), nn.Linear(64, len(vocab)))
    opt = torch.optim.Adam(net.parameters(), lr=0.02 if kind == "linear" else 0.01, weight_decay=1e-3)
    for _ in range(400):
        opt.zero_grad(); Fn.cross_entropy(net(A), ytr_i).backward(); opt.step()
    with torch.no_grad():
        ptr, pva = net(A).argmax(1), net(B).argmax(1)
    maj = max(vocab, key=lambda v: sum(1 for y in ytr if y == v))
    inv = lambda p: vocab[int(p)]
    return dict(train_acc=float(np.mean([inv(p) == y for p, y in zip(ptr, ytr)])), val_acc=float(np.mean([inv(p) == y for p, y in zip(pva, yva)])),
                val_acc_train_majority_baseline=float(np.mean([maj == y for y in yva])))


def factor_probes(Htr, ltr, Hva, lva):
    """ltr / lva: dict factor -> list of labels (None where the history does not reveal the factor). Linear and MLP probes, train-fit only."""
    out = {}
    for fname in ("layout", "za", "zb"):
        mt = np.array([x is not None for x in ltr[fname]]); mv = np.array([x is not None for x in lva[fname]])
        out[fname] = {k: fit_probe(Htr[mt], [y for y in ltr[fname] if y is not None], Hva[mv], [y for y in lva[fname] if y is not None], k)
                      for k in ("linear", "mlp")}
        out[fname]["val_rows"] = int(mv.sum())
    return out


def labels_of(sp, cfg):
    return dict(layout=[sp.cls_tuple[c][0] for c in cfg], za=[sp.cls_tuple[c][1] for c in cfg], zb=[sp.cls_tuple[c][2] for c in cfg])


def class_tables(tr, cls_id):
    """Per training class and objective: the candidate maximising summed training utility. Keyed by class label (not by state value)."""
    U = tr.U.cpu().numpy()
    G = U.shape[0]
    byc = {}
    for r, t in enumerate(tr.cls_tuple):
        byc.setdefault(cls_id[t], []).append(r)
    tab = np.zeros((len(cls_id), G), dtype=int)
    for c, rows in byc.items():
        tab[c] = U[:, rows, :].sum(1).argmax(1)
    return tab, U.sum(1).argmax(1)


def b11_head_metrics(model, hva, rva_cfg, va, tr, cls_id, tab, fallback, device):
    with torch.no_grad():
        pred = model.head(hva.to(device)).argmax(1).cpu().numpy()
    inv = {i: t for t, i in cls_id.items()}
    Uv = va.U.cpu().numpy()
    G = Uv.shape[0]
    true_t = [va.cls_tuple[c] for c in rva_cfg]
    seen = np.array([t in cls_id for t in true_t])
    acc_joint = float(np.mean([inv[p] == t for p, t in zip(pred, true_t)]))
    acc_seen = float(np.mean([inv[p] == t for p, t, s in zip(pred, true_t, seen) if s])) if seen.any() else None
    fa = {}
    for q, nm in enumerate(("layout", "za", "zb")):
        ok = [(inv[p][q] == t[q]) for p, t in zip(pred, true_t) if t[q] is not None]
        fa[nm] = float(np.mean(ok)) if ok else None
    ov = {k: float(va.orc[k]) for k in ("V_s", "V_h", "V_o")}
    evm = ov["V_h"] - ov["V_o"]
    val = lambda chooser: float(np.mean([[Uv[g, c, chooser(n)[g]] for g in range(G)] for n, c in enumerate(rva_cfg)]))
    v_head = val(lambda n: tab[pred[n]])
    # ceiling of this class-keyed readout: true class where it occurred in training, else the training-mean fallback (no state used)
    v_ceil = val(lambda n: tab[cls_id[true_t[n]]] if true_t[n] in cls_id else fallback)
    v_none = val(lambda n: fallback)
    rec = lambda v: (v - ov["V_o"]) / evm if evm > 0 else None
    return dict(val_joint_class_accuracy=acc_joint, val_class_accuracy_on_seen_classes=acc_seen, val_rows_in_seen_classes=float(seen.mean()),
                head_factor_accuracy=fa, readout_value=v_head, recovery=rec(v_head), class_limited_ceiling_value=v_ceil, class_limited_ceiling_recovery=rec(v_ceil),
                state_free_fallback_value=v_none, oracle_val=ov)


# ---------------- training with checkpoints ----------------

def train_ck(kind, model, tr, va, device, steps, tl, sym, bankT, cls_id, pidx, pds, gpu_budget_s, prows, vrows, dsyms):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=S1.LR, weight_decay=S1.WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    T = tr.S.T
    ycls = torch.tensor([cls_id[t] for t in tr.cls_tuple], device=device)
    curve, mon, cks = [], [], {}
    ltr, lva = labels_of(tr, prows[0]), labels_of(va, vrows[0])
    tab, fallback = class_tables(tr, cls_id) if kind == "B11" else (None, None)
    ck_set = {c for c in CKPTS if c < steps}
    aborted = None
    t0, c0 = time.time(), time.process_time()
    t_start, probe_total = t0, [0.0]

    def checkpoint(n_updates):
        tt = time.time()
        model.eval()
        Htr = encode_pairs(model, tr, prows[0], prows[1], device, tl, sym)
        Hva = encode_pairs(model, va, vrows[0], vrows[1], device, tl, sym)
        r = dict(updates=n_updates, probes=factor_probes(Htr, ltr, Hva, lva), val_state_std_mean=float(Hva.std(0).mean()))
        if kind == "B11":
            r["head"] = b11_head_metrics(model, Hva, vrows[0], va, tr, cls_id, tab, fallback, device)
        else:
            r["val_ce_true"] = SB.b10_ce_from_h(model.head, Hva, vrows_arr(vrows), va, bankT, dsyms, device)["overall"]
            perm = np.random.default_rng(1).permutation(len(Hva))
            r["val_ce_shuffled_state"] = SB.b10_ce_from_h(model.head, Hva[perm], vrows_arr(vrows), va, bankT, dsyms, device)["overall"]
        r["probe_wall_seconds"] = round(time.time() - tt, 1)
        probe_total[0] += time.time() - tt
        cks[str(n_updates)] = r
        model.train()

    model.train()
    for step in range(steps):
        tstep = time.time()
        if step in ck_set:
            tp = time.time(); checkpoint(step); t0 += time.time() - tp          # probe time is excluded from the training wall time and reported separately
        idx = torch.randint(0, tr.R, (S1.BATCH,), generator=g).to(device)
        ds = torch.randint(0, len(S1.DST), (S1.BATCH,), generator=g).to(device)
        h, _, _ = model.core(S1.frames_of(tr, idx, ds, tl, sym), tr.aprev[idx])
        if kind == "B11":
            lg = model.head(h)
            loss = Fn.cross_entropy(lg, ycls[idx])
            acc = float((lg.argmax(1) == ycls[idx]).float().mean())
        else:
            k = torch.randint(0, bankT.shape[0], (S1.BATCH, S1.NCAND), generator=g).to(device)
            lab = tr.lab[idx[:, None], k].long()
            dl = sym[ds][:, T + 1:T + 1 + S1.HOR][:, None, :].expand(S1.BATCH, S1.NCAND, S1.HOR)
            loss = S1.loss_b10(model.head(h, bankT[k]), torch.cat([lab, dl[..., None]], 3))
            acc = float("nan")
        if not torch.isfinite(loss):
            aborted = f"non-finite loss at update {step}"
            break
        opt.zero_grad(); loss.backward()
        mon_step = step % MON_EVERY == 0 or step == steps - 1
        if mon_step:
            gn = SB.module_grad_norms(model)
            mon.append(dict(updates=step, loss=round(float(loss.detach()), 5), grad_norms=gn, **panel_stats(model, tr, pidx, pds, tl, sym)))
        nn.utils.clip_grad_norm_(model.parameters(), S1.CLIP)
        opt.step(); sched.step()
        if step % 100 == 0 or step == steps - 1:
            curve.append(dict(step=step, loss=round(float(loss.detach()), 5), batch_acc=acc))
        if device.type == "mps" and time.time() - t0 > gpu_budget_s:
            aborted = "GPU time budget exhausted"
            break
    if device.type == "mps":
        torch.mps.synchronize()
    if aborted is None:
        checkpoint(steps)
    wall = time.time() - t0
    return dict(wall_seconds=round(wall, 1), wall_seconds_including_probes=round(time.time() - t_start, 1), probe_seconds=round(probe_total[0], 1), cpu_seconds=round(time.process_time() - c0, 1), updates_done=(curve[-1]["step"] + 1) if curve else 0, aborted=aborted), curve, mon, cks


def vrows_arr(vrows):
    return np.stack([vrows[0], vrows[1]], 1)


# ---------------- pre-run verification (mandatory criteria; no override) ----------------

def preflight(tr, device, tl, sym, bankT, cls_id, pidx, pds, tl_np, sym_np, tr_cpu):
    crit = dict(grad_norm_min=1e-6, frame_sensitivity_mean_abs_dz_min=1e-3, panel_state_std_at_init_min=1e-3, manual_gru_match_max_abs_diff=1e-5,
                cpu_vs_device_max_abs_state_diff=5e-3, init_weights_equal_to_stage1b=True)
    out = dict(criteria=crit, mandatory_all=True)
    for kind in ("B11", "B10"):
        d = 4 if kind == "B11" else 5
        torch.manual_seed(0)
        m = (FloatB11(4, 4, len(cls_id)) if kind == "B11" else FloatB10(5, 4)).to(device)
        torch.manual_seed(0)
        ref = (SB.StabB11(4, 4, len(cls_id)) if kind == "B11" else SB.StabB10(5, 4)).to(device)
        same = all(torch.equal(a, b) for (na, a), (nb, b) in zip(m.state_dict().items(), ref.state_dict().items()) if na.startswith("core.") or True)
        m.train()
        g = torch.Generator().manual_seed(1)
        idx = torch.randint(0, tr.R, (S1.BATCH,), generator=g).to(device)
        ds = torch.randint(0, len(S1.DST), (S1.BATCH,), generator=g).to(device)
        fr = S1.frames_of(tr, idx, ds, tl, sym)
        h, _, _, zs, _ = m.core(fr, tr.aprev[idx], diag=True)
        if kind == "B11":
            loss = Fn.cross_entropy(m.head(h), torch.tensor([cls_id[tr.cls_tuple[int(i)]] for i in idx.cpu()], device=device))
        else:
            k = torch.randint(0, bankT.shape[0], (S1.BATCH, S1.NCAND), generator=g).to(device)
            T = tr.S.T
            lab = tr.lab[idx[:, None], k].long()
            dl = sym[ds][:, T + 1:T + 1 + S1.HOR][:, None, :].expand(S1.BATCH, S1.NCAND, S1.HOR)
            loss = S1.loss_b10(m.head(h, bankT[k]), torch.cat([lab, dl[..., None]], 3))
        loss.backward()
        gn = SB.module_grad_norms(m)
        with torch.no_grad():
            perm = torch.roll(torch.arange(S1.BATCH, device=device), 7)
            h2 = m.core(fr[perm], tr.aprev[idx])[0]
            dz = float((h - h2).abs().mean())
            ps = panel_stats(m, tr, pidx, pds, tl, sym)
            # CPU versus device agreement of the final state, same weights
            mc = (FloatB11(4, 4, len(cls_id)) if kind == "B11" else FloatB10(5, 4))
            mc.load_state_dict({k_: v.cpu() for k_, v in m.state_dict().items()})
            ixc, dsc = idx.cpu(), ds.cpu()
            hc = mc.core(S1.frames_of(tr_cpu, ixc, dsc, torch.from_numpy(tl_np).float() / 255.0, torch.from_numpy(sym_np)), tr_cpu.aprev[ixc])[0]
            cdiff = float((hc - h.cpu()).abs().max()) if device.type != "cpu" else 0.0
        r = dict(grad_norms_one_batch=gn, frame_sensitivity_mean_abs_dz=dz, panel_at_init=ps, cpu_vs_device_max_abs_state_diff=cdiff,
                 initial_weights_equal_to_stage1b=bool(same), fan_in=128 + S1.NACT + 1, hidden_dim=d, gru_default_init_bound=1 / math.sqrt(d))
        checks = dict(gradients=all(math.isfinite(v) and v > crit["grad_norm_min"] for v in gn.values()),
                      frame_sensitivity=dz >= crit["frame_sensitivity_mean_abs_dz_min"],
                      panel_state_variation=ps["final_state_std_mean_over_dims"] >= crit["panel_state_std_at_init_min"],
                      manual_gru_match=ps["manual_vs_grucell_max_abs_diff"] <= crit["manual_gru_match_max_abs_diff"],
                      cpu_device_agreement=cdiff <= crit["cpu_vs_device_max_abs_state_diff"], init_equal_stage1b=bool(same))
        r["checks"], r["passes"] = checks, bool(all(checks.values()))
        out[kind] = r
    out["passes"] = out["B11"]["passes"] and out["B10"]["passes"]
    return out


def main():
    smoke = "--smoke" in sys.argv
    tag = "stage1c_smoke" if smoke else "stage1c"
    steps_cfg = dict(B11=60, B10=60) if smoke else dict(S1.STEPS)
    t0, c0 = time.time(), time.process_time()
    man_path = "research/experiments/E01/m2/split_manifest.json"
    assert SP.verify_manifest(man_path)
    prior = SB.accounting()
    res = dict(protocol="research/experiments/E01/m2/stage1c_protocol.md", smoke=smoke, prior_accounting=prior, torch=torch.__version__,
               note="floating-point recurrent state; not an 8-bit or 10-bit model; no capacity claim")
    S, base, lab, units = S1.build_dev_cached()
    test_units = {tuple(u) for u in json.load(open(man_path))["units"]["test"]}
    assert not (set(units) & test_units)
    res["test_units_enumerated"] = 0
    rgb = S1.render_all(base)
    tl_np = S1.tiles()
    T = S.T
    sym_np = np.array([[D.symbol(S1.LIB, s, t) for t in range(T + 1 + S1.HOR)] for s in S1.DST])
    tr_idx = [i for i, u in enumerate(units) if SP.split_of(u) == "train"]
    va_idx = [i for i, u in enumerate(units) if SP.split_of(u) == "val"]
    assert not {units[i] for i in tr_idx} & {units[i] for i in va_idx}
    dev_cpu = torch.device("cpu")
    tr_c = S1.Split(S, rgb, lab, units, tr_idx, dev_cpu, "train")
    rev = S1.revealed_sets(tr_c.S)
    tr_c.set_classes(rev)
    cls_id = {t: i for i, t in enumerate(sorted(set(tr_c.cls_tuple), key=repr))}
    bank_np = np.array(S.bank, dtype=np.int64)
    use = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tr = S1.Split(S, rgb, lab, units, tr_idx, use, "train", rev) if use.type == "mps" else tr_c
    va = S1.Split(S, rgb, lab, units, va_idx, use, "val", rev)
    tl = torch.from_numpy(tl_np).float().to(use) / 255.0
    sym = torch.from_numpy(sym_np).to(use)
    bankT = torch.from_numpy(bank_np).to(use)
    pidx = torch.from_numpy(np.random.default_rng(77).choice(tr.R, PANEL_N, replace=False)).to(use)
    pds = (torch.arange(PANEL_N) % len(S1.DST)).to(use)
    res["panel"] = dict(n=PANEL_N, seed=77, monitored_every_updates=MON_EVERY, probe_checkpoints_updates=list(CKPTS) + ["final"])
    res["device_used"] = str(use)
    pf = preflight(tr, use, tl, sym, bankT, cls_id, pidx, pds, tl_np, sym_np, tr_c)
    res["preflight"] = pf
    json.dump(pf, open(f"{OUT}/{tag}_preflight.json", "w"), indent=1)
    if not pf["passes"] or "--preflight-only" in sys.argv:
        res["stopped"] = "mandatory pre-run criterion failed; no override; full run not started" if not pf["passes"] else "preflight-only invocation"
        json.dump(res, open(f"{OUT}/{tag}_results.json", "w"), indent=1, default=str)
        print("PREFLIGHT", "FAILED" if not pf["passes"] else "OK", json.dumps({k: pf[k]["checks"] for k in ("B11", "B10")}))
        raise SystemExit(0 if pf["passes"] else 2)
    remaining_gpu = max(0.0, 3600 - prior["gpu_wall_seconds_reconstructed_and_estimated"])
    res["remaining_budget_at_start"] = dict(cpu_seconds=10800 - prior["cpu_seconds"], gpu_seconds=remaining_gpu)
    rng = np.random.default_rng(5)
    nt = tr.R * len(S1.DST)
    sel = np.sort(rng.choice(nt, min(PROBE_TRAIN_ROWS, nt), replace=False))
    prows = (sel % tr.R, sel // tr.R)
    vrows = (np.tile(np.arange(va.R), len(S1.DST)), np.repeat(np.arange(len(S1.DST)), va.R))
    dsyms = np.stack([[D.symbol(S1.LIB, s, T + 1 + j) for j in range(S1.HOR)] for s in S1.DST])
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    for kind, d_, L_ in (("B11", 4, 4), ("B10", 5, 4)):
        if only and kind != only:
            continue
        torch.manual_seed(0)
        m = (FloatB11(d_, L_, len(cls_id)) if kind == "B11" else FloatB10(d_, L_)).to(use)
        spent = sum(res[k]["train"]["wall_seconds"] for k in ("B11", "B10") if k in res and k != kind)
        tm, curve, mon, cks = train_ck(kind, m, tr, va, use, steps_cfg[kind], tl, sym, bankT, cls_id, pidx, pds, remaining_gpu - spent, prows, vrows, dsyms)
        r = dict(kind=kind, state_dim=d_, state="floating point (no quantiser)", parameters=e0.n_params(m), train=tm, curve=curve, monitor=mon, checkpoints=cks)
        res[kind] = r
        json.dump(res, open(f"{OUT}/{tag}_results.json", "w"), indent=1, default=str)
        if tm["aborted"]:
            continue
        ck = f"checkpoints_stage1/{kind}_float_s0{'_smoke' if smoke else ''}.pt"
        os.makedirs("checkpoints_stage1", exist_ok=True)
        torch.save(m.state_dict(), ck)
        r["checkpoint"] = ck
        Htr, rtr = None, None
        htr, _, rtr_ = S1.encode_rows(m, tr, use, tl, sym)
        hva, _, rva_ = S1.encode_rows(m, va, use, tl, sym)
        fin = dict(probes_full_train=factor_probes(htr, labels_of(tr, rtr_[:, 0]), hva, labels_of(va, rva_[:, 0])),
                   val_state_std_mean=float(hva.std(0).mean()), train_state_std_mean=float(htr.std(0).mean()))
        if kind == "B11":
            tab, fb = class_tables(tr, cls_id)
            fin["head"] = b11_head_metrics(m, hva, rva_[:, 0], va, tr, cls_id, tab, fb, use)
            fin["head_train_subset"] = b11_head_metrics(m, htr, rtr_[:, 0], tr, tr, cls_id, tab, fb, use)
            fin["decision_class"] = dict(train_classes=len(cls_id), val_rows_in_unseen_classes=1 - fin["head"]["val_rows_in_seen_classes"])
        else:
            ev = S1.evaluate_b10(m, tr, va, use, tl, sym, bankT, S.bank, 0)
            for k_ in ("_codes_val", "codes", "code_partition_value"):
                ev.pop(k_, None)
            fin["eval"] = ev
            fin["controls"] = SB.b10_controls(m, tr, va, use, tl, sym, bankT, steps_cfg["B10"])
            for k_ in ("distinct_codes_val", "distinct_codes_train"):
                fin["controls"].pop(k_, None)
        r["final"] = fin
        json.dump(res, open(f"{OUT}/{tag}_results.json", "w"), indent=1, default=str)
    res["resources_this_run"] = dict(wall_seconds=round(time.time() - t0, 1), cpu_seconds=round(time.process_time() - c0, 1),
                                     gpu_training_wall_seconds=round(sum(res[k]["train"]["wall_seconds"] for k in ("B11", "B10") if k in res), 1) if use.type == "mps" else 0.0,
                                     peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1))
    json.dump(res, open(f"{OUT}/{tag}_results.json", "w"), indent=1, default=str)
    print(json.dumps(res["resources_this_run"]))
    for k in ("B11", "B10"):
        if k in res:
            print(k, res[k]["train"])


if __name__ == "__main__":
    main()
