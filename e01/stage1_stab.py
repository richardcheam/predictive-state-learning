"""Stage 1b (round 20): the single authorised stabilisation of the Stage 1 implementation.

Changes relative to e01.stage1, and nothing else: (1) the frame embedding is layer-normalised before the recurrent cell;
(2) the redundant tanh before quantisation is removed (the GRU output is already in (-1, 1), so the finite scalar quantiser is
applied to it directly). Capacity budgets, objectives, data, seed, step limits, optimiser and batch are unchanged.
Declared protocol: research/experiments/E01/m2/stage1b_protocol.md (committed before execution).
"""
from __future__ import annotations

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

from . import distractors as D
from . import e0
from . import split as SP
from . import stage1 as S1

OUT = "research/experiments/E01/m2/stage1"
PANEL_N, MON_EVERY, COLLAPSE_STEPS = 128, 50, 200


class StabCore(nn.Module):
    def __init__(self, d, L):
        super().__init__()
        self.enc = e0.Encoder([], width=128)
        self.ln = nn.LayerNorm(128)
        self.cell = nn.GRUCell(128 + S1.NACT + 1, d)
        self.d, self.L = d, L

    def quant(self, z):                                    # z in (-1, 1): the GRU output; no extra tanh
        u = (z.clamp(-1, 1) + 1) / 2 * (self.L - 1)
        return (u + (torch.round(u) - u).detach()) / (self.L - 1) * 2 - 1, torch.round(u).long()

    def step(self, e, aprev, h):                           # e is the layer-normalised embedding
        return self.quant(self.cell(torch.cat([e, Fn.one_hot(aprev, S1.NACT + 1).float()], 1), h))

    def forward(self, frames, aprev, diag=False):
        B, T1 = frames.shape[:2]
        raw = self.enc.embed(frames.flatten(0, 1))
        e = self.ln(raw).view(B, T1, -1)
        h = torch.zeros(B, self.d, device=frames.device)
        codes, zs = [], []
        for t in range(T1):
            z = self.cell(torch.cat([e[:, t], Fn.one_hot(aprev[:, t], S1.NACT + 1).float()], 1), h)
            h, c = self.quant(z)
            codes.append(c); zs.append(z)
        if diag:
            return h, torch.stack(codes, 1), e, torch.stack(zs, 1), raw
        return h, torch.stack(codes, 1), e


class StabB11(S1.B11Net):
    def __init__(self, d, L, ncls):
        super().__init__(d, L, ncls)
        self.core = StabCore(d, L)


class StabB10(S1.B10Net):
    def __init__(self, d, L):
        super().__init__(d, L)
        self.core = StabCore(d, L)


def gnorm(params):
    return float(math.sqrt(sum(float(p.grad.pow(2).sum()) for p in params if p.grad is not None)))


def module_grad_norms(model):
    head = [p for n, p in model.named_parameters() if not n.startswith("core.")]
    return dict(encoder=gnorm(model.core.enc.parameters()), layer_norm=gnorm(model.core.ln.parameters()),
                recurrent_cell=gnorm(model.core.cell.parameters()), head=gnorm(head))


@torch.no_grad()
def panel_stats(model, tr, pidx, pds, tl, sym):
    idx, ds = pidx, pds
    h, codes, e, zs, raw = model.core(S1.frames_of(tr, idx, ds, tl, sym), tr.aprev[idx], diag=True)
    fin = codes[:, -1].cpu().numpy()
    allc = codes.reshape(-1, codes.shape[-1]).cpu().numpy()
    return dict(distinct_final=len({tuple(c) for c in fin}), distinct_all_times=len({tuple(c) for c in allc}),
                raw_embedding_abs_mean=float(raw.abs().mean()), normalised_embedding_abs_mean=float(e.abs().mean()),
                saturated_fraction=float((zs.abs() > 0.99).float().mean()), final_z_std_across_rows=float(zs[:, -1].std(0).mean()))


def train_mon(kind, model, tr, device, steps, seed, tl, sym, bankT, cls_id, pidx, pds, gpu_budget_s):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=S1.LR, weight_decay=S1.WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    T = tr.S.T
    ycls = torch.tensor([cls_id[t] for t in tr.cls_tuple], device=device)
    curve, mon = [], []
    collapse_start, aborted = None, None
    t0, c0 = time.time(), time.process_time()
    model.train()
    for step in range(steps):
        idx = torch.randint(0, tr.R, (S1.BATCH,), generator=g).to(device)
        ds = torch.randint(0, len(S1.DST), (S1.BATCH,), generator=g).to(device)
        h, codes, _ = model.core(S1.frames_of(tr, idx, ds, tl, sym), tr.aprev[idx])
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
            aborted = f"non-finite loss at step {step}"
            break
        opt.zero_grad(); loss.backward()
        monitor_step = step % MON_EVERY == 0 or step == steps - 1
        gn = module_grad_norms(model) if monitor_step else None
        nn.utils.clip_grad_norm_(model.parameters(), S1.CLIP)
        opt.step(); sched.step()
        if step % 100 == 0 or step == steps - 1:
            curve.append(dict(step=step, loss=round(float(loss.detach()), 5), batch_acc=acc))
        if monitor_step:
            ps = panel_stats(model, tr, pidx, pds, tl, sym)
            mon.append(dict(step=step, loss=round(float(loss.detach()), 5), grad_norms=gn, **ps))
            if ps["distinct_final"] == 1:
                collapse_start = step if collapse_start is None else collapse_start
                if step - collapse_start >= COLLAPSE_STEPS:
                    aborted = f"global code collapse on the fixed panel for {step - collapse_start} consecutive steps (since step {collapse_start})"
                    break
            else:
                collapse_start = None
        if device.type == "mps" and time.time() - t0 > gpu_budget_s:
            aborted = "GPU time budget exhausted"
            break
    if device.type == "mps":
        torch.mps.synchronize()
    model.eval()
    return dict(wall_seconds=round(time.time() - t0, 1), cpu_seconds=round(time.process_time() - c0, 1), steps_done=len(curve) and curve[-1]["step"] + 1,
                aborted=aborted), curve, mon


# ---------------- pre-run verification (small training batch) ----------------

def preflight(tr, device, tl, sym, bankT, cls_id, pidx, pds):
    out = dict(criteria=dict(grad_norm_min=1e-6, frame_sensitivity_mean_abs_dz_min=1e-3, distinct_panel_codes_at_init_min=2))
    for kind in ("B11", "B10"):
        torch.manual_seed(0)
        m = (StabB11(4, 4, len(cls_id)) if kind == "B11" else StabB10(5, 4)).to(device)
        m.train()
        g = torch.Generator().manual_seed(1)
        idx = torch.randint(0, tr.R, (S1.BATCH,), generator=g).to(device)
        ds = torch.randint(0, len(S1.DST), (S1.BATCH,), generator=g).to(device)
        fr = S1.frames_of(tr, idx, ds, tl, sym)
        h, codes, e, zs, raw = m.core(fr, tr.aprev[idx], diag=True)
        if kind == "B11":
            loss = Fn.cross_entropy(m.head(h), torch.tensor([cls_id[tr.cls_tuple[int(i)]] for i in idx.cpu()], device=device))
        else:
            k = torch.randint(0, bankT.shape[0], (S1.BATCH, S1.NCAND), generator=g).to(device)
            T = tr.S.T
            lab = tr.lab[idx[:, None], k].long()
            dl = sym[ds][:, T + 1:T + 1 + S1.HOR][:, None, :].expand(S1.BATCH, S1.NCAND, S1.HOR)
            loss = S1.loss_b10(m.head(h, bankT[k]), torch.cat([lab, dl[..., None]], 3))
        loss.backward()
        gn = module_grad_norms(m)
        # frame sensitivity: replace every row's frames by those of another row (actions unchanged)
        with torch.no_grad():
            perm = torch.roll(torch.arange(S1.BATCH, device=device), 7)
            h2, codes2, _, zs2, _ = m.core(fr[perm], tr.aprev[idx], diag=True)
            dz = float((zs[:, -1] - zs2[:, -1]).abs().mean())
            code_changed = float((codes[:, -1] != codes2[:, -1]).any(1).float().mean())
            ps = panel_stats(m, tr, pidx, pds, tl, sym)
            L = m.core.L
            u = (zs.clamp(-1, 1) + 1) / 2 * (L - 1)
            used_bins = [sorted({int(v) for v in codes[:, :, j].flatten().cpu()}) for j in range(m.core.d)]
            zz = torch.rand(2000, m.core.d, device=device) * 2 - 1
            uu = (zz + 1) / 2 * (L - 1)
            near = torch.round(uu) + (uu - torch.round(uu)) * 0.5
            bin_inv = bool((torch.round(near) == torch.round(uu)).all())
        zq = torch.tensor([-0.9, -0.2, 0.2, 0.9], device=device, requires_grad=True)
        qq, _ = m.core.quant(zq)
        qq.sum().backward()
        st_grad = float(zq.grad.abs().min())
        r = dict(grad_norms_one_batch=gn, frame_sensitivity_mean_abs_dz=dz, final_code_changes_when_frames_replaced=code_changed,
                 panel_at_init=ps, code_values_used_per_dim_on_batch=used_bins, bin_perturbation_invariant=bin_inv, straight_through_grad_min=st_grad)
        r["init_code_criterion_met"] = bool(ps["distinct_final"] >= 2)    # informational after the round-20 amendment (see protocol)
        r["passes"] = bool(all(v > 1e-6 and math.isfinite(v) for v in gn.values()) and dz >= 1e-3 and bin_inv and st_grad > 0)
        out[kind] = r
    out["passes"] = out["B11"]["passes"] and out["B10"]["passes"]
    return out


# ---------------- B10 controls ----------------

@torch.no_grad()
def b10_ce_from_h(head_fn, hrows, rows, va, bankT, dsyms, device, chunk=100):
    labva = va.lab.cpu().numpy()
    Kb = bankT.shape[0]
    ce, n = [0.0] * 4, 0
    for a in range(0, len(rows), chunk):
        sel = np.arange(a, min(len(rows), a + chunk))
        comps = S1.components(head_fn(hrows[sel].to(device), bankT[None].expand(len(sel), -1, -1)))
        cfg, dsi = rows[sel, 0], rows[sel, 1]
        for q in range(4):
            lp = torch.log_softmax(comps[q], -1).cpu().numpy()
            y = labva[cfg][:, :, :, q].astype(np.int64) if q < 3 else dsyms[dsi][:, None, :].repeat(Kb, 1).astype(np.int64)
            ce[q] += float(-np.take_along_axis(lp, y[..., None], -1).sum())
        n += len(sel) * Kb * S1.HOR
    per = {nm: ce[q] / n / math.log(S1.NK[q]) for q, nm in enumerate(("carry", "front_key", "front_floor", "distractor"))}
    return dict(overall=float(np.mean(list(per.values()))), per_target=per)


def train_const_head(tr, device, bankT, sym, steps, d):
    """State-free control: the B10 head architecture with its state input fixed at zero, trained with the identical recipe,
    batches (same generator stream), targets and candidate/horizon information, but with no access to frames."""
    torch.manual_seed(0)
    net = S1.B10Net(d, 4).to(device)
    g = torch.Generator().manual_seed(0)
    params = list(net.emb.parameters()) + list(net.mlp.parameters())
    opt = torch.optim.AdamW(params, lr=S1.LR, weight_decay=S1.WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    T = tr.S.T
    for _ in range(steps):
        idx = torch.randint(0, tr.R, (S1.BATCH,), generator=g).to(device)
        ds = torch.randint(0, len(S1.DST), (S1.BATCH,), generator=g).to(device)
        k = torch.randint(0, bankT.shape[0], (S1.BATCH, S1.NCAND), generator=g).to(device)
        lab = tr.lab[idx[:, None], k].long()
        dl = sym[ds][:, T + 1:T + 1 + S1.HOR][:, None, :].expand(S1.BATCH, S1.NCAND, S1.HOR)
        loss = S1.loss_b10(net.head(torch.zeros(S1.BATCH, d, device=device), bankT[k]), torch.cat([lab, dl[..., None]], 3))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, S1.CLIP); opt.step(); sched.step()
    net.eval()
    return net


def b10_controls(model, tr, va, device, tl, sym, bankT, steps):
    T = va.S.T
    dsyms = np.stack([[D.symbol(S1.LIB, s, T + 1 + j) for j in range(S1.HOR)] for s in S1.DST])
    htr, ctr, rtr = S1.encode_rows(model, tr, device, tl, sym)
    hva, cva, rva = S1.encode_rows(model, va, device, tl, sym)
    d = model.core.d
    true_ce = b10_ce_from_h(model.head, hva, rva, va, bankT, dsyms, device)
    const_net = train_const_head(tr, device, bankT, sym, S1.STEPS["B10"], d)
    const_ce = b10_ce_from_h(const_net.head, torch.zeros(len(rva), d), rva, va, bankT, dsyms, device)
    mean_h = htr.mean(0, keepdim=True).expand(len(rva), -1)
    abl_mean = b10_ce_from_h(model.head, mean_h, rva, va, bankT, dsyms, device)
    perm = np.random.default_rng(1).permutation(len(rva))
    abl_shuf = b10_ce_from_h(model.head, hva[perm], rva, va, bankT, dsyms, device)
    rel = lambda a, b: (b - a) / b
    out = dict(true_state=true_ce, constant_state_head_trained=const_ce, ablated_training_mean_state=abl_mean, ablated_shuffled_state=abl_shuf,
               relative_improvement_over_constant_state_head=rel(true_ce["overall"], const_ce["overall"]),
               relative_improvement_over_mean_ablation=rel(true_ce["overall"], abl_mean["overall"]),
               relative_improvement_over_shuffled_ablation=rel(true_ce["overall"], abl_shuf["overall"]),
               relative_improvement_distractor_over_constant=rel(true_ce["per_target"]["distractor"], const_ce["per_target"]["distractor"]),
               declared_criterion="overall and distractor-target normalised validation cross-entropy at least 2% lower than the trained constant-state head, the mean-state ablation and the shuffled-state ablation",
               distinct_codes_val=int(len({S1.code_tuple(c) for c in cva})), distinct_codes_train=int(len({S1.code_tuple(c) for c in ctr})))
    ok = all(out[k] >= 0.02 for k in ("relative_improvement_over_constant_state_head", "relative_improvement_over_mean_ablation",
                                      "relative_improvement_over_shuffled_ablation", "relative_improvement_distractor_over_constant"))
    out["criterion_met"] = bool(ok)
    return out


# ---------------- B11 supervision audit ----------------

def mutual_info_bits(a, b):
    n = len(a)
    ja, jb, jab = {}, {}, {}
    for x, y in zip(a, b):
        ja[x] = ja.get(x, 0) + 1; jb[y] = jb.get(y, 0) + 1; jab[(x, y)] = jab.get((x, y), 0) + 1
    return float(sum(c / n * math.log2((c / n) / ((ja[x] / n) * (jb[y] / n))) for (x, y), c in jab.items()))


def b11_audit(model, tr, va, device, tl, sym, cls_id):
    htr, ctr, rtr = S1.encode_rows(model, tr, device, tl, sym)
    hva, cva, rva = S1.encode_rows(model, va, device, tl, sym)
    cfg_tr = [tr.S.configs[r] for r, _ in rtr]
    cfg_va = [va.S.configs[r] for r, _ in rva]
    cls_va = [va.cls_tuple[r] for r, _ in rva]
    tr_classes = set(cls_id)
    unseen = np.array([c not in tr_classes for c in cls_va])
    out = dict(train_classes=len(cls_id), val_rows=len(rva), val_rows_in_unseen_classes=float(unseen.mean()),
               max_joint_class_accuracy_of_a_head_over_training_classes=float(1 - unseen.mean()))
    for fi, fname in ((1, "za"), (2, "zb")):
        ci = fi - 1
        rev_tr = np.array([tr.cls_tuple[r][1 + ci] is not None for r, _ in rtr])
        rev_va = np.array([va.cls_tuple[r][1 + ci] is not None for r, _ in rva])
        ytr = [cfg_tr[i][fi] for i in range(len(rtr))]
        yva = [cfg_va[i][fi] for i in range(len(rva))]
        # train-fit lookup code -> factor, applied to validation (factor decodability transferred across unseen units)
        grp = {}
        for n, c in enumerate(ctr):
            if rev_tr[n]:
                grp.setdefault(S1.code_tuple(c), []).append(ytr[n])
        maj = {c: max(set(v), key=v.count) for c, v in grp.items()}
        vals = [(maj.get(S1.code_tuple(cva[n])), yva[n]) for n in range(len(rva)) if rev_va[n]]
        seen = [(p, y) for p, y in vals if p is not None]
        # validation-only purity (exact oracle on the validation partition by code) and chance
        gv = {}
        for n, c in enumerate(cva):
            if rev_va[n]:
                gv.setdefault(S1.code_tuple(c), []).append(yva[n])
        pur = sum(max(v.count(x) for x in set(v)) for v in gv.values()) / max(1, sum(len(v) for v in gv.values()))
        allv = [yva[n] for n in range(len(rva)) if rev_va[n]]
        chance = max(allv.count(x) for x in set(allv)) / len(allv) if allv else None
        mi = mutual_info_bits([S1.code_tuple(cva[n]) for n in range(len(rva)) if rev_va[n]], allv) if allv else None
        out[fname] = dict(val_rows_where_revealed=int(rev_va.sum()), train_fit_lookup_accuracy_val=(float(np.mean([p == y for p, y in seen])) if seen else None),
                          fraction_unseen_code=float(1 - len(seen) / max(1, len(vals))), validation_only_code_purity=float(pur), majority_chance=chance,
                          mutual_information_bits_val=mi, entropy_bits_val=(float(-sum((allv.count(x) / len(allv)) * math.log2(allv.count(x) / len(allv)) for x in set(allv))) if allv else None))
    out["interpretation_note"] = ("Joint-class accuracy is capped by the fraction of validation rows whose (layout, za, zb) class occurs in training; "
                                  "factor-level purity and mutual information show whether the remembered factors are in the code regardless of that cap.")
    return out


# ---------------- accounting ----------------

def accounting(extra_rows=()):
    rows = [json.loads(x) for x in open(f"{OUT}/ledger.jsonl")] + list(extra_rows)
    rec = json.load(open(f"{OUT}/reconstructed_unledgered_runs.json"))["runs"]
    cpu = sum(r["user_cpu_seconds"] + r["system_cpu_seconds"] for r in rows) + sum(r["cpu_seconds"] for r in rec)
    wall = sum(r["wall_seconds"] for r in rows) + sum(r["wall_seconds"] for r in rec)
    gpu = sum(r["gpu_wall_seconds"] for r in rec)
    return dict(ledger_rows=len(rows), reconstructed_rows=len(rec), cpu_seconds=cpu, wall_seconds=wall, gpu_wall_seconds_reconstructed_and_estimated=gpu,
                cpu_hours=cpu / 3600, gpu_hours=gpu / 3600)


def main():
    t0, c0 = time.time(), time.process_time()
    man_path = "research/experiments/E01/m2/split_manifest.json"
    assert SP.verify_manifest(man_path)
    prior = accounting()
    res = dict(protocol="research/experiments/E01/m2/stage1b_protocol.md", prior_accounting=prior, torch=torch.__version__)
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
    res["panel"] = dict(n=PANEL_N, seed=77, distractor_states_cycled=True, monitored_every_steps=MON_EVERY, abort_after_consecutive_steps=COLLAPSE_STEPS)
    # ---- CPU versus MPS consistency for the stabilised model
    cons = dict(skipped=True)
    if use.type == "mps":
        cons = {}
        torch.manual_seed(3)
        mc = StabB11(4, 4, len(cls_id))
        mm = StabB11(4, 4, len(cls_id)).to("mps")
        mm.load_state_dict({k: v.to("mps") for k, v in mc.state_dict().items()})
        g = torch.Generator().manual_seed(5)
        ix = torch.randint(0, tr_c.R, (S1.BATCH,), generator=g)
        dsx = torch.randint(0, len(S1.DST), (S1.BATCH,), generator=g)
        tlc, symc = torch.from_numpy(tl_np).float() / 255.0, torch.from_numpy(sym_np)
        with torch.no_grad():
            hc, cc, _ = mc.core(S1.frames_of(tr_c, ix, dsx, tlc, symc), tr_c.aprev[ix])
            hm, cm, _ = mm.core(S1.frames_of(tr, ix.to(use), dsx.to(use), tl, sym), tr.aprev[ix.to(use)])
            lc, lm = mc.head(hc), mm.head(hm).cpu()
        cons["max_abs_logit_diff"] = float((lc - lm).abs().max())
        cons["code_agreement"] = float((cc == cm.cpu()).float().mean())
        cons["passes"] = cons["max_abs_logit_diff"] <= 5e-3 and cons["code_agreement"] >= 0.999
        if not cons["passes"]:
            use = dev_cpu
            tr, va = tr_c, S1.Split(S, rgb, lab, units, va_idx, dev_cpu, "val", rev)
            tl, sym, bankT = torch.from_numpy(tl_np).float() / 255.0, torch.from_numpy(sym_np), torch.from_numpy(bank_np)
            pidx, pds = pidx.cpu(), pds.cpu()
    res["device_consistency"], res["device_used"] = cons, str(use)
    # ---- pre-run verification
    pf = preflight(tr, use, tl, sym, bankT, cls_id, pidx, pds)
    res["preflight"] = pf
    json.dump(pf, open(f"{OUT}/stage1b_preflight.json", "w"), indent=1)
    import sys
    if not pf["passes"] or "--preflight-only" in sys.argv:
        res["stopped"] = "pre-run verification failed; full run not started" if not pf["passes"] else "preflight-only invocation"
        json.dump(res, open(f"{OUT}/stage1b_results.json", "w"), indent=1, default=str)
        print("PREFLIGHT", "FAILED" if not pf["passes"] else "OK", json.dumps(pf)[:3000])
        raise SystemExit(0 if pf["passes"] else 2)
    # ---- full run
    remaining_gpu = max(0.0, 3600 - prior["gpu_wall_seconds_reconstructed_and_estimated"])
    res["remaining_budget_at_start"] = dict(cpu_seconds=10800 - prior["cpu_seconds"], gpu_seconds=remaining_gpu)
    os.makedirs("checkpoints_stage1", exist_ok=True)
    import sys
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    if only and os.path.exists(f"{OUT}/stage1b_results.json"):
        prev = json.load(open(f"{OUT}/stage1b_results.json"))
        for k in ("B11", "B10"):
            if k in prev and k != only:
                res[k] = prev[k]
        res["note"] = f"{only} re-executed alone after a crash in the first invocation (b10_controls missing argument); the other model's record is from the first invocation"
    for kind, d_, L_ in (("B11", 4, 4), ("B10", 5, 4)):
        if only and kind != only:
            continue
        torch.manual_seed(0)
        m = (StabB11(d_, L_, len(cls_id)) if kind == "B11" else StabB10(d_, L_)).to(use)
        spent_gpu = sum(res[k]["train"]["wall_seconds"] for k in ("B11", "B10") if k in res and k != kind)
        tm, curve, mon = train_mon(kind, m, tr, use, S1.STEPS[kind], 0, tl, sym, bankT, cls_id, pidx, pds, remaining_gpu - spent_gpu)
        ck = f"checkpoints_stage1/{kind}_stab_s0.pt"
        torch.save(m.state_dict(), ck)
        r = dict(kind=kind, bits=d_ * int(math.log2(L_)), parameters=e0.n_params(m), train=tm, curve=curve, monitor=mon, checkpoint=ck,
                 checkpoint_sha256=hashlib.sha256(open(ck, "rb").read()).hexdigest(), device=str(use))
        ev = S1.evaluate_b11(m, tr, va, use, tl, sym, cls_id, "") if kind == "B11" else S1.evaluate_b10(m, tr, va, use, tl, sym, bankT, S.bank, 0)
        ev.pop("_codes_val", None); ev.pop("_rows_val", None)
        r["eval"] = ev
        r["checks"] = S1.capacity_checks(m, [tr, va], use, tl, sym)
        if kind == "B11":
            r["supervision_audit"] = b11_audit(m, tr, va, use, tl, sym, cls_id)
        else:
            r["controls"] = b10_controls(m, tr, va, use, tl, sym, bankT, S1.STEPS["B10"])
        res[kind] = r
        json.dump(res, open(f"{OUT}/stage1b_results.json", "w"), indent=1, default=str)
    res["resources_this_run"] = dict(wall_seconds=round(time.time() - t0, 1), cpu_seconds=round(time.process_time() - c0, 1),
                                     gpu_training_wall_seconds=round(sum(res[k]["train"]["wall_seconds"] for k in ("B11", "B10")), 1) if use.type == "mps" else 0.0,
                                     peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1))
    json.dump(res, open(f"{OUT}/stage1b_results.json", "w"), indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("device_used", "resources_this_run")}, indent=1))
    for k in ("B11", "B10"):
        print(k, res[k]["train"], res[k]["eval"].get("recovery_val", res[k]["eval"].get("downstream_value_val")))


if __name__ == "__main__":
    main()
