"""Round 23: minimal symbolic-percept memory experiment (CPU only, one seed, development split only).

Inputs per step: the 7x7 MiniGrid observation as symbols (object and colour one-hots; nothing else from the simulator), the previous
action, and a declared external clock. Persistent state: a finite scalar quantised code (the only carried quantity); the transition
network that computes it is wide and stateless. Factor-wise heads read the code only. Protocol:
research/experiments/E01/m2/memory/memory_protocol.md (committed before any training).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from . import design_audit as DA
from . import inference as I
from . import split as SP
from . import stage1 as S1
from . import world as W

OUT = "research/experiments/E01/m2/memory"
KC = W.KEY_COLOURS
LAYOUTS = "ABCD"
NACT, PW = S1.NACT, 49 * 12
D_M, L_LEV, WIDTH, HEAD_W = 4, 4, 256, 128             # budget 4 x log2(4) = 8 bits; computational width 256
STEPS, BATCH, LR, WD, CLIP = 3000, 32, 1e-3, 1e-4, 1.0
PANEL_N, MON_EVERY, COLLAPSE_STEPS = 128, 50, 200
CKPTS = (0, 50, 200, 1000)
CPU_BUDGET_S = 1800.0
UNREV = 4
KEY_OBJ = 5


# ---------------- data ----------------

class Data:
    def __init__(self):
        man = "research/experiments/E01/m2/split_manifest.json"
        assert SP.verify_manifest(man)
        self.S, self.base, self.lab, self.units = S1.build_dev_cached()
        assert not (set(self.units) & {tuple(u) for u in json.load(open(man))["units"]["test"]})
        S = self.S
        self.T = S.T
        self.tr = [i for i, u in enumerate(self.units) if SP.split_of(u) == "train"]
        self.va = [i for i, u in enumerate(self.units) if SP.split_of(u) == "val"]
        self.Str, self.Sva = I.subset_configs(S, self.tr), I.subset_configs(S, self.va)
        self.rev = S1.revealed_sets(self.Str)
        self.script = [c[0] for c in S.configs]
        self.layout = np.array([LAYOUTS.index(c[0][0]) for c in S.configs])
        self.za = np.array([KC.index(c[1]) for c in S.configs])
        self.zb = np.array([KC.index(c[2]) for c in S.configs])
        self.revealed = np.array([all(self.rev[s]) for s in self.script])           # both key colours revealed by the script
        ap = np.full((S.R, self.T + 1), NACT, dtype=np.int64)
        ap[:, 1:] = S.actions
        self.aprev = torch.from_numpy(ap)
        self._determination()
        self.exp, self.car, _, _ = DA.explainers(S, self.tr)
        uh = DA.uhat_table(S, self.exp)
        self.uh = {}
        for L in LAYOUTS:
            ref = uh[f"{L}/ab"]
            assert all(np.array_equal(ref, uh[s]) for s in uh if s[0] == L), "selector differs between scripts of one layout"
            self.uh[LAYOUTS.index(L)] = ref                                         # (G, K, 4, 4)
        self.G, self.K = ref.shape[0], ref.shape[1]
        self.U = I.utility_tables(S, S1.UTIL)                                       # (G, R, K) realised simulator outcomes (not the fitted selector)
        self.percepts = {}

    def _determination(self):
        S = self.S
        lab3 = [self.layout, self.za, self.zb]
        pref, _ = I._prefix_suffix_keys(self.Str)
        Rt, T = self.Str.R, self.T
        det = np.zeros((3, Rt, T + 1), bool)
        for t in range(T + 1):
            g = defaultdict(list)
            for r in range(Rt):
                g[pref[r][t]].append(r)
            for idx in g.values():
                for f in range(3):
                    if len({int(lab3[f][self.tr[i]]) for i in idx}) == 1:
                        det[f, idx, t] = True
        self.monotone = bool(all(not (det[f, :, t] & ~det[f, :, t + 1]).any() for f in range(3) for t in range(T)))
        self.tdet = {}
        for r, i in enumerate(self.tr):
            for f in range(3):
                first = next((t for t in range(T + 1) if det[f, r, t:].all()), T + 1)
                key = (self.script[i], f)
                self.tdet[key] = max(self.tdet.get(key, 0), first)
        self.det_group_vs_script_mismatch = int(sum(det[f, r, t] != (t >= self.tdet[(self.script[i], f)])
                                                    for r, i in enumerate(self.tr) for f in range(3) for t in range(T + 1)))
        y = np.full((3, S.R, T + 1), UNREV, dtype=np.int64)
        for i in range(S.R):
            for f in range(3):
                t0 = self.tdet[(self.script[i], f)]
                if t0 <= T:
                    y[f, i, t0:] = lab3[f][i]
        self.y = torch.from_numpy(y)

    def percept(self, mode="main"):
        """(R, T+1, 588) float: 49 cells x (6 object one-hot + 6 colour one-hot). Built from the observation symbols only."""
        if mode in self.percepts:
            return self.percepts[mode]
        if mode == "act":
            x = torch.zeros(self.S.R, self.T + 1, PW)
        else:
            obj = torch.from_numpy(self.base[..., 0].reshape(self.S.R, self.T + 1, 49).astype(np.int64))
            col = torch.from_numpy(self.base[..., 1].reshape(self.S.R, self.T + 1, 49).astype(np.int64))
            if mode == "blind":
                col = torch.where(obj == KEY_OBJ, torch.zeros_like(col), col)
            x = torch.cat([Fn.one_hot(obj, 6), Fn.one_hot(col, 6)], -1).float().reshape(self.S.R, self.T + 1, PW)
        self.percepts[mode] = x
        return x


# ---------------- oracles under a fixed generative prior ----------------

def choice_from_mixture(D, mix):
    """mix: list of (weight, layout, A, B). Expected utility under the fixed prior; lowest-index argmax over candidates."""
    ev = 0.0
    for w, lay, A, B in mix:
        ev = ev + w * D.uh[lay][:, :, A][:, :, :, B].mean((2, 3))
    return ev.argmax(1)                                                       # (G,)


def value_row(D, r, choice):
    """Realised utility from the simulator's outcomes for configuration r (D.U), not the fitted selector's prediction."""
    return float(np.mean([D.U[g, r, choice[g]] for g in range(D.G)]))


def selector_value_row(D, r, choice):
    return float(np.mean([D.uh[D.layout[r]][g, choice[g], D.za[r], D.zb[r]] for g in range(D.G)]))


def oracles(D):
    """Fixed-prior oracles: uniform independent key colours; unrevealed factors uniform; no use of validation-support information."""
    S = D.S
    allc = list(range(4))
    okeys = S.obs_keys[:, -1]
    grp = defaultdict(list)
    for i in D.tr:
        grp[int(okeys[i])].append(i)
    out = {}
    for nm, rows in (("val", D.va), ("train", D.tr)):
        rec = defaultdict(list)
        for r in rows:
            rv = D.revealed[r]
            ch_h = choice_from_mixture(D, [(1, D.layout[r], [D.za[r]] if rv else allc, [D.zb[r]] if rv else allc)])
            ch_a = choice_from_mixture(D, [(1, D.layout[r], allc, allc)])
            ch_0 = choice_from_mixture(D, [(0.25, L, allc, allc) for L in range(4)])
            members = grp.get(int(okeys[r]))
            if members:
                zas, zbs = {int(D.za[i]) for i in members}, {int(D.zb[i]) for i in members}
                A, B = ([int(D.za[members[0]])] if len(zas) == 1 else allc), ([int(D.zb[members[0]])] if len(zbs) == 1 else allc)
                cnt = defaultdict(int)
                for i in members:
                    cnt[int(D.layout[i])] += 1
                ch_o = choice_from_mixture(D, [(c / len(members), L, A, B) for L, c in cnt.items()])
            else:
                ch_o = ch_0
            for k, ch in (("V_h", ch_h), ("V_o", ch_o), ("V_a", ch_a), ("V_0", ch_0)):
                rec[(k, bool(rv))].append(value_row(D, r, ch))
        res = {}
        for k in ("V_h", "V_o", "V_a", "V_0"):
            res[k] = dict(revealed=float(np.mean(rec[(k, True)])), unrevealed=float(np.mean(rec[(k, False)])),
                          all=float(np.mean(rec[(k, True)] + rec[(k, False)])))
        res["EVM_revealed"] = res["V_h"]["revealed"] - res["V_o"]["revealed"]
        out[nm] = res
    return out


# ---------------- model ----------------

class Memory(nn.Module):
    """m_t = FSQ(f(m_{t-1}, percept_t, a_{t-1}, clock_t)): f is a wide MLP whose activations are never carried; the code is the only carrier."""

    def __init__(self, mode="main"):
        super().__init__()
        self.mode, self.d, self.L = mode, D_M, L_LEV
        self.f = nn.Sequential(nn.Linear(PW + NACT + 1 + 31 + D_M, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH), nn.ReLU(), nn.Linear(WIDTH, D_M))
        self.heads = nn.ModuleDict({n: nn.Sequential(nn.Linear(D_M, HEAD_W), nn.ReLU(), nn.Linear(HEAD_W, 5)) for n in ("layout", "za", "zb")})

    def quant(self, z):
        u = (torch.tanh(z) + 1) / 2 * (self.L - 1)
        q = u + (torch.round(u) - u).detach()
        return q / (self.L - 1) * 2 - 1, torch.round(u).long()

    def step(self, m_prev, x, a, t):
        B = x.shape[0]
        clock = Fn.one_hot(torch.full((B,), t), 31).float()
        mp = torch.zeros_like(m_prev) if self.mode == "cur" else m_prev
        z = self.f(torch.cat([x, Fn.one_hot(a, NACT + 1).float(), clock, mp], 1))
        m, c = self.quant(z)
        return m, c, z

    def forward(self, x, a):
        B, T1 = x.shape[:2]
        m = torch.zeros(B, self.d)
        ms, cs, zs = [], [], []
        for t in range(T1):
            m, c, z = self.step(m, x[:, t], a[:, t], t)
            ms.append(m); cs.append(c); zs.append(z)
        return torch.stack(ms, 1), torch.stack(cs, 1), torch.stack(zs, 1)

    def logits(self, ms):
        return {n: h(ms) for n, h in self.heads.items()}


def loss_fn(model, ms, y):
    lg = model.logits(ms)
    return sum(Fn.cross_entropy(lg[n].reshape(-1, 5), y[i].reshape(-1)) / math.log(5) for i, n in enumerate(("layout", "za", "zb"))) / 3


def gnorm(params):
    return float(math.sqrt(sum(float(p.grad.pow(2).sum()) for p in params if p.grad is not None)))


def grad_norms(model):
    return dict(transition=gnorm(model.f.parameters()), heads=gnorm(model.heads.parameters()))


# ---------------- evaluation ----------------

@torch.no_grad()
def forward_rows(model, D, rows, mode):
    x = D.percept(mode)[rows]
    return model(x, D.aprev[rows])


@torch.no_grad()
def evaluate(model, D, orc, mode, split="val"):
    rows = D.va if split == "val" else D.tr
    ms, cs, zs = forward_rows(model, D, rows, mode)
    T = D.T
    lg = model.logits(ms)
    pred = {n: lg[n][:, T].argmax(-1).numpy() for n in lg}
    r = np.array(rows)
    rv = D.revealed[r]
    out = dict(rows=len(rows), revealed_rows=int(rv.sum()))
    out["layout_acc"] = float((pred["layout"] == D.layout[r]).mean())
    out["za_acc_revealed"] = float((pred["za"][rv] == D.za[r][rv]).mean())
    out["zb_acc_revealed"] = float((pred["zb"][rv] == D.zb[r][rv]).mean())
    out["joint_factors_acc_revealed"] = float(((pred["za"] == D.za[r]) & (pred["zb"] == D.zb[r]) & (pred["layout"] == D.layout[r]))[rv].mean())
    out["unrevealed_predicted_on_unrevealed_rows"] = float(((pred["za"][~rv] == UNREV) & (pred["zb"][~rv] == UNREV)).mean())
    out["unrevealed_predicted_wrongly_on_revealed_rows"] = float(((pred["za"][rv] == UNREV) | (pred["zb"][rv] == UNREV)).mean())
    out["chance_colour_accuracy"] = 0.25
    # mid-sequence accuracy against the per-step label (colour or unrevealed), all rows
    yt = D.y[:, r]
    out["per_step_label_accuracy_mean_over_steps"] = {n: float(np.mean([(lg[n][:, t].argmax(-1) == yt[i][:, t]).float().mean() for t in range(T + 1)]))
                                                      for i, n in enumerate(("layout", "za", "zb"))}
    out["distinct_final_codes"] = int(len({tuple(c) for c in cs[:, T].tolist()}))
    # decisions from the heads only (no configuration identifier in the readout); realised simulator outcomes
    allc = list(range(4))
    fb = choice_from_mixture(D, [(0.25, L, allc, allc) for L in range(4)])
    vals, agree, selv = [], [], []
    for n_, rr in enumerate(r):
        lay = int(pred["layout"][n_])
        if lay >= 4:
            ch = fb
        else:
            a_ = int(pred["za"][n_]); b_ = int(pred["zb"][n_])
            ch = choice_from_mixture(D, [(1, lay, [a_] if a_ < 4 else allc, [b_] if b_ < 4 else allc)])
        vals.append(value_row(D, rr, ch))
        selv.append(selector_value_row(D, rr, ch))
        rvv = bool(D.revealed[rr])
        ch_or = choice_from_mixture(D, [(1, D.layout[rr], [D.za[rr]] if rvv else allc, [D.zb[rr]] if rvv else allc)])
        agree.append(bool((ch == ch_or).all()))
    vals, agree = np.array(vals), np.array(agree)
    o = orc["val" if split == "val" else "train"]
    out["decision_value"] = dict(revealed=float(vals[rv].mean()), unrevealed=float(vals[~rv].mean()), all=float(vals.mean()))
    evm = o["EVM_revealed"]
    out["memory_value_recovery_revealed"] = (float(vals[rv].mean()) - o["V_o"]["revealed"]) / evm if evm > 0 else None
    out["oracle_prior"] = dict(V_h=o["V_h"]["revealed"], V_o=o["V_o"]["revealed"], V_a=o["V_a"]["revealed"], V_0=o["V_0"]["revealed"])
    out["unrevealed_rows_value_vs_prior_oracle"] = dict(model=float(vals[~rv].mean()), V_h_prior=o["V_h"]["unrevealed"], V_o_prior=o["V_o"]["unrevealed"])
    out["decision_tuple_agreement_with_fixed_prior_oracle"] = dict(revealed_rows=float(agree[rv].mean()), unrevealed_rows=float(agree[~rv].mean()))
    # unrevealed handling, separately: prediction of the class, and per-factor wrong colour claims on unrevealed rows
    out["unrevealed_rows_detail"] = dict(both_factors_predicted_unrevealed=float(((pred["za"][~rv] == UNREV) & (pred["zb"][~rv] == UNREV)).mean()),
                                         any_colour_claimed=float(((pred["za"][~rv] < 4) | (pred["zb"][~rv] < 4)).mean()),
                                         layout_correct=float((pred["layout"][~rv] == D.layout[r][~rv]).mean()))
    # per-factor retention: accuracy at each step on rows already revealed at that step
    ret = {}
    for fi, nm in ((1, "za"), (2, "zb")):
        acc = []
        for t in range(T + 1):
            msk = (yt[fi][:, t] < 4)
            acc.append(float((lg[nm][:, t].argmax(-1)[msk] == yt[fi][:, t][msk]).float().mean()) if msk.any() else None)
        ret[nm] = acc
    out["retention_accuracy_by_step_on_revealed_rows"] = ret
    # compositional validation: per unit and per colour (validation units are unseen (layout, za, zb) combinations)
    per_unit = {}
    for n_, rr in enumerate(r):
        if rv[n_]:
            u = D.units[rows[n_]]
            e = per_unit.setdefault("/".join(map(str, u)), [])
            e.append(bool(pred["za"][n_] == D.za[rr]) and bool(pred["zb"][n_] == D.zb[rr]) and bool(pred["layout"][n_] == D.layout[rr]))
    out["per_unit_joint_factor_accuracy_revealed"] = {k: float(np.mean(v)) for k, v in per_unit.items()}
    out["per_colour_accuracy_revealed"] = {nm: {KC[c]: (float((pred[nm][rv][D.__dict__[nm][r][rv] == c] == c).mean()) if (D.__dict__[nm][r][rv] == c).any() else None) for c in range(4)}
                                          for nm in ("za", "zb")}
    out["max_abs_difference_selector_prediction_vs_realised_value"] = float(np.abs(np.array(selv) - vals).max())
    return out


@torch.no_grad()
def panel_stats(model, D, pidx, mode):
    ms, cs, zs = forward_rows(model, D, pidx, mode)
    T = D.T
    fin = {tuple(c) for c in cs[:, T].tolist()}
    allc = {tuple(c) for c in cs.reshape(-1, model.d).tolist()}
    return dict(distinct_final_codes=len(fin), distinct_codes_all_steps=len(allc), preact_saturated_fraction=float((torch.tanh(zs).abs() > 0.99).float().mean()),
                preact_std=float(zs.std()), final_preact_std_across_rows=float(zs[:, T].std(0).mean()))


def train_model(model, D, orc, mode, steps, pidx, abort_rule, cpu_cap):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    X = D.percept(mode)
    tr = torch.tensor(D.tr)
    curve, mon, cks = [], [], {}
    aborted, cs0 = None, None
    t0, c0 = time.time(), time.process_time()
    ck_set = {c for c in CKPTS if c < steps}

    def checkpoint(n):
        model.eval()
        cks[str(n)] = evaluate(model, D, orc, mode)
        model.train()

    model.train()
    for step in range(steps):
        if step in ck_set:
            checkpoint(step)
        sel = torch.randint(0, len(D.tr), (BATCH,), generator=g)
        rows = tr[sel]
        ms, cs, zs = model(X[rows], D.aprev[rows])
        loss = loss_fn(model, ms, D.y[:, rows])
        if not torch.isfinite(loss):
            aborted = f"non-finite loss at update {step}"
            break
        opt.zero_grad(); loss.backward()
        if step % MON_EVERY == 0 or step == steps - 1:
            ps = panel_stats(model, D, pidx, mode)
            mon.append(dict(updates=step, loss=round(float(loss.detach()), 5), grad_norms=grad_norms(model), **ps))
            if abort_rule:
                if ps["distinct_final_codes"] == 1:
                    cs0 = step if cs0 is None else cs0
                    if step - cs0 >= COLLAPSE_STEPS:
                        aborted = f"global code collapse on the fixed panel for {step - cs0} consecutive updates (since update {cs0})"
                        break
                else:
                    cs0 = None
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step(); sched.step()
        if step % 100 == 0 or step == steps - 1:
            curve.append(dict(update=step, loss=round(float(loss.detach()), 5)))
        if time.process_time() - c0 > cpu_cap:
            aborted = "CPU budget exhausted"
            break
    if aborted is None:
        checkpoint(steps)
    final = evaluate(model, D, orc, mode)
    return dict(wall_seconds=round(time.time() - t0, 1), cpu_seconds=round(time.process_time() - c0, 1), updates_done=(curve[-1]["update"] + 1) if curve else 0,
                aborted=aborted), curve, mon, cks, final


# ---------------- verification before training ----------------

def witness(D):
    """Constructive time-indexed machine (exact on every development configuration) for the factor label, over (symbolic percept, action) inputs."""
    out = {}
    for nm, idx in (("train", D.tr), ("val", D.va), ("dev", D.tr + D.va)):
        Ssub = I.subset_configs(D.S, idx)
        L = [(int(D.layout[i]), int(D.za[i]) if D.revealed[i] else None, int(D.zb[i]) if D.revealed[i] else None) for i in idx]
        sb = I.sequential_bounds(Ssub, L)
        cl = I.greedy_machine(Ssub, L)
        w = I.build_witness(Ssub, sb, L, cl)
        out[nm] = dict(terminal_labels=len(set(L)), lower_bound_states=int(max(sb["L"])), machine_states_per_step=[len(set(c.values())) for c in cl],
                       max_states=max(len(set(c.values())) for c in cl), deterministic=w["deterministic"], exact=w["exact"], bits=w["bits"])
    full = 4 * (16 + 1)
    out["full_grid_factored_terminal_classes"] = full
    out["full_grid_factored_bits_ceiling"] = math.ceil(math.log2(full))
    out["full_grid_intermediate_states_upper_bound"] = 4 * 5 * 5
    out["budget_bits"] = D_M * int(math.log2(L_LEV))
    out["note"] = ("dev rows: exact constructive machine verified by simulation on all 1,040 configurations; full-grid figures (4 layouts x 16 colour pairs + 4 unrevealed "
                   "= 68 terminal classes; at most 4 x 5 x 5 = 100 partially revealed intermediate states) are counting arguments, not simulated, because the held-out units cannot be enumerated")
    return out


def verify_revelation(D):
    """Round 24: check the revelation labels against observable key evidence, never against the absence of alternatives in the population."""
    from minigrid.core.constants import COLOR_TO_IDX
    S, T = D.S, D.T
    pref, _ = I._prefix_suffix_keys(S)
    ylab = D.y.numpy()
    # (1) identical observation-action histories never receive conflicting labels (all development configurations, every step)
    conflicts = groups = 0
    for t in range(T + 1):
        g = defaultdict(set)
        for r in range(S.R):
            g[pref[r][t]].add(tuple(int(ylab[f, r, t]) for f in range(3)))
        groups += len(g)
        conflicts += sum(1 for v in g.values() if len(v) > 1)
    # (2) colour evidence: a colour label is allowed only once a key of that colour has actually appeared in the observation history
    obj = D.base[..., 0].reshape(S.R, T + 1, 49)
    col = D.base[..., 1].reshape(S.R, T + 1, 49)
    viol, checked, slack = 0, 0, []
    for r in range(S.R):
        for f, arr in ((1, D.za), (2, D.zb)):
            t0 = D.tdet[(D.script[r], f)]
            if t0 > T:
                continue
            checked += 1
            ci = COLOR_TO_IDX[KC[arr[r]]]
            seen = [t for t in range(T + 1) if ((obj[r, t] == KEY_OBJ) & (col[r, t] == ci)).any()]
            if not seen or seen[0] > t0:
                viol += 1
            else:
                slack.append(t0 - seen[0])
    # (3) counterfactual evidence: pairs of configurations that differ only in the factor; the observation must differ from a colour-independent time
    pairs = defaultdict(dict)
    for r, c in enumerate(S.configs):
        pairs[(c[0], 1, c[2], c[3], c[4])][c[1]] = r
        pairs[(c[0], 2, c[1], c[3], c[4])][c[2]] = r
    fd = defaultdict(set); npairs = defaultdict(int)
    for (script, f, _, _, _), vals in pairs.items():
        items = list(vals.values())
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = S.obs_keys[items[i]], S.obs_keys[items[j]]
                d = np.nonzero(a != b)[0]
                fd[(script, f)].add(int(d[0]) if len(d) else None)
                npairs[(script, f)] += 1
    bad = []
    for (script, f) in sorted(D.tdet):
        if f == 0:
            continue
        t0, fds = D.tdet[(script, f)], fd.get((script, f), set())
        if t0 > T:
            ok = fds <= {None} and npairs[(script, f)] > 0
        else:
            ok = len(fds) == 1 and None not in fds and next(iter(fds)) <= t0 and npairs[(script, f)] > 0
        if not ok:
            bad.append(dict(script=script, factor=("za", "zb")[f - 1], label_time=t0, first_observation_differences=sorted(map(str, fds)), pairs=npairs[(script, f)]))
    return dict(identical_history_groups=groups, conflicting_label_groups=conflicts, colour_evidence_cells_checked=checked, colour_evidence_violations=viol,
                max_label_delay_after_first_colour_appearance=int(max(slack)) if slack else None, counterfactual_script_factor_pairs_failing=bad,
                counterfactual_pair_counts={f"{k[0]}:{('za','zb')[k[1]-1]}": v for k, v in sorted(npairs.items()) if k[1] > 0},
                passes=bool(conflicts == 0 and viol == 0 and not bad))


def preflight(D, model_cls):
    out = dict(mandatory=["percept_leakage", "gradients", "pre_quantisation_sensitivity", "quantiser", "code_only_replay", "witness_within_budget", "revelation_verified", "decision_uses_realised_outcomes", "sealed_test"])
    res = {}
    # 1. percepts are functions of the observation only: identical within every prefix group (train and val), and no percept uses a configuration field
    S = D.S
    X = D.percept("main")
    pref, _ = I._prefix_suffix_keys(S)
    bad = 0
    for t in range(D.T + 1):
        seen = {}
        for r in range(S.R):
            k = pref[r][t]
            if k in seen:
                bad += int(not torch.equal(X[r, t], X[seen[k], t]))
            else:
                seen[k] = r
    res["percept_leakage"] = dict(prefix_groups_with_differing_percepts=bad, passes=bad == 0)
    # 2. witness
    wt = witness(D)
    res["witness_within_budget"] = dict(dev_bits=wt["dev"]["bits"], full_grid_bits_ceiling=wt["full_grid_factored_bits_ceiling"], budget_bits=wt["budget_bits"],
                                         dev_exact=wt["dev"]["exact"], passes=bool(wt["dev"]["exact"] and wt["dev"]["bits"] <= wt["budget_bits"] and wt["full_grid_factored_bits_ceiling"] <= wt["budget_bits"]))
    res["witness"] = wt
    rv_ = verify_revelation(D)
    rv_["label_times_monotone"] = D.monotone
    rv_["passes"] = bool(rv_["passes"] and D.monotone)
    rv_["original_failed_check_retained_group_vs_script_equality_mismatches"] = D.det_group_vs_script_mismatch
    res["revelation_verified"] = rv_
    # 3-5. model checks
    torch.manual_seed(0)
    m = model_cls("main")
    m.train()
    rows = torch.tensor(D.tr[:BATCH])
    ms, cs, zs = m(X[rows], D.aprev[rows])
    loss = loss_fn(m, ms, D.y[:, rows])
    loss.backward()
    gn = grad_norms(m)
    res["gradients"] = dict(norms=gn, passes=all(math.isfinite(v) and v > 1e-6 for v in gn.values()))
    with torch.no_grad():
        perm = torch.roll(torch.arange(BATCH), 7)
        z2 = m(X[rows][perm], D.aprev[rows])[2]
        dz = float((zs[:, -1] - z2[:, -1]).abs().mean())                       # original criterion (final step), retained
        per_step, informative = [], []
        for t in range(D.T + 1):
            mp = ms[:, t - 1] if t else torch.zeros(BATCH, D_M)
            a = m.step(mp, X[rows][:, t], D.aprev[rows][:, t], t)[2]
            b = m.step(mp, X[rows][perm][:, t], D.aprev[rows][:, t], t)[2]
            per_step.append(float((a - b).abs().mean()))
            if bool((X[rows][:, t] != X[rows][perm][:, t]).any()):
                informative.append(t)
        sens = float(np.mean([per_step[t] for t in informative])) if informative else 0.0
    res["pre_quantisation_sensitivity"] = dict(one_step_mean_abs_dz_over_informative_steps=sens, informative_steps=len(informative), threshold=1e-3, min_informative_steps=5,
                                               per_step=per_step, passes=bool(sens >= 1e-3 and len(informative) >= 5),
                                               original_failed_check_retained=dict(final_step_mean_abs_dz=dz, threshold=1e-3, passes=dz >= 1e-3,
                                                                                    reason="the final percept is identical across all configurations"))
    zz = torch.rand(2000, D_M) * 2 - 1
    u = (torch.tanh(zz) + 1) / 2 * (L_LEV - 1)
    near = torch.round(u) + (u - torch.round(u)) * 0.5
    zq = torch.tensor([-0.9, -0.2, 0.2, 0.9], requires_grad=True)
    q, _ = m.quant(zq); q.sum().backward()
    res["quantiser"] = dict(bin_perturbation_invariant=bool((torch.round(near) == torch.round(u)).all()), straight_through_grad_min=float(zq.grad.abs().min()),
                            levels=L_LEV, dims=D_M, bits=D_M * int(math.log2(L_LEV)),
                            passes=bool((torch.round(near) == torch.round(u)).all() and zq.grad.abs().min() > 0))
    # code-only replay: recompute every step from the stored previous code and that step's inputs alone
    with torch.no_grad():
        ms, cs, zs = m(X[rows], D.aprev[rows])
        mism = 0
        for t in range(1, D.T + 1):
            m_t, c_t, _ = m.step(ms[:, t - 1], X[rows][:, t], D.aprev[rows][:, t], t)
            mism += int((c_t != cs[:, t]).any(1).sum())
    res["code_only_replay"] = dict(mismatching_steps=mism, steps_checked=BATCH * D.T, passes=mism == 0)
    rng = np.random.default_rng(3)
    ok_eval, mism = True, 0
    for r_ in rng.choice(S.R, 40, replace=False):
        ch = rng.integers(0, D.K, D.G)
        ok_eval &= abs(value_row(D, int(r_), ch) - float(np.mean([D.U[g, r_, ch[g]] for g in range(D.G)]))) < 1e-12
    for r_ in range(S.R):
        mism += int((D.uh[D.layout[r_]][:, :, D.za[r_], D.zb[r_]] != D.U[:, r_, :]).sum())
    res["decision_uses_realised_outcomes"] = dict(evaluation_values_read_from_simulator_utility_table=bool(ok_eval),
                                                   fitted_selector_vs_simulator_utility_mismatches_over_all_dev_configurations=mism,
                                                   passes=bool(ok_eval))
    res["sealed_test"] = dict(test_units_enumerated=0, passes=True)
    out["informational_not_mandatory"] = dict(distinct_final_codes_on_panel_at_init=None)
    out.update(res)
    out["passes"] = bool(all(res[k]["passes"] for k in out["mandatory"]))
    return out


def main():
    smoke = "--smoke" in sys.argv
    tag = "memory_smoke" if smoke else "memory"
    steps = 60 if smoke else STEPS
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else ["main", "cur", "act", "blind"]
    os.makedirs(OUT, exist_ok=True)
    t0, c0 = time.time(), time.process_time()
    D = Data()
    res = dict(protocol=f"{OUT}/memory_protocol.md", smoke=smoke, torch=torch.__version__, device="cpu", test_units_enumerated=0,
               budget=dict(state_dims=D_M, levels=L_LEV, bits=D_M * int(math.log2(L_LEV)), transition_width=WIDTH, head_width=HEAD_W, steps=steps, batch=BATCH, cpu_seconds_cap=CPU_BUDGET_S),
               configurations=dict(train=len(D.tr), val=len(D.va)))
    res["oracles_fixed_prior"] = oracles(D)
    json.dump(res, open(f"{OUT}/{tag}_oracles.json", "w"), indent=1)
    pf = preflight(D, Memory)
    res["preflight"] = pf
    json.dump(pf, open(f"{OUT}/{tag}_preflight.json", "w"), indent=1, default=str)
    if "--prep-only" in sys.argv or not pf["passes"]:
        res["stopped"] = "prep only" if pf["passes"] else "mandatory pre-run criterion failed; no override; no training"
        json.dump(res, open(f"{OUT}/{tag}_results.json", "w"), indent=1, default=str)
        print("PREFLIGHT", "OK" if pf["passes"] else "FAILED", {k: pf[k]["passes"] for k in pf["mandatory"]})
        raise SystemExit(0 if pf["passes"] else 2)
    orc = res["oracles_fixed_prior"]
    pidx = torch.tensor(np.random.default_rng(77).choice(D.tr, PANEL_N, replace=False))
    prior_cpu = sum(r["user_cpu_seconds"] + r["system_cpu_seconds"] for r in map(json.loads, open(f"{OUT}/ledger.jsonl")))
    res["cumulative_cpu_seconds_before_training"] = prior_cpu
    for mode in only:
        spent = time.process_time() - c0
        remaining = CPU_BUDGET_S - prior_cpu - spent
        if remaining < 60:
            res[mode] = dict(mode=mode, skipped="cumulative CPU budget exhausted before this model")
            continue
        torch.manual_seed(0)
        m = Memory(mode)
        tm, curve, mon, cks, fin = train_model(m, D, orc, mode, steps, pidx, abort_rule=(mode == "main"), cpu_cap=min(450.0, remaining - 30))
        res[mode] = dict(mode=mode, parameters=sum(p.numel() for p in m.parameters()), train=tm, curve=curve, monitor=mon, checkpoints=cks, final_val=fin,
                         final_train=evaluate(m, D, orc, mode, "train"))
        torch.save(m.state_dict(), f"checkpoints_stage1/memory_{mode}{'_smoke' if smoke else ''}.pt")
        json.dump(res, open(f"{OUT}/{tag}_results.json", "w"), indent=1, default=str)
        print(mode, tm, fin["memory_value_recovery_revealed"])
    res["resources_this_run"] = dict(wall_seconds=round(time.time() - t0, 1), cpu_seconds=round(time.process_time() - c0, 1))
    json.dump(res, open(f"{OUT}/{tag}_results.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
