"""Descriptive analysis of Stage 1 eval JSONs, training logs and examples (no new criteria). Usage: python oc01_analyze.py RUNDIR LOGDIR OUTDIR"""
import json, glob, os, re, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R, L, O = sys.argv[1:4]; os.makedirs(O, exist_ok=True)
ev = {os.path.basename(f)[5:-5]: json.load(open(f)) for f in glob.glob(R + "/eval_*.json")}
seeds = sorted({k.rsplit("_s", 1)[1] for k in ev}); res = {}
def S(c, s, task, reg, key): return np.array(ev[f"{c}_s{s}"][task][reg][key])
def pooled(c, task, reg, key, h=None):  # per-seed pooled sums
    return [S(c, s, task, reg, key)[:, h].sum() if h is not None else S(c, s, task, reg, key).sum() for s in seeds]
for task, cond, blind, kind in (("A", "Aonly", "Aonly_blind", "drawer"), ("B", "Bonly", "Bonly_blind", "block")):
    d = {}
    for reg in ("all", "contact", "free"):
        n = ev[f"{cond}_s0"][task][reg]["n_windows"]
        row = dict(n_windows=n)
        for h in range(3):
            row[f"impr_vs_copylast_h{h+1}"] = [float(1 - a / b) for a, b in zip(pooled(cond, task, reg, "num", h), pooled(cond, task, reg, "cnum", h))]
        row["impr_vs_blind_h3"] = [float(1 - a / b) for a, b in zip(pooled(cond, task, reg, "num", 2), pooled(blind, task, reg, "num", 2))]
        row["proprio_mse_h3_model"] = [float(S(cond, s, task, reg, "pmse")[:, 2].sum() / max(1, n)) for s in seeds]
        row["proprio_mse_h3_blind"] = [float(S(blind, s, task, reg, "pmse")[:, 2].sum() / max(1, n)) for s in seeds]
        if reg in ("contact", "free"):
            for lab in ("pred", "floor", "copylast"):
                row[f"probe_{kind}_{lab}_mse_per_window"] = [float(S(cond, s, task, reg, f"probe_{kind}_{lab}").sum() / max(1, n)) for s in seeds]
        d[reg] = row
    sw = pooled(cond, task, "all", "static_windows"); d["static_windows_total"] = [float(x) for x in sw]
    d["static_unmasked_mse_ratio_model_over_copylast"] = [float(a / b) for a, b in zip(pooled(cond, task, "all", "static_full"), pooled(cond, task, "all", "static_cfull"))]
    res[task] = d
# C zero-shot (descriptive; C inspected before; single-task models, no routing)
c = {}
for cond in ("Aonly", "Bonly"):
    c[cond] = {}
    for reg in ("all", "drawer_moves", "block_moves", "placement", "free"):
        n = ev[f"{cond}_s0"]["C"][reg]["n_windows"]
        c[cond][reg] = dict(n_windows=n, impr_vs_copylast_h3=[float(1 - a / b) for a, b in zip(pooled(cond, "C", reg, "num", 2), pooled(cond, "C", reg, "cnum", 2))])
res["C_zero_shot_descriptive"] = c
json.dump(res, open(O + "/g0_analysis.json", "w"), indent=1)
# learning curves from logs
curves = {}
for f in glob.glob(L + "/seed*.log"):
    for m in re.finditer(r"(\w+_s\d) step (\d+) loss ([0-9.]+)", open(f).read()): curves.setdefault(m.group(1), []).append((int(m.group(2)), float(m.group(3))))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, v in sorted(curves.items()):
    run = k.rsplit("_s", 1)[0]
    if run in ("Aonly", "Aonly_blind"): ax[0].plot(*zip(*v), label=k, lw=1, ls="--" if "blind" in k else "-")
    if run in ("Bonly", "Bonly_blind"): ax[1].plot(*zip(*v), label=k, lw=1, ls="--" if "blind" in k else "-")
for a, t in zip(ax, ("A: training loss (mean of last 100 steps)", "B: training loss")): a.set_title(t); a.set_xlabel("step"); a.set_yscale("log"); a.legend(fontsize=5, ncol=2)
plt.tight_layout(); plt.savefig(O + "/learning_curves.png", dpi=110); plt.close()
# qualitative examples for seed 0
for cond, task in (("Aonly", "A"), ("Bonly", "B")):
    f = f"{R}/examples_{cond}_s0.npz"
    if not os.path.exists(f): continue
    d = np.load(f); n = len(d[task + "_ratio"]); fig, ax = plt.subplots(3, n, figsize=(1.6 * n, 5))
    for i in range(n):
        for r, key in enumerate(("last", "gt", "pred")):
            im = d[f"{task}_{key}"][i]; ax[r, i].imshow(np.concatenate([im[:3], im[3:]], 2).transpose(1, 2, 0)); ax[r, i].axis("off")
        ax[0, i].set_title(f"err/copy {d[task + '_ratio'][i]:.2f}", fontsize=6)
    for r, t in enumerate(("last context", "truth h3", "prediction h3")): ax[r, 0].text(-5, 32, t, rotation=90, fontsize=6, va="center", ha="right")
    plt.suptitle(f"{cond} seed 0, contact windows: 4 best (left) and 4 worst (right); topview|front", fontsize=8); plt.tight_layout(); plt.savefig(f"{O}/examples_{cond}.png", dpi=120); plt.close()
print("ok")
