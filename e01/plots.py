"""Figures for the M1 report (matplotlib, Agg)."""
from __future__ import annotations

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT

from . import distractors as D
from . import world as W

COL = {"red": "#d62728", "blue": "#1f77b4", "yellow": "#e6b800", "green": "#2ca02c", "purple": "#9467bd", "grey": "#7f7f7f"}


def _draw_layout(ax, L, z, title):
    for y, row in enumerate(L.rows):
        for x, ch in enumerate(row):
            ax.add_patch(Rectangle((x, 6 - y), 1, 1, fc="#444" if ch == "#" else "#f4efe6", ec="#999", lw=0.5))
    za, zb, zq, zt = z
    for (x, y), c in ((L.item_a, za), (L.item_b, zb)):
        ax.text(x + 0.5, 6 - y + 0.5, "key", ha="center", va="center", color="w", fontsize=8, fontweight="bold",
                bbox=dict(boxstyle="round", fc=COL[c], ec="none"))
    for (x, y), c, lab in ((L.tile, zq, "q"), (L.tile2, zt, "t")):
        ax.add_patch(Rectangle((x + 0.1, 6 - y + 0.1), 0.8, 0.8, fc=COL[c], alpha=0.45, ec=COL[c]))
        ax.text(x + 0.5, 6 - y + 0.15, lab, ha="center", va="bottom", fontsize=7)
    qx, qy = L.tile
    ang = {0: 0, 1: -90, 2: 180, 3: 90}[L.final_dir]
    ax.annotate("", xy=(qx + 0.5 + 0.38 * np.cos(np.radians(ang)), 6 - qy + 0.5 + 0.38 * np.sin(np.radians(ang))),
                xytext=(qx + 0.5, 6 - qy + 0.5), arrowprops=dict(arrowstyle="-|>", color="k", lw=2))
    ax.plot([qx + 0.5], [6 - qy + 0.5], "ko", ms=8)
    ax.set_xlim(0, 7); ax.set_ylim(0, 7); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=9)


def _draw_view(ax, img, title):
    for i in range(7):
        for j in range(7):
            t, c, _ = img[i, j]
            name, col = IDX_TO_OBJECT[int(t)], IDX_TO_COLOR.get(int(c), "grey")
            fc = {"unseen": "#222", "wall": "#666", "empty": "#f4efe6", "floor": COL.get(col, "#ccc")}.get(name, COL.get(col, "#ccc"))
            ax.add_patch(Rectangle((i, 6 - j), 1, 1, fc=fc, ec="#999", lw=0.5))
            if name in ("key", "ball"):
                ax.text(i + .5, 6 - j + .5, name[0], ha="center", va="center", color="w", fontsize=8, fontweight="bold")
    ax.plot([3.5], [0.5], "k^", ms=8)
    ax.set_xlim(0, 7); ax.set_ylim(0, 7); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=9)


def env_figure(path, lib):
    z = ("red", "blue", "green", "red")
    fig, axs = plt.subplots(2, 5, figsize=(16, 7.2))
    desc = {"A": "spur 2, arms 2+2", "B": "spur 1, arms 2+2", "C": "spur 2, arms 1+2", "D": "spur 2, arms 2+1"}
    for ax, L in zip(axs[0], W.HIDDEN_LAYOUTS):
        _draw_layout(ax, L, z, f"Hidden layout {L.name} ({desc[L.name]})\nkeys in niches, query cell = arrow")
    _draw_layout(axs[0][4], W.VISIBLE, z, "Visible layout V (non-memory control)\nkeys in the query row")
    for k, (L, nm) in enumerate(((W.HIDDEN, "hidden A"), (W.VISIBLE, "visible V"))):
        T = W.script_length(L)
        env, imgs = W.explore(L, z, W.build_script(L, "ab", T))
        sy = [D.seq(lib, (0, 0), T, T + 1)[0]] * 2
        _draw_view(axs[1][k], D.overlay(imgs[-1], sy), f"Egocentric 7x7 view at the query ({nm})\nfar row: distractor overlay")
    for ax in axs[1][2:4]:
        ax.axis("off")
    ax = axs[1][4]
    for i, st in enumerate(D.states(lib)[:6]):
        for t, s_ in enumerate(D.seq(lib, st, 0, 30)):
            ax.add_patch(Rectangle((t, i), 1, 0.9, fc=COL[D.SYMBOL_COLOURS[s_]]))
    ax.set_xlim(0, 30); ax.set_ylim(0, 6); ax.set_xlabel("time step"); ax.set_yticks([]); ax.set_title("Distractor streams (library states)", fontsize=9)
    axs[1][2].text(0.0, 0.5, "Exploration scripts (per layout):\n ab / ba: visit both niches\n a / b: visit one niche\n none: visit neither\n"
                   "Hidden factors: key colours za, zb (4 each),\n tile colours zq, zt (2 each) = 64 combinations", fontsize=9, va="center")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def round6_figure(path, r1, r2):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    names = ["frequency", "uniform", "oracle"]
    x = np.arange(3)
    for k, (res, lab, off) in enumerate(((r1, "B = 1 bit", -0.2), (r2, "B = 2 bits", 0.2))):
        lo = [float(res[n]["d_min"]) for n in names]; hi = [float(res[n]["d_max"]) for n in names]
        ax.bar(x + off, hi, 0.4, label=lab, alpha=0.85)
        ax.bar(x + off, lo, 0.4, color="k", alpha=0.25)
    ax.set_xticks(x); ax.set_xticklabels(["training-frequency\nweights", "uniform\nweights", "task-aware\noracle"])
    ax.set_ylabel("downstream accuracy D over optimal encoders\n(dark = minimum, bar = maximum)")
    ax.set_title("Round 6: exact finite-state diagnostic"); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def bits_figure(path, hidden, cap_rows):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    labels, vals, cols = ["lossless H(z)", "decision classes\nR_term0", "sequential\nwitness bits"], \
        [hidden["H_z"], hidden["R_term0"], hidden["witness_bits"]], ["#999", "#1f77b4", "#2ca02c"]
    for r in cap_rows:
        labels.append(f"R_pred0, m={r['m']}\n({r['lib'][:14]})")
        vals.append(r["R_pred0"]); cols.append("#d62728")
    ax.bar(range(len(vals)), vals, color=cols)
    ax.axhline(hidden["witness_bits"], color="#2ca02c", ls="--", lw=1)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("bits"); ax.set_title("Information requirements (hidden family): decisions need far fewer bits than prediction")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def seq_figure(path, series):
    """series: list of (title, [(label, values, marker), ...]) ; values are state counts per time step."""
    fig, axs = plt.subplots(1, len(series), figsize=(5.8 * len(series), 4.0), sharey=True)
    for ax, (name, curves) in zip(np.atleast_1d(axs), series):
        for label, vals, mk in curves:
            ax.plot(np.arange(len(vals)), np.log2(vals), mk + "-", label=label, ms=4)
        ax.set_title(name, fontsize=9); ax.set_xlabel("time step t"); ax.legend(fontsize=6)
    np.atleast_1d(axs)[0].set_ylabel("log2(states) at step t")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def dist_figure(path, rows, pairs):
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.scatter([math.log2(r["classes"]) for r in rows], [r["predictability"] for r in rows], s=6, alpha=0.3)
    for n, lo, hi in pairs:
        ax.plot([math.log2(n)] * 2, [lo["predictability"], hi["predictability"]], "r-", lw=1.5)
    ax.set_xlabel("distractor predictive information demand  log2(#predictive classes), one distractor")
    ax.set_ylabel("mean conditional entropy of next symbol (bits)\nhigher = less predictable")
    ax.set_title("Predictability varies at fixed information demand (red)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def values_figure(path, fam):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    names = list(fam)
    w = 0.25
    for k, (key, lab) in enumerate((("V_o", "current observation V(o_T)"), ("V_h", "history V(h_T)"), ("V_s", "privileged V(s_T)"))):
        ax.bar(np.arange(len(names)) + (k - 1) * w, [float(fam[n][key]) for n in names], w, label=lab)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("expected decision value"); ax.legend(fontsize=7)
    ax.set_title("Exact oracle values: memory matters only in the hidden family")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def measurability_figure(path, strict):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    names = list(strict)
    feats = W.FEATURE_NAMES
    w = 0.8 / len(names)
    for k, n in enumerate(names):
        ax.bar(np.arange(len(feats)) + k * w, strict[n], w, label=n)
    ax.set_xticks(np.arange(len(feats)) + 0.4 - w / 2); ax.set_xticklabels(feats, fontsize=8)
    ax.set_ylabel("fraction of candidates where the\nfeature is strictly observation-measurable")
    ax.legend(fontsize=7); ax.set_title("Outcome-feature measurability")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def coverage_figure(path, summary, attrs):
    """Left: coverage across the whole bank under each diagnostic; right: effect on evaluation-set membership."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    c = summary["n_min=5"]
    names = ["step coverage\n(mean over bank)", "pairs fully covered\n(local key)", "pairs with outcome\ntransitions covered", "candidates with\n3-gram proxy met"]
    vals = [c["mean_step_coverage"], c["frac_pairs_fully_covered"], c["frac_pairs_outcome_transitions_covered"], c["frac_candidates_ngram_covered"]]
    axs[0].bar(range(4), vals, color=["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728"])
    axs[0].set_xticks(range(4)); axs[0].set_xticklabels(names, fontsize=7); axs[0].set_ylim(0, 1.05)
    axs[0].set_ylabel("fraction of (config, candidate) pairs"); axs[0].set_title("Coverage across the whole candidate bank (n_min = 5)", fontsize=9)
    steps = [("base: identifiable,\ndecision-dependent,\ninformative", attrs["base"]), ("+ chosen candidate\nlocally covered", attrs["ev_prev"]),
             ("+ outcome transitions,\n+ an optimal candidate\ncovered (primary)", attrs["evalset"]), ("+ 3-gram proxy\n(sensitivity)", attrs["ev_ngram"])]
    axs[1].bar(range(4), [v for _, v in steps], color="#9467bd")
    for i, (_, v) in enumerate(steps):
        axs[1].text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    axs[1].set_xticks(range(4)); axs[1].set_xticklabels([n for n, _ in steps], fontsize=7)
    axs[1].set_ylabel("(config, objective) pairs"); axs[1].set_title("Evaluation-set membership under each diagnostic", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def diversity_figure(path, ev_by_ls, layouts, scripts, div):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6))
    M = np.array([[ev_by_ls.get((l, s), 0) for s in scripts] for l in layouts])
    im = axs[0].imshow(M, cmap="Blues")
    axs[0].set_xticks(range(len(scripts))); axs[0].set_xticklabels(scripts); axs[0].set_yticks(range(len(layouts))); axs[0].set_yticklabels(layouts)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            axs[0].text(j, i, M[i, j], ha="center", va="center", fontsize=8)
    axs[0].set_xlabel("exploration script"); axs[0].set_ylabel("layout"); axs[0].set_title("Evaluation pairs by layout and script", fontsize=9)
    names = ["pairs", "configurations", "independent units\n(layout, za, zb)", "planning figure\n(full H1 rule)"]
    vals = [div["pairs"], div["configs"], div["units"], 619]
    axs[1].bar(range(4), vals, color=["#aec7e8", "#aec7e8", "#1f77b4", "#d62728"])
    for i, v in enumerate(vals):
        axs[1].text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    axs[1].set_xticks(range(4)); axs[1].set_xticklabels(names, fontsize=7)
    axs[1].set_title("Counting units versus the planning figure", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
