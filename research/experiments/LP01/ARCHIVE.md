# LP01 experimental archive (closed; classification unchanged: "No meaningful compatibility improvement")

Locked protocol: `protocol.md` (commit `6d4935b`). Results and report: `round41_report.md`, `results/` (per-seed evaluations `lp01_*.json`, training curves `*.train.json`, `decision.json`, `similarity.json`, `centered.json`, `checkpoint_sha256.txt`, figures). Code: `lp01_eval.py`, `lp01_decide.py`, `lp01_seed.sh`, `../OC01/oc01_baselines.py` (default behaviour unchanged by later edits). Large files are outside the repository in `~/oc01_stage1_artifacts/lp01/` (21 checkpoints, 15 example archives, logs); the data hashes are below. Locked evaluation data (`data_br`), SHA-256:

```
e513f6af85cfa7b6bd304d0060febe2610e5c9cc8d2f97d25862f4e528fedcb8  A_branch.npz
219d689262bce3c1c6a370b61712a421b2f88e934414d310e39d02f350fccbe6  B_branch.npz
9aa38504f30b858ad023455ae615ee1ae2043cfd6c1ee8f229b739a49dce2c37  C_branch.npz
```

## Preserved counterexample to the offset explanation

The post-hoc observation that failing L1 runs had offset-dominated latents is **incomplete**. **B seed 2** has encoder norm 2.0 and variance fraction 0.84 (the same regime as the two successful runs), yet its interchangeability index is **−0.19** (moment-matched baseline −0.80; improvement +0.60; fails C1; its horizon-3 error ratio 1.03 and branch correlation 0.84 against 0.67 pass C4, and C4 fails on this task only through B seeds 0 and 1). The offset pattern accompanies 3 of the 4 failed L1 runs (A seed 1, B seeds 0 and 1: variance fraction 0.00 to 0.11) and is absent in the fourth (B seed 2) and is therefore not a complete explanation.

## Not tested
The cause of the failures; the offset is a correlate across 15 runs, not an intervention. The LP02 follow-up (`../LP02` protocol) tests one specified change and cannot identify the cause by itself.
