#!/bin/bash
# LP02 per-seed runner on the instance (Round 42). Order: primary V_A, V_B, shuffled control VM_A; then evaluations (P and L1 results are reused from LP01, not re-run) and examples.
# Same settings as LP01 except --latent-norm var; a crashed run is only RESUMED, never re-run with different settings. A non-finite loss aborts the run (no repair).
s=$1; cd /home/ubuntu; P="python3 oc01_baselines.py"; C="--out runs --data-dir data --seed $s --steps 6000 --device cuda --latent-norm var"
$P train --run V_A_s$s --data A --latent-weight 1 $C
$P train --run V_B_s$s --data B --latent-weight 1 $C
$P train --run VM_A_s$s --data A --latent-weight 1 --latent-shuffle $C
E="python3 lp01_eval.py --data-dir data --branch-dir data_br --seed $s --device cuda"
$E --ckpt runs/V_A_s$s.pt --task A --cond V --out runs/lp01_V_A_s$s.json --posthoc
$E --ckpt runs/V_B_s$s.pt --task B --cond V --out runs/lp01_V_B_s$s.json --posthoc
$E --ckpt runs/VM_A_s$s.pt --task A --cond VM --out runs/lp01_VM_A_s$s.json
for r in V_A V_B VM_A; do python3 oc01_baselines.py examples --ckpt runs/${r}_s$s.pt --out runs/examples_${r}_s$s.npz --data-dir data --device cuda; done
echo SEED_DONE_$s
