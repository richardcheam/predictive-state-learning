#!/bin/bash
# LP01 per-seed runner on the instance (Round 41). Order: primary L1 first, then the shuffled control, then the L10 sensitivity runs; then all evaluations and examples.
# No hyperparameter is changed anywhere; a crashed run is only RESUMED from its checkpoint (train is resumable), never re-run with different settings.
s=$1; cd /home/ubuntu; P="python3 oc01_baselines.py"; C="--out runs --data-dir data --seed $s --steps 6000 --device cuda"
$P train --run L1_A_s$s --data A --latent-weight 1 $C
$P train --run L1_B_s$s --data B --latent-weight 1 $C
$P train --run M_A_s$s --data A --latent-weight 1 --latent-shuffle $C
$P train --run L10_A_s$s --data A --latent-weight 10 $C
$P train --run L10_B_s$s --data B --latent-weight 10 $C
E="python3 lp01_eval.py --data-dir data --branch-dir data_br --seed $s --device cuda"
$E --ckpt runs/L1_A_s$s.pt --task A --cond L1 --out runs/lp01_L1_A_s$s.json --posthoc
$E --ckpt runs/L1_B_s$s.pt --task B --cond L1 --out runs/lp01_L1_B_s$s.json --posthoc
$E --ckpt runs/Aonly_s$s.pt --task A --cond P --out runs/lp01_P_A_s$s.json --posthoc
$E --ckpt runs/Bonly_s$s.pt --task B --cond P --out runs/lp01_P_B_s$s.json --posthoc
$E --ckpt runs/M_A_s$s.pt --task A --cond M --out runs/lp01_M_A_s$s.json
$E --ckpt runs/L10_A_s$s.pt --task A --cond L10 --out runs/lp01_L10_A_s$s.json --posthoc
$E --ckpt runs/L10_B_s$s.pt --task B --cond L10 --out runs/lp01_L10_B_s$s.json --posthoc
for r in L1_A L1_B M_A L10_A L10_B; do python3 oc01_baselines.py examples --ckpt runs/${r}_s$s.pt --out runs/examples_${r}_s$s.npz --data-dir data --device cuda; done
echo SEED_DONE_$s
