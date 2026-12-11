#!/bin/bash
# one seed of G1: fine-tune the existing Aonly checkpoint on B (6000 steps), then evaluate
s=$1; cd /home/ubuntu; P="python3 oc01_baselines.py"
$P train --run FT_s$s --data B --init runs/Aonly_s$s.pt --out runs --data-dir data --seed $s --steps 6000 --device cuda
$P eval --ckpt runs/FT_s$s.pt --out runs/eval_FT_s$s.json --data-dir data --branch-dir data_br --device cuda
echo SEED_DONE_$s
