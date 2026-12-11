#!/bin/bash
# one seed of G0: 4 trainings then evaluations; resumable (train skips finished runs; eval skipped if json exists)
s=$1; cd /home/ubuntu
P="python3 oc01_baselines.py"; C="--out runs --data-dir data --seed $s --steps 6000 --device cuda"
$P train --run Aonly_s$s --data A $C
$P train --run Bonly_s$s --data B $C
$P train --run Aonly_blind_s$s --data A --blind $C
$P train --run Bonly_blind_s$s --data B --blind $C
for r in Aonly Bonly Aonly_blind Bonly_blind; do
  b=""; case $r in *blind) b="--blind";; esac
  [ -f runs/eval_${r}_s$s.json ] || $P eval --ckpt runs/${r}_s$s.pt $b --out runs/eval_${r}_s$s.json --data-dir data --branch-dir data_br --device cuda
done
for r in Aonly Bonly; do $P examples --ckpt runs/${r}_s$s.pt --out runs/examples_${r}_s$s.npz --data-dir data --device cuda; done
echo SEED_DONE_$s
