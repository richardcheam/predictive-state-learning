#!/bin/bash
# Round 37, one seed: FZ, RP, Joint, Acont trainings from the existing Aonly checkpoint, then evaluation of every non-blind checkpoint with the region analysis
s=$1; cd /home/ubuntu; P="python3 oc01_baselines.py"; C="--out runs --data-dir data --seed $s --steps 6000 --device cuda"
$P train --run FZ_s$s --data B --init runs/Aonly_s$s.pt --freeze-enc $C
$P train --run RP_s$s --data B --init runs/Aonly_s$s.pt --replay $C
$P train --run Acont_s$s --data A --init runs/Aonly_s$s.pt $C
$P train --run Joint_s$s --data AB --out runs --data-dir data --seed $s --steps 12000 --device cuda
for r in FZ RP Acont Joint Aonly Bonly FT; do
  $P eval --ckpt runs/${r}_s$s.pt --out runs/eval37_${r}_s$s.json --data-dir data --branch-dir data_br --device cuda
done
for r in FZ RP Joint Acont; do $P examples --ckpt runs/${r}_s$s.pt --out runs/examples_${r}_s$s.npz --data-dir data --device cuda; done
echo SEED_DONE_$s
