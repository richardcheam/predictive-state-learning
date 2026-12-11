#!/bin/bash
# OC01 Round 34 cloud dry run (NOT EXECUTED until the owner approves a maximum of $0.25).
# Hard limits: instance deleted by a local watchdog 30 minutes after creation (about $0.18 at $0.35/h) even if this script fails;
# on-instance training capped at 600 s by --max-seconds and by timeout. Nothing is provisioned unless this script is run.
set -u
DATA=${DATA:?path to data dir with A_train_*, B_train_*, A_val_*, B_val_*, C_test_*.npz}
BR=${BR:?path to branch dir}
CODE=$(dirname "$0")
tnr status --no-wait --json            # confirm no instances exist
tnr create --gpu a6000 --num-gpus 1 --vcpus 8 --template base --disk 100 -y   # interactive prompts, if any, are answered by hand
ID=$(tnr status --no-wait --json | python3 -c "import sys,json; d=json.load(sys.stdin); print(d[0]['id'] if isinstance(d,list) and d else '')")
[ -n "$ID" ] || { echo "no instance id"; exit 1; }
( sleep 1800; tnr delete "$ID" -y; echo "watchdog deleted $ID at $(date)" >> watchdog.log ) &  WD=$!
until tnr status --no-wait --json | grep -q RUNNING; do sleep 10; done
tnr scp "$CODE/oc01_baselines.py" "$ID:/home/ubuntu/"; tnr scp "$DATA" "$ID:/home/ubuntu/data"; tnr scp "$BR" "$ID:/home/ubuntu/data_br"
# 600 s of real training (Aonly, seed 99, unused for science), logging steps/s, peak VRAM and data-batch time; checkpoint resumable
tnr connect "$ID" <<'REMOTE'
cd /home/ubuntu && nvidia-smi --query-gpu=name,memory.total --format=csv && timeout 700 python3 oc01_baselines.py train --run dry_Aonly_s99 --seed 99 --data A --steps 6000 --max-seconds 600 --out runs --data-dir data --device cuda
exit
REMOTE
tnr scp "$ID:/home/ubuntu/runs" ./cloud_dryrun_runs
tnr delete "$ID" -y; kill $WD 2>/dev/null
tnr status --no-wait --json            # verify no instance remains
