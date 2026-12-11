#!/bin/bash
# OC01 supervised Thunder Compute session (corrected in Round 35). Commands below are the ones that actually worked in the Round 35 dry run.
# NOT a spending cap: terminating training does not stop billing; only `tnr delete` does. A supervisor (the agent or the owner) must delete the instance.
# Corrections: 6 included vCPUs, `--mode prototyping`, `--disk-size-gb`, instance identified by set difference of ids before/after creation,
# cleanup on any failure, steps/s from steps completed in the session, no credentials uploaded (the instance only receives code and data).
set -u
before=$(tnr status --json 2>/dev/null | python3 -c "import sys,json;t=sys.stdin.read();print(' '.join(i['id'] for i in json.loads(t[t.index('['):])))")
[ -z "$before" ] || { echo "instances already exist: $before"; exit 1; }
cleanup() { [ -n "${ID:-}" ] && tnr delete "$ID" -y; tnr status --json; }
trap cleanup EXIT
tnr create --mode prototyping --gpu a6000 --num-gpus 1 --vcpus 6 --template base --disk-size-gb 100 -y --json < /dev/null || exit 1
ID=$(tnr status --json 2>/dev/null | python3 -c "import sys,json;t=sys.stdin.read();d=json.loads(t[t.index('['):]);assert len(d)==1;print(d[0]['id'])") || exit 1
until tnr status --json 2>/dev/null | grep -q '"RUNNING"'; do sleep 10; done
tnr scp oc01_baselines.py "$ID:/home/ubuntu/" && tnr scp data "$ID:/home/ubuntu/" || exit 1
# remote: dependency check, then training in two stages to test checkpoint recovery (60 s, then resume)
tnr connect "$ID" <<'REMOTE'
cd /home/ubuntu && python3 -c 'import torch,numpy;assert torch.cuda.is_available()' && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
timeout 100 python3 oc01_baselines.py train --run dry_Aonly_s99 --seed 99 --data A --steps 6000 --max-seconds 60 --out runs --data-dir data --device cuda
timeout 620 python3 oc01_baselines.py train --run dry_Aonly_s99 --seed 99 --data A --steps 6000 --max-seconds 540 --out runs --data-dir data --device cuda
exit
REMOTE
tnr scp "$ID:/home/ubuntu/runs" ./cloud_runs
