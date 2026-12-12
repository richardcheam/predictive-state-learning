#!/bin/bash
# runs both models sequentially on the same GPU (clean timings); same seed, same dataset => same start-goal pairs
cd /home/ubuntu/jw/repo; export JEPAWM_DSET=/home/ubuntu/jw/data JEPAWM_LOGS=/home/ubuntu/jw/logs JEPAWM_HOME=/home/ubuntu/jw/repo JW01_OUT=/home/ubuntu/jw/out MUJOCO_GL=egl PYTHONPATH=/home/ubuntu/jw/repo
../venv/bin/python setup_macros.py
for t in jepa dino; do JW01_TAG=$t ../venv/bin/python /home/ubuntu/jw/jw01_run.py --fname /home/ubuntu/jw/configs/pt_${t}_stageA.yaml --debug > /home/ubuntu/jw/run_$t.log 2>&1; echo RUN_${t}_DONE; done
