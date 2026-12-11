#!/bin/bash
# Stage B on the instance: two concurrent processes (episodes 0-47 and 48-95) on one GPU; each saves after every episode; DONE markers written at the end.
cd /home/ubuntu/jw/repo; export JEPAWM_DSET=/home/ubuntu/jw/data JEPAWM_LOGS=/home/ubuntu/jw/logs JEPAWM_HOME=/home/ubuntu/jw/repo JW01_OUT=/home/ubuntu/jw/outB JW01_MODE=plan JW01_MANIFEST=/home/ubuntu/jw/manifest MUJOCO_GL=egl PYTHONPATH=/home/ubuntu/jw/repo
mkdir -p $JW01_OUT; ../venv/bin/python setup_macros.py
( JW01_TAG=b1 JW01_BLOCK=0-47 ../venv/bin/python /home/ubuntu/jw/jw01_stageB.py --fname /home/ubuntu/jw/configs_B.yaml --debug > /home/ubuntu/jw/runB_b1.log 2>&1; echo $? > $JW01_OUT/EXIT_b1; touch $JW01_OUT/DONE_b1 ) &
( JW01_TAG=b2 JW01_BLOCK=48-95 ../venv/bin/python /home/ubuntu/jw/jw01_stageB.py --fname /home/ubuntu/jw/configs_B.yaml --debug > /home/ubuntu/jw/runB_b2.log 2>&1; echo $? > $JW01_OUT/EXIT_b2; touch $JW01_OUT/DONE_b2 ) &
wait
