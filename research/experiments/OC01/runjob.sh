#!/bin/bash
S=/private/tmp/claude-501/s/004538793312/scratchpad/ccl
export PYTHONPATH=$S/cpu MUJOCO_GL=glfw PYTHONNOUSERSITE=1 OC01_MAXA=$6
C=/Users/macbookpro/Desktop/git/predictive-state-learning/research/experiments/OC01/oc01_collect.py
cd $S/cpu
if [ "$1" = collect ]; then $S/venv/bin/python $C collect $2 $3 $4 $5 $S/data/$7.npz; else $S/venv/bin/python $C branch $2 $4 $5 $S/data/$7.npz; fi
