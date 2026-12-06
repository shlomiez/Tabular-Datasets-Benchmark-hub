#!/bin/bash
# Phase 6.0.0 launcher. Stage "calib": Cost_2 lambda calibration on seed 41 (not an evaluation seed).
# Stage "A1"/"A2": Part A synthetic benchmark with Cost_1 / Cost_2 (one process per track x seed).
# Stage "C": Part C real-world benchmark (Cost_1), k in {10, 20}.
cd /home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub
PY=./.venv/bin/python
export LOKY_MAX_CPU_COUNT=${LOKY_MAX_CPU_COUNT:-4}
LOG=output/phase_6_0_0/logs
mkdir -p $LOG
STAGE=$1
LAMBDA=${2:-0.5}
if [ "$STAGE" = "calib" ]; then
  for t in model1 model2; do for l in 0.1 0.25 0.5; do
    setsid $PY run_phase_6_0_0_benchmark.py --track $t --cost v2 --lambda-size $l --seeds 41 --methods ga stg \
      --ga-pop-size 30 --ga-generations 20 --n-controls 0 \
      --output-root output/phase_6_0_0/calibration/${t}_lambda$l > $LOG/calib_${t}_$l.log 2>&1 &
  done; done
fi
if [ "$STAGE" = "A1" ] || [ "$STAGE" = "A2" ]; then
  COST=v1; [ "$STAGE" = "A2" ] && COST=v2
  for t in model1 model2; do for s in 42 43 44; do
    setsid $PY run_phase_6_0_0_benchmark.py --track $t --cost $COST --lambda-size $LAMBDA --seeds $s \
      --output-root output/phase_6_0_0/${t}_${COST}/seed$s > $LOG/${t}_${COST}_$s.log 2>&1 &
  done; done
fi
if [ "$STAGE" = "C" ]; then
  for t in relathe pcmac basehock; do for k in 10 20; do for s in 42 43 44; do
    setsid $PY run_phase_6_0_0_benchmark.py --track $t --cost v1 --pseudo-gt-k $k --seeds $s \
      --output-root output/phase_6_0_0/${t}_k${k}_v1/seed$s > $LOG/${t}_k${k}_$s.log 2>&1 &
  done; done; done
fi
wait
echo "STAGE $STAGE DONE"
