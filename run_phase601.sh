#!/bin/bash
# Phase 6.0.1 launcher (adds to the Phase 6.0.0 runs, which are reused unchanged).
# Stage "L": legacy Report 4/5 cost (+N) on Models 1-3, all methods incl. Sample STG.
# Stage "M3": Model 3 (sparse linear) with Cost_1 and Cost_2 (lambda = 0.5, as in 6.0.0).
# Stage "CL": real data (RELATHE/PCMAC/BASEHOCK, k in {10, 20}) with the legacy cost.
cd /home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub
PY=./.venv/bin/python
export LOKY_MAX_CPU_COUNT=${LOKY_MAX_CPU_COUNT:-2}
OUT=output/phase_6_0_1
LOG=$OUT/logs
mkdir -p $LOG
STAGE=$1
if [ "$STAGE" = "L" ]; then
  for t in model1 model2 model3; do for s in 42 43 44; do
    setsid $PY run_phase_6_0_0_benchmark.py --track $t --cost legacy --seeds $s \
      --output-root $OUT/${t}_legacy/seed$s > $LOG/${t}_legacy_$s.log 2>&1 &
  done; done
fi
if [ "$STAGE" = "M3" ]; then
  for c in v1 v2; do for s in 42 43 44; do
    setsid $PY run_phase_6_0_0_benchmark.py --track model3 --cost $c --lambda-size 0.5 --seeds $s \
      --output-root $OUT/model3_${c}/seed$s > $LOG/model3_${c}_$s.log 2>&1 &
  done; done
fi
if [ "$STAGE" = "CL" ]; then
  for t in relathe pcmac basehock; do for k in 10 20; do for s in 42 43 44; do
    setsid $PY run_phase_6_0_0_benchmark.py --track $t --cost legacy --pseudo-gt-k $k --seeds $s \
      --output-root $OUT/${t}_k${k}_legacy/seed$s > $LOG/${t}_k${k}_legacy_$s.log 2>&1 &
  done; done; done
fi
wait
echo "STAGE $STAGE DONE"
