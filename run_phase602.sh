#!/bin/bash
# Phase 6.0.2 launcher: closing the in-loop proxy gap of Sample STG (adds to the 6.0.0 / 6.0.1 runs).
# Variant "DP": STG-DualProxy = soft ANOVA + soft L1-LinearSVC surrogate in the gate loss, and the
#               true-cost mask check uses max AUC_AFTER_FS over ANOVA / ExtraTrees / LinearSVC.
# Variant "MC": STG-MultiCheck = ablation, original STG loss (soft ANOVA only) + the 3-selector check.
# Each variant: Model 2 (Madelon) x {Cost_1, Cost_2 (lambda 0.5), legacy} and PCMAC / BASEHOCK
# x k in {10, 20} x {Cost_1, legacy}, seeds 42-44, 20 size-matched controls per seed.
cd /home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub
PY=./.venv/bin/python
export LOKY_MAX_CPU_COUNT=${LOKY_MAX_CPU_COUNT:-2}
OUT=output/phase_6_0_2
LOG=$OUT/logs
mkdir -p $LOG
VAR=$1
if [ "$VAR" = "DP" ]; then
  STG="--fs-check multi --stg-l1-proxy --stg-name STG-DualProxy --stg-short STG-DP"; TAG=dp
elif [ "$VAR" = "MC" ]; then
  STG="--fs-check multi --stg-name STG-MultiCheck --stg-short STG-MC"; TAG=mc
else
  echo "usage: $0 DP|MC"; exit 1
fi
for c in v1 v2 legacy; do for s in 42 43 44; do
  setsid $PY run_phase_6_0_0_benchmark.py --track model2 --cost $c --lambda-size 0.5 --seeds $s --methods stg $STG \
    --output-root $OUT/model2_${c}_$TAG/seed$s > $LOG/model2_${c}_${TAG}_$s.log 2>&1 &
done; done
for t in pcmac basehock; do for k in 10 20; do for c in v1 legacy; do for s in 42 43 44; do
  setsid $PY run_phase_6_0_0_benchmark.py --track $t --cost $c --pseudo-gt-k $k --seeds $s --methods stg $STG \
    --output-root $OUT/${t}_k${k}_${c}_$TAG/seed$s > $LOG/${t}_k${k}_${c}_${TAG}_$s.log 2>&1 &
done; done; done; done
wait
echo "VARIANT $VAR DONE"
