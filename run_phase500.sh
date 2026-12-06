#!/bin/bash
# Phase 5.0.0: run the three model tracks in parallel at the full spec budget, plus the
# Model 3 unsigned-beta baseline-only ablation used for the sign-interference comparison.
cd /home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub
PY=/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/.venv/bin/python
mkdir -p output/phase_5_0_0/logs
COMMON="--sa-iters 1000 --ga-pop-size 50 --ga-generations 40 --n-controls 20"
for m in model1 model2 model3; do
  $PY run_phase_5_0_0_benchmark.py --model $m $COMMON > output/phase_5_0_0/logs/$m.log 2>&1 &
done
$PY run_phase_5_0_0_benchmark.py --model model3 --unsigned-beta --baseline-only \
  --output-root output/phase_5_0_0/model3_unsigned_ablation > output/phase_5_0_0/logs/model3_unsigned.log 2>&1 &
wait
echo "ALL DONE"
