#!/bin/bash
cd /home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub
/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/.venv/bin/python run_report_4_2_hardening_1_3.py --sa-iters 150 --ga-pop-size 20 --ga-generations 15 --min-dataset-size 50 --min-minority-ratio 0.40 --output-root output/report_4_2_1_hardening_1_3
