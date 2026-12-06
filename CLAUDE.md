# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project
Project Goal: The overall goal of this project is Dataset Hardening for Feature Selection (FS) Benchmarking. Differentiable FS algorithms often suffer from overfitting or are evaluated on deceptively "easy" high-dimensional datasets where classifiers can exploit spurious noise correlations to get high performance without capturing the true Ground Truth (GT).
It is also used to generate and synthetic "easy" datasets (Madelon-like and spiked-covariance) and try to harden them as a prestep of hardening true datasets.
We address the hardening problem by framing dataset hardening as a combinatorial sample-selection optimization problem.


There are two independent layers of instructions already in the repo that Claude Code should honor together with this file:
- `AGENTS.md` (repo root)
- `.github/instructions/copilot-instructions.md`, `.github/instructions/plotting-style.instructions.md`, `.github/instructions/run-artifacts.instructions.md` — these apply automatically to matching files (plotting code, pipeline/experiment code) and encode required output/plotting conventions in more detail than this file. Read them before touching `src/pipeline.py`, `src/experiment.py`, `concrete_tabicl_pipeline.py`, `plot_results.py`, or `src/plotting.py`.

## Common Commands

When running python commands, never use `source .venv/bin/activate`. Instead, call `./.venv/bin/python` directly.

```bash
./.venv/bin/python main.py                     # Run the full benchmark pipeline (reads config.yml)
./.venv/bin/python main.py --config other.yml --resume-output-dir output/<timestamp>   # Resume from checkpoints into a NEW output dir
./.venv/bin/python plot_results.py --concrete  # Aggregate *_concrete_metrics.csv across an output dir and plot
```

Synthetic dataset generation (each has `--help` for full CLI):

```bash
./.venv/bin/python generate_madelon_like_dataset.py       # sklearn make_classification-based Madelon-like generator -> data/*.npz
./.venv/bin/python generate_spiked_covariance.py --snr 1.0   # sparse spiked-covariance synthetic data -> data/*.npz
```

Hardening / difficulty-tuning experiments (each has `--help`; these are research scripts, not part of the core pipeline):

```bash
./.venv/bin/python run_snr_impact_experiment.py           # SNR sweep + peeling + SA/GA subset optimization on spiked-covariance data
./.venv/bin/python run_hardening_benchmark.py --track spiked xor madelon linear   # Multi-seed, multi-track hardening benchmark (spiked/xor/madelon/linear); madelon regenerates the dataset fresh per seed
./.venv/bin/python run_madelon_optuna_search.py --mode redundancy-free    # Optuna search for an easy, redundancy-free Madelon config (feeds run_hardening_benchmark.py --madelon-config)
./.venv/bin/python run_madelon_optuna_search.py --mode nonlinear          # Optuna search for an easy, non-linear (hypercube) Madelon config, fixed |GT|=5
./.venv/bin/python optimization_peeling_experiment.py     # SA/GA subset optimization over a spiked-covariance dataset
./.venv/bin/python build_snr_madelon_report.py            # Builds a .docx/.md advisor report from experiment output dirs
```

There is no test suite, linter, or type-checker configured in this repo (no `pytest.ini`/`conftest.py`, no `ruff`/`mypy` config). `test.py` at the repo root is a scratch/experiment script, not an automated test — do not treat it as a test target.

## Architecture

**Entry point → orchestration → subsystems.** `main.py` loads `config.yml` into `src.config.ExperimentConfig`, resolves paths via `src.config.resolve_paths` (env vars `THESIS_BASE_DIR` / `THESIS_DATA_ROOT` / `THESIS_OUTPUT_DIR` override the defaults), and calls `src.pipeline.run_pipeline`, which is the sole orchestrator tying together:

- `src/data_preprocessing.py` — loads `.mat`/`.npz` datasets (via `build_dataset_paths`/`load_available_datasets`), extracts `(X, y)` from heterogeneous dataset shapes, encodes labels, and scales per-fold arrays.
- `src/hyperparameters.py` — returns dataset-group-specific STG/LSPIN/ExtraTrees hyperparameters (`get_hyperparameters`), keyed on hardcoded dataset-name buckets (small microarray-style vs. medium/large synthetic). Adding a new dataset name requires adding it to one of these buckets or the function raises.
- `src/feature_selection.py` — wraps the external `featselectlib` STG/LSPIN implementations and Concrete Autoencoder. It resolves `project-featselectlib` from the repo root or the parent directory at import time (`sys.path` injection), so that library may live outside this repo — do not assume it's vendored here.
- `src/experiment.py` — the core CV/experiment engine: runs one fold across baseline + STG + LSPIN (`run_fold_experiment`), sweeps feature ratios or lambda values across folds (`run_dataset_experiment`), and separately runs single-split selectors (Concrete Autoencoder, prefilter baselines) via `run_single_split_selector_experiment`. Implements per-dataset checkpointing (`checkpoint_key`, `save_checkpoint`/`load_checkpoint`) so interrupted runs can resume — this is why `resume_output_dir` only supplies checkpoint *source* data while a fresh timestamped output dir is always created for new results.
- `src/model_training.py` — fits/evaluates the downstream predictor, either `etree` (ExtraTreesClassifier) or `tabiclv2` (TabICLClassifier from the `tabicl` package, with disk-offload caching).
- `src/peeling.py` — the "peeling procedure": iteratively subsamples a training set (stratified, 10% removed per round) until a low-AUC (hard) threshold is reached or a minimum size `tau` is hit. Used both inside the CV pipeline (`use_peeling` in config) and by the standalone hardening experiment scripts at the repo root.
- `src/plotting.py` — implements the plotting conventions from `.github/instructions/plotting-style.instructions.md` (stable method→marker/color identities, train=solid/test=dashed, AUC+accuracy side-by-side panels).

**Config-driven selector/model matrix.** `config.yml` controls which datasets (`dataset_names`), feature selectors (`feature_selectors`: `stg`, `lspin`, `concrete_autoencoder`, plus baseline variants), feature-selection strategy (`feature_selection_method`: `features_ratio` sweeps `feature_ratios`, `lamda_tuning` sweeps paired STG/LSPIN lambda values from `lambda_ranges_by_dataset`), and downstream model (`prediction_model_type`: `etree` or `tabiclv2`) are run. `stg`/`lspin` go through the cross-validated path (`run_dataset_experiment`); everything else goes through the single-split path. Concrete Autoencoder is only valid when `prediction_model_type: tabiclv2` — the pipeline raises otherwise.

**Standalone hardening/generation scripts are a separate track from the pipeline.** The root-level `generate_*`, `run_*_experiment*`, `run_hardening_benchmark.py`, `run_madelon_optuna_search.py`, `optimization_peeling_experiment.py`, and `build_snr_madelon_report.py` scripts operate on synthetic data generation and difficulty calibration; they import shared pieces from `src/` (e.g. `src.hardening`, `src.peeling`, `src.utils`) and from each other (e.g. `run_hardening_benchmark.py --track madelon` auto-discovers `run_madelon_optuna_search.py`'s `best_config.json` output), but are not invoked by `main.py`/`src/pipeline.py`. Treat them as independent CLI tools with their own `--output-root` conventions, not as part of the core benchmark pipeline's contract.

## Output Conventions

- Every `python main.py` run creates a new timestamped directory under `output/` (or `THESIS_OUTPUT_DIR`); nothing is ever overwritten in place.
- Standard pipeline outputs in the run directory: `iterative_feature_curve_summary.csv`, `iterative_feature_curve_fold_results.csv`, `iterative_feature_curve_loss_history.csv`, `feature_selector_results.csv` (single-split selectors), `hyperparameters.yaml`, a copy of the effective `config.yml`, and a `plots/` subfolder.
- Concrete Autoencoder runs additionally write per-dataset `<dataset>_concrete_metrics.csv`; `plot_results.py --concrete` aggregates these into `concrete_metrics_summary.csv` and `plots_concrete_summary/`.
- `tabicl_cache/` is a disk-offload cache for TabICLv2 runs — treat as disposable, not a source of truth.
- Do not edit files under `output/`, `reports/`, or dataset files under `data/` unless the task explicitly requires it (per `AGENTS.md`).



# Shell Execution Rules
- Never use Bash variables (e.g., `$var`, `$!`, `$DIR`), subshells, or environment expansion in single-line tool commands, as they trigger `simple_expansion` permission prompts.
- Prefer single, simple commands without expansion.
