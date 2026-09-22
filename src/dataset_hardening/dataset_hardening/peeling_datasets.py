# -----------------------------------------------------------------------------
#  main_Include_Convert_Data_2_Hard.py  – **Refactored**
# -----------------------------------------------------------------------------
# This version keeps the original peeling logic but wraps it in an *outer loop*
# over all feature‑selection algorithms (mirroring the structure of `run_benchmark.py`).
#
# ➊  Uses `get_sorted_algorithms('All')` to iterate through every FS algorithm in
#     the canonical order defined in *utilities.py*.
# ➋  For each algorithm it runs the *exact* peeling routine from the original
#     script, saving output with `save_results` / `save_results_All` to the
#     **Convert Data 2 Hard** path.
# ➌  Preserves all thresholds, dataset‑label updates, and safety checks.
# -----------------------------------------------------------------------------

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from configs.config import *
from utilities     import *

import os, glob, time, scipy.io, multiprocessing as mp
import numpy  as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import MinMaxScaler


# --------------------------------------------------
#  GLOBALS & PATHS
# --------------------------------------------------
seed               = peeling_seed          # defined in configs/config.py
np.random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)

core_number        = "Core_1_"                 # used in label file naming
convert_out_path   = convert_data_hard_path_Source
results_xlsx_root  = os.path.join(convert_out_path, "Change Log")

# --------------------------------------------------
#  PILOT CONTROL – algorithm count limit
#  Set to None to run all algorithms.
#  Remove or set to None before a full production run.
# --------------------------------------------------
MAX_ALGORITHMS = 3

# Pre‑load Light_Results (for LowT computation)
# Pre‑load Light_Results (for LowT computation)
light_results = pd.read_parquet(path_output_excel_FS + "Light_feature_selection_benchmark.parquet")

# --------------------------------------------------
#  Registry paths
# --------------------------------------------------
_ELIGIBILITY_REGISTRY_PATH = os.path.join(
    convert_data_hard_path_Source, 'registry', 'dataset_scenario_eligibility.parquet')
_ELIGIBILITY_REGISTRY_XLSX = os.path.join(
    convert_data_hard_path_Source, 'registry', 'dataset_scenario_eligibility.xlsx')

_RUN_REGISTRY_PATH = os.path.join(
    convert_data_hard_path_Source, 'registry', 'dataset_run_registry.parquet')
_RUN_REGISTRY_XLSX = os.path.join(
    convert_data_hard_path_Source, 'registry', 'dataset_run_registry.xlsx')

# Final hard-dataset output trees
_FINAL_HARD_ROOT            = os.path.join(convert_data_hard_path_Source, 'final_hard_datasets')
_FINAL_HARD_INTERESTING     = os.path.join(_FINAL_HARD_ROOT, 'hard_interesting')
_FINAL_HARD_NOT_INTERESTING = os.path.join(_FINAL_HARD_ROOT, 'hard_not_interesting')

# Global article-summary registry (populated only for accepted scenarios)
_ARTICLE_SUMMARY_PATH = os.path.join(
    convert_data_hard_path_Source, 'registry', 'hard_dataset_article_summary.parquet')
_ARTICLE_SUMMARY_XLSX = os.path.join(
    convert_data_hard_path_Source, 'registry', 'hard_dataset_article_summary.xlsx')


# --------------------------------------------------
#  Algorithm scope definitions
# --------------------------------------------------

_SCOPE_ORDERS = {
    'All': [
        'ETree', 'AdaBoost', 'Univariate', 'low_variance', 'SVC', 'LS', 'MCFS', 'DT',
        'Skewness', 'alpha_investing', 'SHAP',
        'ReliefF', 'mRMR', 'CT', 'LeadingEV', 'RFS',
        'SVM_Forward', 'CEI_GA', 'SVM_RBF',
        'DecisionTree_Forward', 'DecisionTree_Backward', 'SVM_Backward',
        'DLFS', 'GRAPH', 'CAE', 'GRACES', 'UFS',
    ],
    'Fast': [
        'ETree', 'AdaBoost', 'Univariate', 'low_variance', 'SVC', 'LS', 'MCFS', 'DT',
        'Skewness', 'alpha_investing', 'SHAP',
        'ReliefF', 'mRMR', 'CT', 'LeadingEV', 'RFS',
        'SVM_RBF', 'SVM_Forward', 'CEI_GA',
    ],
    'GPU': ['DLFS', 'CAE', 'GRACES', 'SVM_RBF', 'UFS'],
    'Slow': ['GRAPH', 'RFS', 'DecisionTree_Backward', 'SVM_Backward'],
}


def _get_scope_algorithms(scope):
    """Return ordered list of algorithm dicts for the given scope name.

    Builds on get_sorted_algorithms('All') to get the full function/hyper dicts,
    then reorders/filters to match the scope definition exactly.
    Raises ValueError for unknown scope names.
    """
    if scope not in _SCOPE_ORDERS:
        raise ValueError(
            f"Unknown peeling_algorithm_scope: {scope!r}. Must be one of {list(_SCOPE_ORDERS)}")
    all_alg_map = {a['name']: a for a in get_sorted_algorithms('All')}
    return [all_alg_map[n] for n in _SCOPE_ORDERS[scope] if n in all_alg_map]


# --------------------------------------------------
#  Eligibility helpers
# --------------------------------------------------

def _check_eligibility(rows, y, train_size):
    """Return (status: str, reason: str) based on dataset-scenario constraints."""
    N_train_expected = int(rows * train_size)
    N_test_expected  = rows - N_train_expected

    if N_train_expected < peeling_min_train_size:
        return ('fail_train_too_small',
                f'N_train={N_train_expected} < min={peeling_min_train_size}')
    if N_test_expected < peeling_min_test_size:
        return ('fail_test_too_small',
                f'N_test={N_test_expected} < min={peeling_min_test_size}')

    _, class_counts = np.unique(y, return_counts=True)
    min_cc = int(class_counts.min())
    if min_cc < 2:
        return ('fail_stratified_split_not_feasible',
                f'Smallest class has {min_cc} sample — need ≥2 for stratified split')
    if int(min_cc * train_size) < 1:
        return ('fail_stratified_split_not_feasible',
                f'Smallest class ({min_cc} samples) yields 0 train samples at train_size={train_size}')

    return ('eligible', 'all checks passed')


def _append_eligibility_registry(row_dict):
    """Append one eligibility row to the persistent registry parquet + xlsx."""
    os.makedirs(os.path.dirname(_ELIGIBILITY_REGISTRY_PATH), exist_ok=True)
    new_row = pd.DataFrame([row_dict])
    if os.path.exists(_ELIGIBILITY_REGISTRY_PATH):
        existing = pd.read_parquet(_ELIGIBILITY_REGISTRY_PATH)
        combined = pd.concat([existing, new_row], ignore_index=True)
    else:
        combined = new_row
    combined.to_parquet(_ELIGIBILITY_REGISTRY_PATH, index=False)
    combined.to_excel(_ELIGIBILITY_REGISTRY_XLSX, index=False)


def _append_run_registry(row_dict):
    """Append one run-status row to the persistent run registry parquet + xlsx.

    Each scenario produces two rows: one with run_status='started' (written before
    the algorithm loop) and one with run_status='completed' (written after).
    The latest row for a given scenario identity is the ground truth.
    """
    os.makedirs(os.path.dirname(_RUN_REGISTRY_PATH), exist_ok=True)
    new_row = pd.DataFrame([row_dict])
    if os.path.exists(_RUN_REGISTRY_PATH):
        existing = pd.read_parquet(_RUN_REGISTRY_PATH)
        combined = pd.concat([existing, new_row], ignore_index=True)
    else:
        combined = new_row
    combined.to_parquet(_RUN_REGISTRY_PATH, index=False)
    combined.to_excel(_RUN_REGISTRY_XLSX, index=False)


def _lookup_eligibility_registry(repo, data_name, train_size, algo_signature):
    """Return (found: bool, status: str | None) for this exact scenario identity.

    Scenario identity includes algorithm scope (via algo_signature) so that
    changing scope correctly invalidates a cached result.
    """
    if not os.path.exists(_ELIGIBILITY_REGISTRY_PATH):
        return False, None
    df = pd.read_parquet(_ELIGIBILITY_REGISTRY_PATH)
    # Guard: if the registry was written by an older pipeline version that lacked
    # 'algorithm_list_signature', treat every row as a cache miss so the pipeline
    # re-evaluates eligibility and overwrites the stale file with the new schema.
    if 'algorithm_list_signature' not in df.columns:
        return False, None
    mask = (
        (df['repository']               == repo) &
        (df['dataset']                  == data_name) &
        (df['train_size']               == float(train_size)) &
        (df['peeling_primary_metric']   == peeling_primary_metric) &
        (df['peeling_seed']             == int(seed)) &
        (df['peeling_min_train_size']   == int(peeling_min_train_size)) &
        (df['peeling_min_test_size']    == int(peeling_min_test_size)) &
        (df['algorithm_list_signature'] == algo_signature)
    )
    matches = df[mask]
    if len(matches) == 0:
        return False, None
    return True, str(matches.iloc[-1]['eligibility_status'])


def _lookup_run_registry(repo, data_name, train_size, algo_signature, expected_count):
    """Return (skip: bool, reason: str) from the run registry.

    skip=True only when a completed row exists with completed_algorithm_count == expected_count.
    """
    if not os.path.exists(_RUN_REGISTRY_PATH):
        return False, "not in registry"
    df = pd.read_parquet(_RUN_REGISTRY_PATH)
    mask = (
        (df['repository']               == repo) &
        (df['dataset']                  == data_name) &
        (df['train_size']               == float(train_size)) &
        (df['peeling_primary_metric']   == peeling_primary_metric) &
        (df['peeling_seed']             == int(seed)) &
        (df['peeling_min_train_size']   == int(peeling_min_train_size)) &
        (df['peeling_min_test_size']    == int(peeling_min_test_size)) &
        (df['algorithm_list_signature'] == algo_signature)
    )
    matches = df[mask]
    if len(matches) == 0:
        return False, "not in registry"
    latest = matches.iloc[-1]
    if latest['run_status'] == 'completed':
        completed_count = int(latest['completed_algorithm_count'])
        if completed_count == expected_count:
            return True, f"already fully completed ({completed_count}/{expected_count} algorithms)"
        else:
            return False, f"partial prior run ({completed_count}/{expected_count} algorithms), re-running"
    return False, "only 'started' row found (no completion record), re-running"


def _build_scenario_id(metric, train_size, scope, seed_val):
    """Return a stable, filesystem-safe scenario identifier string.

    Encodes the experimental conditions that define a scenario.
    LowT is intentionally excluded because it is data-dependent.
    Example: 'AUC_tr0.30_scopeFast_seed42'
    """
    return f"{metric}_tr{train_size:.2f}_scope{scope}_seed{seed_val}"


def _get_benchmark_top3_fs_candidates(data_name, primary_metric, max_candidates=3):
    """Return up to max_candidates benchmark FS rows for data_name, with distinct K values.

    Selection rule — greedy by benchmark score, enforcing distinct K:
      1. Take all eligible FS rows for this dataset.
      2. Sort by primary_metric score descending.
      3. Iterate in that order; select a row only if:
           - its K value is different from all already-selected candidates, AND
           - its feature-index set is not a duplicate of any already-selected candidate
             (compared by MD5 hash of the sorted index list).
      4. Stop when max_candidates are selected or rows are exhausted.

    Falls back gracefully if fewer than max_candidates distinct K values exist — returns
    however many valid distinct-K candidates are available (possibly 1 or 2, never errors).
    If no K column exists, all rows are treated as K=None (backward compat).

    Each candidate dict contains:
      'k'               – K value from benchmark row (int/float or None)
      'algo'            – Algorithm name
      'eval_model'      – Evaluation Model column value (if present)
      'indices'         – list of int feature indices
      'benchmark_score' – benchmark AUC/Accuracy score for this row
      'score_col'       – column name used ('Average AUC' or 'Average Accuracy')

    Returns [] if no FS rows exist or no valid candidates can be parsed.
    """
    import ast
    import hashlib

    fs_df = light_results[
        (light_results['Dataset'] == data_name) & (light_results['FS/HD'] == 'FS')
    ]
    if fs_df.empty:
        return []

    score_col = 'Average AUC' if primary_metric.upper() == 'AUC' else 'Average Accuracy'
    k_col     = 'K' if 'K' in fs_df.columns else None

    # Sort all rows by score descending; rows with missing score go last.
    sorted_df = fs_df.sort_values(score_col, ascending=False, na_position='last')

    candidates  = []
    seen_k      = set()
    seen_hashes = set()

    for _, row in sorted_df.iterrows():
        if len(candidates) >= max_candidates:
            break

        k_val = row[k_col] if k_col is not None else None

        # Enforce distinct K.
        if k_val in seen_k:
            continue

        score    = float(row[score_col]) if pd.notna(row[score_col]) else None
        algo     = str(row.get('Algorithm', 'unknown'))
        eval_mod = (str(row.get('Evaluation Model', 'unknown'))
                    if 'Evaluation Model' in row.index else 'unknown')
        raw_idx  = row.get('Best Indices (average-rank)', None)
        try:
            indices = [int(i) for i in ast.literal_eval(str(raw_idx))]
        except Exception:
            indices = None
        if not indices:
            continue

        # Deduplicate by index-set hash (guards against identical feature sets at different K).
        idx_hash = hashlib.md5(str(sorted(indices)).encode()).hexdigest()
        if idx_hash in seen_hashes:
            continue

        seen_k.add(k_val)
        seen_hashes.add(idx_hash)
        candidates.append({
            'k':               k_val,
            'algo':            algo,
            'eval_model':      eval_mod,
            'indices':         indices,
            'benchmark_score': score,
            'score_col':       score_col,
        })

    return candidates


def _append_article_summary(row_dict):
    """Append one row to the global hard-dataset article summary registry.

    Only called for accepted_hard_dataset scenarios.
    Columns defined here serve as the article-level evidence table.
    """
    os.makedirs(os.path.dirname(_ARTICLE_SUMMARY_PATH), exist_ok=True)
    new_row = pd.DataFrame([row_dict])
    if os.path.exists(_ARTICLE_SUMMARY_PATH):
        existing = pd.read_parquet(_ARTICLE_SUMMARY_PATH)
        combined = pd.concat([existing, new_row], ignore_index=True)
    else:
        combined = new_row
    combined.to_parquet(_ARTICLE_SUMMARY_PATH, index=False)
    combined.to_excel(_ARTICLE_SUMMARY_XLSX, index=False)



def _classify_hard_dataset(peeled_fs_score, feature_evidence_score):
    """Classify an accepted hard dataset as interesting or not-interesting.

    Rule: hard_interesting iff feature_evidence_score exceeds peeled_fs_score by > 0.10
    (i.e., the best available feature evidence recovers > 10 percentage points over
    the best FS score at D*).

    Scientific honesty note:
    At the current stage, feature_evidence_score is a PROXY (equal to peeled_fs_score
    since no independent GT evaluation has been run). This means gain == 0 always
    now, so all datasets will be hard_not_interesting until true GT evaluation
    (Hard_Dataset_Documentation pipeline) is implemented.

    This is the correct and honest behaviour — the control flow follows the
    target logic while clearly signalling that GT is not yet available.

    Returns:
        (hard_dataset_type: str, classification_reason: str)
    """
    if feature_evidence_score is None or peeled_fs_score is None:
        return (
            'hard_not_interesting',
            'feature evidence or peeled FS score unavailable — cannot assess recovery')
    gain = feature_evidence_score - peeled_fs_score
    if gain > 0.10:
        return (
            'hard_interesting',
            f'feature evidence gain={gain:.3f} > 0.10 threshold '
            f'(evidence={feature_evidence_score:.3f}, peeled_fs={peeled_fs_score:.3f})')
    return (
        'hard_not_interesting',
        f'feature evidence gain={gain:.3f} ≤ 0.10 threshold '
        f'(evidence={feature_evidence_score:.3f}, peeled_fs={peeled_fs_score:.3f}). '
        f'Proxy: evidence_score = peeled_fs_score — GT required for hard_interesting.')


# ==================================================
#  MAIN
# ==================================================

def Convert_Data_To_Hard(cli_train_sizes=None):
    """Peeling procedure – dataset‑first, algorithm‑second.

    cli_train_sizes – optional list[float] injected by the CLI entry point
                      (e.g. [0.6, 0.7, 0.8, 0.9]).  When provided it overrides
                      both peeling_train_size_list and peeling_split_mode.
                      When None the config-based split profile is used as before.
    """

    df_labels = get_dataset_labels(core_number)

    # --------------------------------------------------
    # 0a. Resolve train/test split.
    # --------------------------------------------------
    # Priority order:
    #   1. cli_train_sizes (--train-sizes flag) — direct override, bypasses all profile logic
    #   2. peeling_train_size_list in config (when not None) — config-level override
    #   3. peeling_split_mode profile (default, named/reproducible)
    #
    # Named modes (option 3):
    # "frozen_70_30"  → 70% train / 30% test  (frozen default, commit 052bf9e)
    # "article_30_70" → 30% train / 70% test  (article-aligned, paper Section 7)
    # Any other value raises immediately — no silent fallback.
    _SPLIT_PROFILES = {
        "frozen_70_30":   [0.70],
        "article_30_70":  [0.30],
    }
    if cli_train_sizes is not None:
        _effective_train_size_list = cli_train_sizes
        print(f"[Split] CLI override → train sizes: {_effective_train_size_list}")
    elif peeling_train_size_list is not None:
        _effective_train_size_list = peeling_train_size_list
        print(f"[Split] peeling_train_size_list (config) → train sizes: {_effective_train_size_list}")
    else:
        if peeling_split_mode not in _SPLIT_PROFILES:
            raise ValueError(
                f"Unknown peeling_split_mode='{peeling_split_mode}'. "
                f"Allowed values: {list(_SPLIT_PROFILES.keys())}. "
                f"Set this in src/configs/config.py."
            )
        _effective_train_size_list = _SPLIT_PROFILES[peeling_split_mode]
        print(f"[Split] peeling_split_mode='{peeling_split_mode}' → "
              f"effective train sizes: {_effective_train_size_list}")

    # --------------------------------------------------
    # 0b. Scenario loop  →  one run per train_size
    # --------------------------------------------------
    for train_size in _effective_train_size_list:
        # Compute algorithm scope once per scenario (not per dataset)
        _scope_algorithms = _get_scope_algorithms(peeling_algorithm_scope)
        _run_algorithms   = (_scope_algorithms[:MAX_ALGORITHMS]
                             if MAX_ALGORITHMS is not None else _scope_algorithms)
        _run_names        = [a['name'] for a in _run_algorithms]
        _algo_signature   = '|'.join(_run_names)
        _scenario_id      = _build_scenario_id(
            peeling_primary_metric, train_size, peeling_algorithm_scope, seed)

        print(f"\n{'='*50}")
        print(f"[Scenario] train_size={train_size}  seed={seed}  min_N_train={peeling_min_N_train}")
        print(f"[Scenario] scope={peeling_algorithm_scope} → {len(_run_algorithms)} algorithms: {_run_names}")
        print('='*50)

        # --------------------------------------------------
        # 1. Gather datasets (outer loop)
        # --------------------------------------------------
        for repo in get_unique_folder_names(data_path):
            repo_dir = os.path.join(data_path, repo)

            for mat_fp in glob.glob(os.path.join(repo_dir, "*.mat")):
                data_name = remove_mat_extension(os.path.relpath(mat_fp, repo_dir))
                if any(s in data_name for s in ("Peeling", "_Test")):
                    continue
                # PILOT RESTRICTION – remove these two lines to run all datasets
                if repo != 'scikit-feature' or data_name != 'SMK-CAN-187':
                    continue

                # -------- registry pre-checks (before any I/O) ---------------
                _found, _known_status = _lookup_eligibility_registry(
                    repo, data_name, train_size, _algo_signature)
                if _found and _known_status != 'eligible':
                    print(f"   [{data_name}] Eligibility SKIP – known ineligible: {_known_status}")
                    continue

                _run_skip, _run_skip_reason = _lookup_run_registry(
                    repo, data_name, train_size, _algo_signature, len(_run_algorithms))
                if _run_skip:
                    print(f"   [{data_name}] Run SKIP – {_run_skip_reason}")
                    continue
                if 'partial' in _run_skip_reason or 'started' in _run_skip_reason:
                    print(f"   [{data_name}] {_run_skip_reason}")
                # --------------------------------------------------------------

                print("\n=================================================")
                print(f"Dataset : {data_name}   (repo: {repo})")
                print("=================================================")

                # -------- load & preprocess ------------------------------------
                Mat          = scipy.io.loadmat(mat_fp)
                X_raw        = np.abs(Mat['X'])
                y_raw        = Mat['Y'][:, 0]
                if y_raw.min() != 0:
                    y_raw = y_raw - 1
                y            = y_raw.copy()

                rows, P      = X_raw.shape
                num_classes  = len(np.unique(y))

                # -------- eligibility check (before any heavy computation) -------
                _elig_status, _elig_reason = _check_eligibility(rows, y, train_size)
                _elig_row = {
                    'repository':               repo,
                    'dataset':                  data_name,
                    'N':                        int(rows),
                    'P':                        int(P),
                    'num_classes':              int(num_classes),
                    'train_size':               float(train_size),
                    'peeling_primary_metric':   peeling_primary_metric,
                    'peeling_seed':             int(seed),
                    'peeling_min_train_size':   int(peeling_min_train_size),
                    'peeling_min_test_size':    int(peeling_min_test_size),
                    'peeling_algorithm_scope':  peeling_algorithm_scope,
                    'algorithm_list_signature': _algo_signature,
                    'eligibility_status':       _elig_status,
                    'eligibility_reason':       _elig_reason,
                    'checked_at':               pd.Timestamp.now().isoformat(timespec='seconds'),
                }
                _append_eligibility_registry(_elig_row)
                if _elig_status != 'eligible':
                    print(f"   [Eligibility] SKIP – {_elig_status}: {_elig_reason}")
                    continue
                print(f"   [Eligibility] OK – proceeding to peeling")
                # ------------------------------------------------------------------

                # -------- thresholds (HighT ▸ fixed / LowT ▸ data‑dependent) ----
                auc_hd,  _, _, _, _, _ = get_max_metrics(light_results, data_name, 'HD')
                auc_fs,  _, _, _, _, _ = get_max_metrics(light_results, data_name, 'FS')
                HighT      = peeling_HighT
                LowT       = min(0.7, round(max(auc_hd, auc_fs)*0.9, 2))

                # -------- initial split ----------------------------------------
                # Split on raw (unscaled) X first so the scaler never sees test data.
                X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
                    X_raw, y, test_size=(1-train_size), stratify=y, random_state=seed)
                X_tr_raw, X_te_raw, y_tr, y_te = fill_missing_labels(
                    X_tr_raw, X_te_raw, y_tr, y_te)
                # Fit scaler on train only, then transform both splits.
                _scaler = MinMaxScaler((0, 1)).fit(X_tr_raw)
                X_tr    = _scaler.transform(X_tr_raw)
                X_te    = _scaler.transform(X_te_raw)

                # -------- per-scenario folder & metadata artifact ---------------
                import json
                from datetime import datetime as _dt
                _ds_folder = os.path.join(
                    convert_data_hard_path_Source, "per_dataset", data_name, _scenario_id)
                os.makedirs(_ds_folder, exist_ok=True)

                _meta = {
                    "dataset":                  data_name,
                    "repository":               repo,
                    "scenario_id":              _scenario_id,
                    "N":                        int(rows),
                    "P":                        int(P),
                    "num_classes":              int(num_classes),
                    "seed":                     int(seed),
                    "train_size":               float(train_size),
                    "LowT":                     float(LowT),
                    "HighT":                    float(HighT),
                    "auc_hd_baseline":          float(auc_hd) if not pd.isna(auc_hd) else None,
                    "auc_fs_baseline":          float(auc_fs) if not pd.isna(auc_fs) else None,
                    "peeling_algorithm_scope":  peeling_algorithm_scope,
                    "algorithm_list_signature": _algo_signature,
                    "timestamp":                _dt.now().isoformat(timespec="seconds"),
                }
                with open(os.path.join(_ds_folder, "scenario_metadata.json"), "w") as _f:
                    json.dump(_meta, _f, indent=2)
                pd.DataFrame([_meta]).to_excel(
                    os.path.join(_ds_folder, "scenario_metadata.xlsx"), index=False)
                # ---------------------------------------------------------------

                # -------- run registry: record start ----------------------------
                _started_at = pd.Timestamp.now().isoformat(timespec='seconds')
                _run_base = {
                    'repository':               repo,
                    'dataset':                  data_name,
                    'scenario_id':              _scenario_id,
                    'N':                        int(rows),
                    'P':                        int(P),
                    'num_classes':              int(num_classes),
                    'train_size':               float(train_size),
                    'peeling_primary_metric':   peeling_primary_metric,
                    'peeling_seed':             int(seed),
                    'peeling_min_train_size':   int(peeling_min_train_size),
                    'peeling_min_test_size':    int(peeling_min_test_size),
                    'peeling_algorithm_scope':  peeling_algorithm_scope,
                    'algorithm_list_signature': _algo_signature,
                    'LowT':                     float(LowT),
                    'HighT':                    float(HighT),
                    'expected_algorithm_count': len(_run_algorithms),
                    'started_at':               _started_at,
                }
                _append_run_registry({**_run_base,
                    'run_status':                'started',
                    'completed_algorithm_count': 0,
                    'completed_algorithm_names': '',
                    'finished_at':               None,
                    'run_reason':                '',
                    'final_status':              None,
                    'final_reason':              None,
                    'hard_dataset_type':         None,
                    'classification_reason':     None,
                    'baseline_no_fs_score':      None,
                    'baseline_fs_score':         None,
                    'final_no_fs_score':         None,
                    'final_fs_score':            None,
                })
                # ----------------------------------------------------------------

                # --------------------------------------------------
                # 2. Global peeling  →  HD drives, FS checked at hard zone
                # --------------------------------------------------
                _HD_NAMES       = {'ETree', 'AdaBoost'}
                _hd_algorithms  = [a for a in _run_algorithms if a['name'] in _HD_NAMES]

                # ---- Pre-peeling FS stage (independent scope / count) ----------
                # If pre_peeling_fs_count == 0: no local FS at D=0; benchmark auc_fs used instead.
                # If > 0: run the first N algorithms from pre_peeling_fs_scope.
                _pre_peel_scope_algos = _get_scope_algorithms(pre_peeling_fs_scope)
                _pre_peel_fs_algorithms = (
                    _pre_peel_scope_algos[:pre_peeling_fs_count]
                    if pre_peeling_fs_count > 0 else [])

                # ---- FS-during-peeling stage (independent scope / count) -------
                # Evaluated only after HD is broken (Phase 2 of the loop).
                _peel_fs_scope_algos = _get_scope_algorithms(peeling_fs_scope)
                _peel_fs_algorithms = (
                    _peel_fs_scope_algos[:peeling_fs_count]
                    if peeling_fs_count is not None else _peel_fs_scope_algos)

                # Benchmark-derived feature candidates (only used when pre_peeling_fs_count == 0).
                # Up to 3 candidates with distinct K values are selected from light_results.
                # Each candidate's indices are re-evaluated on the D* peeled state at the
                # feature-evidence step; the best score across all candidates is saved.
                if pre_peeling_fs_count == 0:
                    _bm_candidates = _get_benchmark_top3_fs_candidates(
                        data_name, peeling_primary_metric)
                else:
                    _bm_candidates = []

                print(f"\n[Global Peeling] scope={peeling_algorithm_scope} | "
                      f"HD drivers: {[a['name'] for a in _hd_algorithms]}")
                print(f"   pre-peeling FS ({pre_peeling_fs_scope}, count={pre_peeling_fs_count}): "
                      f"{[a['name'] for a in _pre_peel_fs_algorithms] or 'SKIPPED (benchmark-based)'}")
                print(f"   peeling FS    ({peeling_fs_scope}, count={peeling_fs_count}): "
                      f"{[a['name'] for a in _peel_fs_algorithms]}")
                if _bm_candidates:
                    _bm_col_w = 20
                    print(f"   [Benchmark GT Candidates] {len(_bm_candidates)} found")
                    print(f"   {'Rank':>4}  {'K':>4}  {'Algo':<{_bm_col_w}}  "
                          f"{'EvalModel':<10}  {'BenchAUC':>9}  {'nIdx':>5}")
                    print(f"   {'----':>4}  {'----':>4}  {'----':<{_bm_col_w}}  "
                          f"{'---------':<10}  {'--------':>9}  {'----':>5}")
                    for _bi, _c in enumerate(_bm_candidates, 1):
                        _bs = _c['benchmark_score']
                        print(f"   {_bi:>4}  {str(_c['k']):>4}  {_c['algo'][:_bm_col_w]:<{_bm_col_w}}  "
                              f"{_c['eval_model']:<10}  "
                              f"{(_bs if _bs is not None else float('nan')):>9.4f}  "
                              f"{len(_c['indices']):>5}")
                elif pre_peeling_fs_count == 0:
                    print(f"   [Benchmark GT Candidates] none found in light_results")

                _peel_result = _run_global_peeling(
                    _hd_algorithms, _pre_peel_fs_algorithms, _peel_fs_algorithms,
                    X_tr, X_te, y_tr, y_te,
                    repo, data_name,
                    LowT, HighT, auc_fs,
                    _bm_candidates,
                    rows, P,
                    train_size, peeling_algorithm_scope, _algo_signature)

                _traj_rows          = _peel_result['traj_rows']
                _completed_algos    = _peel_result['completed_algo_names']
                _final_status       = _peel_result['final_status']
                _final_reason       = _peel_result['final_reason']
                _final_no_fs        = _peel_result['peeled_no_fs_score']
                _final_fs           = _peel_result['peeled_fs_score']
                _feat_ev_score      = _peel_result['feature_evidence_score']
                _d_star             = _peel_result['d_star']
                _X_star             = _peel_result['X_star']
                _y_star             = _peel_result['y_star']
                _best_feat_idx      = _peel_result['best_feat_idx']
                _best_fs_algo       = _peel_result['best_fs_algo_name']
                _run_baseline_hd    = _peel_result.get('run_baseline_hd')
                _run_baseline_fs    = _peel_result.get('run_baseline_fs')
                _feat_ev_source     = _peel_result.get('feature_evidence_source', 'unknown')
                _pre_peel_count_r   = _peel_result.get('pre_peeling_fs_algo_count', 0)
                _peel_fs_count_r    = _peel_result.get('peeling_fs_algo_count', 0)
                _bm_evidence_algo_r    = _peel_result.get('benchmark_evidence_algo')
                _bm_score_col_r        = _peel_result.get('benchmark_score_col')
                _gt_candidates_r       = _peel_result.get('benchmark_gt_candidates', [])
                _gt_best_k_r           = _peel_result.get('groundtruth_best_k')
                _gt_n_candidates_r     = _peel_result.get('groundtruth_n_candidates', 0)
                _term_probe_ran        = _peel_result.get('terminal_gt_probe_ran', False)
                _term_probe_reason     = _peel_result.get('terminal_gt_probe_reason', 'not_attempted')
                _term_candidates       = _peel_result.get('terminal_gt_candidates', [])
                _term_best_score       = _peel_result.get('terminal_gt_best_score')
                _term_best_k           = _peel_result.get('terminal_gt_best_k')
                _term_n_candidates     = _peel_result.get('terminal_gt_n_candidates', 0)
                _term_last_hd          = _peel_result.get('terminal_gt_last_hd')
                _term_last_hd_drop     = _peel_result.get('terminal_gt_last_hd_drop')
                _term_last_D           = _peel_result.get('terminal_gt_last_D')
                _term_last_train_size  = _peel_result.get('terminal_gt_last_train_size')
                _term_peeled_fs_score  = _peel_result.get('terminal_peeled_fs_score')
                _term_peeled_fs_algo   = _peel_result.get('terminal_peeled_fs_algo')
                _term_peeled_fs_avail  = _peel_result.get('terminal_peeled_fs_available', False)

                # Write peeling trajectory artifact
                if _traj_rows:
                    _traj_df = pd.DataFrame(_traj_rows)
                    _traj_df.to_parquet(
                        os.path.join(_ds_folder, "peeling_trajectory.parquet"), index=False)
                    _traj_df.to_excel(
                        os.path.join(_ds_folder, "peeling_trajectory.xlsx"), index=False)

                print(f"   [Outcome] {_final_status}: {_final_reason}")

                # -------- terminal groundtruth probe artifact (non-accepted runs only) ---
                # Written to the per-dataset working folder whenever the probe ran.
                # final_status remains 'run_completed_no_hard_candidate' — this does NOT
                # indicate the dataset became a valid hard candidate.
                if _term_probe_ran:
                    _term_probe_doc = {
                        "dataset":              data_name,
                        "repository":           repo,
                        "scenario_id":          _scenario_id,
                        "final_status":         _final_status,
                        "final_reason":         _final_reason,
                        "terminal_gt_probe_ran":     True,
                        "terminal_gt_probe_reason":  _term_probe_reason,
                        "terminal_gt_last_D":        _term_last_D,
                        "terminal_gt_last_hd":       _term_last_hd,
                        "terminal_gt_last_hd_drop":  _term_last_hd_drop,
                        "terminal_peeled_fs_score":  _term_peeled_fs_score,
                        "terminal_peeled_fs_algo":   _term_peeled_fs_algo,
                        "terminal_peeled_fs_available": _term_peeled_fs_avail,
                        "terminal_gt_best_score":    _term_best_score,
                        "terminal_gt_best_k":        _term_best_k,
                        "terminal_gt_n_candidates":  _term_n_candidates,
                        "terminal_gt_candidates":    _term_candidates,
                        "honesty_note": (
                            "Terminal groundtruth probe ran on the last available peeled state "
                            f"(D={_term_last_D}) because the dataset did not reach a valid D* "
                            f"(final_status='{_final_status}'). "
                            "terminal_gt_best_score is NOT from an accepted hard dataset. "
                            "It is evidence-only: benchmark-derived indices re-evaluated on the "
                            "last available peeled train split using the same ExtraTreesClassifier "
                            "evidence path. This result must NOT be reported as a hard dataset outcome."
                        ),
                    }
                    _term_path = os.path.join(_ds_folder, 'terminal_groundtruth_probe.json')
                    with open(_term_path, 'w') as _f:
                        json.dump(_term_probe_doc, _f, indent=2)
                    print(f"   [Terminal GT Probe] Saved → {_term_path}")

                # Defaults: overwritten inside the accepted block if applicable
                _hard_dataset_type   = None
                _classification_reason = None
                _peeled_train_size   = None   # set inside accepted block; used in summary

                # -------- save accepted-only artifacts ----------------------------
                if _final_status == 'accepted_hard_dataset':
                    # D* is the single global peeled state — no per-algorithm paths
                    _best_snap_d    = _d_star
                    _best_algo_name = _best_fs_algo or 'HD_global'
                    _X_peel         = _X_star
                    _y_peel         = _y_star

                    # ---- classify as interesting or not-interesting ---------------
                    _hard_dataset_type, _classification_reason = _classify_hard_dataset(
                        peeled_fs_score=_final_fs,
                        feature_evidence_score=_feat_ev_score)
                    print(f"   [Type]    {_hard_dataset_type}: {_classification_reason}")

                    _hard_folder = os.path.join(
                        _FINAL_HARD_INTERESTING if _hard_dataset_type == 'hard_interesting'
                        else _FINAL_HARD_NOT_INTERESTING,
                        data_name, _scenario_id)
                    os.makedirs(_hard_folder, exist_ok=True)

                    # original_train.mat / original_test.mat  (MinMax-scaled, pre-peeling)
                    scipy.io.savemat(
                        os.path.join(_hard_folder, 'original_train.mat'),
                        {'X': X_tr, 'Y': y_tr.reshape(-1, 1)})
                    scipy.io.savemat(
                        os.path.join(_hard_folder, 'original_test.mat'),
                        {'X': X_te, 'Y': y_te.reshape(-1, 1)})

                    # peeled_train.mat — the single global D* train state
                    if _X_peel is not None:
                        scipy.io.savemat(
                            os.path.join(_hard_folder, 'peeled_train.mat'),
                            {'X': _X_peel, 'Y': _y_peel.reshape(-1, 1)})

                    # peeled_test.mat — test set is fixed (identical to original_test.mat)
                    scipy.io.savemat(
                        os.path.join(_hard_folder, 'peeled_test.mat'),
                        {'X': X_te, 'Y': y_te.reshape(-1, 1)})

                    # selected_features.json
                    _sel_feat_doc = {
                        "selected_feature_indices": _best_feat_idx,
                        "selected_feature_count":   (len(_best_feat_idx)
                                                     if _best_feat_idx is not None else None),
                        "source_algorithm":         _best_algo_name,
                        "source_k":                 None,  # not tracked in global peeling flow
                        "source_type":              "Best Indices (frequency) from run_train_test_split",
                        "selection_stage":          "peeling FS stage (Phase 2, after HD broken)",
                        "feature_evidence_source":         _feat_ev_source,
                        "benchmark_evidence_algo":         _bm_evidence_algo_r,
                        "benchmark_score_col":             _bm_score_col_r,
                        "groundtruth_best_k":              _gt_best_k_r,
                        "groundtruth_n_candidates":        _gt_n_candidates_r,
                        "benchmark_gt_candidates":         _gt_candidates_r,
                        "pre_peeling_fs_algo_count":       _pre_peel_count_r,
                        "peeling_fs_algo_count":           _peel_fs_count_r,
                        "note": ("These are the top-K feature indices selected by the algorithm with "
                                 "the best AUC after HD is broken (peeling FS stage). "
                                 "When feature_evidence_source='groundtruth_best_candidate', "
                                 "feature_evidence_score is the best score across up to 3 benchmark "
                                 "candidates (distinct K values), each re-evaluated on the D* peeled "
                                 "dataset using the same ExtraTreesClassifier evidence path (not GT). "
                                 "True GT requires the Hard_Dataset_Documentation pipeline (future work)."),
                    }
                    with open(os.path.join(_hard_folder, 'selected_features.json'), 'w') as _f:
                        json.dump(_sel_feat_doc, _f, indent=2)

                    _peeled_train_size = int(len(_y_peel)) if _y_peel is not None else None
                    _val_summary = {
                        "dataset":               data_name,
                        "repository":            repo,
                        "scenario_id":           _scenario_id,
                        "final_status":          _final_status,
                        "final_reason":          _final_reason,
                        "hard_dataset_type":     _hard_dataset_type,
                        "classification_reason": _classification_reason,
                        "best_hard_zone_algo":   _best_algo_name,
                        "best_hard_zone_d":      _best_snap_d,
                        "original_train_size":   int(len(y_tr)),
                        "peeled_train_size":     _peeled_train_size,
                        "baseline_no_fs_score":  None if pd.isna(auc_hd) else float(auc_hd),
                        "baseline_fs_score":     None if pd.isna(auc_fs) else float(auc_fs),
                        "run_baseline_hd_score":     _run_baseline_hd,
                        "run_baseline_fs_score":     _run_baseline_fs,
                        "feature_evidence_source":         _feat_ev_source,
                        "benchmark_evidence_algo":         _bm_evidence_algo_r,
                        "benchmark_score_col":             _bm_score_col_r,
                        "groundtruth_best_k":              _gt_best_k_r,
                        "groundtruth_n_candidates":        _gt_n_candidates_r,
                        "pre_peeling_fs_algo_count":       _pre_peel_count_r,
                        "peeling_fs_algo_count":           _peel_fs_count_r,
                        "final_no_fs_score":         _final_no_fs,
                        "final_fs_score":        _final_fs,
                        "LowT":                  float(LowT),
                        "HighT":                 float(HighT),
                        "train_size":            float(train_size),
                        "accepted_at":           pd.Timestamp.now().isoformat(timespec='seconds'),
                        "_future_work": [
                            "selected_features.json/note — GT feature set requires Hard_Dataset_Documentation pipeline",
                            "_classify_hard_dataset — multi-seed reproducibility + GT validation not yet implemented",
                        ],
                    }
                    with open(os.path.join(_hard_folder, 'validation_summary.json'), 'w') as _f:
                        json.dump(_val_summary, _f, indent=2)

                    # Global article-summary registry (append-only, paper-facing fields)
                    # Column mapping to paper table:
                    #   AUC              → baseline_no_fs_score
                    #   +FS              → baseline_fs_score
                    #   +Peeled          → peeled_no_fs_score
                    #   +Peeled FS       → peeled_fs_score
                    #   +Peeled GT-like  → peeled_feature_evidence_score  (proxy, NOT true GT)
                    #   Size             → original_total_size
                    # _feat_ev_score already set from _peel_result['feature_evidence_score']
                    _feat_ev_gain  = (
                        round(_feat_ev_score - _final_fs, 6)
                        if (_feat_ev_score is not None and _final_fs is not None)
                        else None
                    )  # non-zero when benchmark indices re-evaluated at D* outperform peeling FS
                    _append_article_summary({
                        # --- identity ---
                        'dataset':                          data_name,
                        'repository':                       repo,
                        'scenario_id':                      _scenario_id,
                        # --- outcome ---
                        'final_status':                     _final_status,
                        'final_reason':                     _final_reason,
                        'hard_dataset_type':                _hard_dataset_type,
                        'classification_reason':            _classification_reason,
                        # --- paper table scores ---
                        'baseline_no_fs_score':             None if pd.isna(auc_hd) else float(auc_hd),
                        'baseline_fs_score':                None if pd.isna(auc_fs) else float(auc_fs),
                        'run_baseline_hd_score':            _run_baseline_hd,
                        'run_baseline_fs_score':            _run_baseline_fs,
                        'feature_evidence_source':          _feat_ev_source,
                        'benchmark_evidence_algo':          _bm_evidence_algo_r,
                        'benchmark_score_col':              _bm_score_col_r,
                        'groundtruth_best_k':               _gt_best_k_r,
                        'groundtruth_n_candidates':         _gt_n_candidates_r,
                        'pre_peeling_fs_algo_count':        _pre_peel_count_r,
                        'peeling_fs_algo_count':            _peel_fs_count_r,
                        'peeled_no_fs_score':               _final_no_fs,
                        'peeled_fs_score':                  _final_fs,
                        'peeled_feature_evidence_score':    _feat_ev_score,
                        'feature_evidence_gain_over_peeled_fs': _feat_ev_gain,
                        'gt_status_note':                   (
                            f"feature_evidence_source={_feat_ev_source}. "
                            "When source='groundtruth_best_candidate': "
                            "peeled_feature_evidence_score is the best score across up to 3 benchmark "
                            "candidates (distinct K values), each recomputed by training on "
                            "D* peeled_train[:, candidate_indices] and evaluating on the fixed test set. "
                            "This is NOT ground-truth — benchmark indices may not generalise to the "
                            "peeled distribution. True GT requires the Hard_Dataset_Documentation "
                            "pipeline (future work)."
                        ),
                        # --- best algorithm evidence ---
                        'best_hard_zone_algo':              _best_algo_name,
                        'best_hard_zone_d':                 _best_snap_d,
                        # --- size info ---
                        'original_total_size':              int(rows),
                        'original_train_size':              int(len(y_tr)),
                        'original_test_size':               int(len(y_te)),
                        'peeled_train_size':                _peeled_train_size,
                        # --- run config ---
                        'LowT':                             float(LowT),
                        'HighT':                            float(HighT),
                        'train_size':                       float(train_size),
                        'peeling_algorithm_scope':          peeling_algorithm_scope,
                        'completed_algorithm_count':        len(_completed_algos),
                        'accepted_at':                      pd.Timestamp.now().isoformat(timespec='seconds'),
                    })
                    _saved = ['original_train.mat', 'original_test.mat', 'peeled_test.mat',
                              'selected_features.json', 'validation_summary.json']
                    if _X_peel is not None:
                        _saved.insert(2, 'peeled_train.mat')
                    print(f"   [Artifacts] Saved {', '.join(_saved)} → {_hard_folder}")
                    print(f"   [Registry]  Article summary updated")
                # ------------------------------------------------------------------

                # -------- article-style terminal summary --------------------------
                # Printed for accepted_hard_dataset or run_completed with terminal probe.
                _show_summary = (_final_status == 'accepted_hard_dataset' or _term_probe_ran)
                if _show_summary:
                    _sep70 = '   ' + '─' * 70
                    # Resolve values for each column
                    def _fv(v): return f'{v:.4f}' if v is not None else '  n/a'
                    _s_auc = _fv(_run_baseline_hd)
                    _s_fs  = _fv(_run_baseline_fs)
                    if _final_status == 'accepted_hard_dataset':
                        _s_peeled    = _fv(_final_no_fs)
                        _s_peeled_fs = _fv(_final_fs)
                        _gt_val      = _feat_ev_score
                        _ref_gain    = _final_fs if _final_fs is not None else _final_no_fs
                        _sz_peeled   = _peeled_train_size
                        _d_shown     = _d_star
                        _tag         = '[ACCEPTED]'
                    else:
                        _s_peeled    = _fv(_term_last_hd)
                        _s_peeled_fs = _fv(_term_peeled_fs_score)   # n/a if peel_fs_algorithms empty
                        _gt_val      = _term_best_score
                        # Gain vs +Peeled FS if available; fallback to +Peeled (HD)
                        _ref_gain    = (_term_peeled_fs_score
                                        if _term_peeled_fs_score is not None else _term_last_hd)
                        _sz_peeled   = _term_last_train_size
                        _d_shown     = _term_last_D
                        _tag         = '[terminal-probe / no D*]'
                    if _gt_val is not None and _ref_gain is not None:
                        _gain_pct  = _gt_val - _ref_gain
                        _s_gt = f'{_gt_val:.4f} ({_gain_pct:+.0%})'
                    elif _gt_val is not None:
                        _s_gt = f'{_gt_val:.4f}'
                    else:
                        _s_gt = '  n/a'
                    _orig_tr = int(len(y_tr))
                    _sz_str  = (f'{_sz_peeled} ({_orig_tr})'
                                if _sz_peeled is not None else f'n/a ({_orig_tr})')
                    print(f'\n{_sep70}')
                    print(f'   Dataset Summary: {data_name}   {_tag}')
                    print(_sep70)
                    print(f'   {"AUC":<8}  {"+ FS":<8}  {"+ Peeled":<10}  '
                          f'{"+ Peeled FS":<12}  {"+ Peeled GT":<20}  Size (orig)')
                    print(f'   {_s_auc:<8}  {_s_fs:<8}  {_s_peeled:<10}  '
                          f'{_s_peeled_fs:<12}  {_s_gt:<20}  {_sz_str}')
                    print(_sep70)
                    print(f'   orig_train={_orig_tr}   '
                          f'peeled_train={_sz_peeled if _sz_peeled is not None else "n/a"}   '
                          f'test={int(len(y_te))}   D={_d_shown}')
                    print(_sep70)

                # -------- run registry: record completion -------------------------
                _baseline_no_fs = None if pd.isna(auc_hd) else float(auc_hd)
                _baseline_fs    = None if pd.isna(auc_fs) else float(auc_fs)
                _append_run_registry({**_run_base,
                    'run_status':                'completed',
                    'completed_algorithm_count': len(_completed_algos),
                    'completed_algorithm_names': '|'.join(_completed_algos),
                    'finished_at':               pd.Timestamp.now().isoformat(timespec='seconds'),
                    'run_reason':                f"{len(_completed_algos)}/{len(_run_algorithms)} algorithms succeeded",
                    'final_status':              _final_status,
                    'final_reason':              _final_reason,
                    'hard_dataset_type':         _hard_dataset_type,
                    'classification_reason':     _classification_reason,
                    'baseline_no_fs_score':      _baseline_no_fs,
                    'baseline_fs_score':         _baseline_fs,
                    'final_no_fs_score':         _final_no_fs,
                    'final_fs_score':            _final_fs,
                })
                # ------------------------------------------------------------------


# -----------------------------------------------------------------------------
#  Global peeling routine  –  single shared train state, HD-driven
# -----------------------------------------------------------------------------

def _run_global_peeling(hd_algorithms, pre_peel_fs_algorithms, peel_fs_algorithms,
                        X_tr, X_te, y_tr, y_te,
                        repository, data_name,
                        LowT, HighT, benchmark_auc_fs,
                        benchmark_candidates,
                        rows, P,
                        train_size, algo_scope, algo_signature):
    """Global peeling loop: HD-broken gate → FS-broken stopping.

    Two independent FS stages:
      pre_peel_fs_algorithms  – optional; evaluated at D=0 to establish run-based baseline_fs.
                                If empty, benchmark_auc_fs is used as baseline_fs instead.
      peel_fs_algorithms      – evaluated only after HD is broken (Phase 2).

    Feature evidence computation at D*:
      If benchmark_candidates is non-empty (pre_peeling_fs_count == 0 path):
          Up to 3 candidates with distinct K values are evaluated using the same
          ExtraTreesClassifier evidence path. The best score across all candidates
          is saved as feature_evidence_score (labeled 'groundtruth_best_candidate').
          Per-candidate results are returned in 'benchmark_gt_candidates'.
      Otherwise:
          feature_evidence_score = peeled_fs_score (proxy; same value).
          feature_evidence_source = 'proxy_peeled_fs_at_D_star'

    Phase 1 – At every peel step, evaluate only HD algorithms.
               "HD is broken" when:
                   peeled_hd < LowT  OR  (baseline_hd - peeled_hd) > 0.10
               Until HD is broken, continue peeling without touching FS.

    Phase 2 – Once HD is broken, evaluate peel_fs_algorithms on the SAME peeled state.
               "FS is broken" when:
                   best_peeled_fs < LowT  OR  (baseline_fs - best_peeled_fs) > 0.10
               D* is accepted only when BOTH HD and FS are broken in the same step.

    Returns a dict with keys:
        d_star, X_star, y_star           – accepted D* state (or None if not found)
        peeled_no_fs_score               – HD AUC at D*
        peeled_fs_score                  – best peel_fs AUC at D*
        feature_evidence_score           – re-evaluated benchmark indices AUC at D*, or proxy
        best_feat_idx                    – feature indices from best peel_fs algo at D*
        best_fs_algo_name                – name of the peel_fs algo that gave best AUC at D*
        run_baseline_hd                  – HD AUC at D=0 (current-run baseline)
        run_baseline_fs                  – FS AUC baseline (local D=0 or benchmark scalar)
        feature_evidence_source          – how feature_evidence_score was computed
        benchmark_evidence_algo          – winning benchmark candidate algo name (or None)
        benchmark_score_col              – benchmark column used to select the winning row (or None)
        benchmark_gt_candidates          – list of per-candidate eval dicts (k, algo, score, is_winner, …)
        groundtruth_best_k               – K value of the winning benchmark candidate (or None)
        groundtruth_n_candidates         – number of candidates actually evaluated at D*
        pre_peeling_fs_algo_count        – number of pre-peeling FS algorithms run
        peeling_fs_algo_count            – number of peeling FS algorithms configured
        traj_rows                        – full trajectory (all evaluated steps)
        completed_algo_names             – names of all algorithms that ran without error
        final_status, final_reason       – outcome string pair
    """
    from datetime import datetime as _dt

    traj_rows    = []
    done_names   = []   # algorithms that ran without exception

    # ------------------------------------------------------------------
    def _make_snap(top_row, algo_name, fs_hd, D, N_train):
        best_feat_idx = None
        if 'Best Indices (frequency)' in top_row.columns:
            try:
                best_feat_idx = [int(i) for i in top_row['Best Indices (frequency)'].iloc[0]]
            except (TypeError, ValueError):
                pass
        return {
            'dataset':                  data_name,
            'repository':               repository,
            'algo_name':                algo_name,
            'FS_HD':                    fs_hd,
            'train_size':               train_size,
            'HighT':                    HighT,
            'peeling_seed':             seed,
            'peeling_algorithm_scope':  algo_scope,
            'algorithm_list_signature': algo_signature,
            'D_Counter':                D,
            'peel_pct':                 round(D * 10, 1) if D > 0 else 0.0,
            'N_train':                  N_train,
            'K':                        int(top_row['K'].iloc[0]) if 'K' in top_row.columns else None,
            'Average_AUC':              float(top_row['Average AUC'].iloc[0]),
            'Average_Accuracy':         float(top_row['Average Accuracy'].iloc[0]),
            'LowT':                     LowT,
            'above_threshold':          float(top_row['Average AUC'].iloc[0]) > LowT,
            'Classifier_Model':         top_row['Classifier Model'].iloc[0] if 'Classifier Model' in top_row.columns else None,
            'Hyperparamter':            top_row['Hyperparamter'].iloc[0] if 'Hyperparamter' in top_row.columns else None,
            'selected_feature_indices': best_feat_idx,
            'timestamp':                _dt.now().isoformat(timespec='seconds'),
        }

    def _eval_hd(X_cur, y_cur, D):
        """Evaluate all HD algorithms; return best AUC (or None if all failed)."""
        import time as _time
        best_auc = None
        for alg in hd_algorithms:
            print(f"      [HD] {alg['name']} D={D} N={len(y_cur)} ...", end=' ', flush=True)
            _t0 = _time.monotonic()
            try:
                df_ev = evaluate_algorithm(
                    alg['name'], alg['function'], alg['hyper'],
                    X_cur, y_cur, X_te, y_te,
                    [P], 'HD', repository, data_name, train_size)
                top = df_ev.loc[df_ev['Average AUC'].idxmax()].to_frame().T
                auc = float(top['Average AUC'].iloc[0])
                _elapsed = _time.monotonic() - _t0
                print(f"AUC={auc:.4f}  ({_elapsed:.1f}s)")
                traj_rows.append(_make_snap(top, alg['name'], 'HD', D, len(y_cur)))
                if alg['name'] not in done_names:
                    done_names.append(alg['name'])
                if best_auc is None or auc > best_auc:
                    best_auc = auc
            except Exception as e:
                _elapsed = _time.monotonic() - _t0
                print(f"FAILED ({_elapsed:.1f}s): {e}")
        return best_auc

    def _eval_fs(alg_list, X_cur, y_cur, D, stage_label='peel-FS'):
        """Evaluate given FS algorithm list; return (best_auc, best_feat_idx, best_algo_name)."""
        import time as _time
        best_auc      = None
        best_feat_idx = None
        best_algo     = None
        for alg in alg_list:
            print(f"      [{stage_label}] {alg['name']} D={D} N={len(y_cur)} ...", end=' ', flush=True)
            _t0 = _time.monotonic()
            try:
                df_ev = evaluate_algorithm(
                    alg['name'], alg['function'], alg['hyper'],
                    X_cur, y_cur, X_te, y_te,
                    K_List, 'FS', repository, data_name, train_size)
                top = df_ev.loc[df_ev['Average AUC'].idxmax()].to_frame().T
                auc  = float(top['Average AUC'].iloc[0])
                _elapsed = _time.monotonic() - _t0
                print(f"AUC={auc:.4f}  ({_elapsed:.1f}s)")
                snap = _make_snap(top, alg['name'], 'FS', D, len(y_cur))
                traj_rows.append(snap)
                if alg['name'] not in done_names:
                    done_names.append(alg['name'])
                if best_auc is None or auc > best_auc:
                    best_auc      = auc
                    best_feat_idx = snap.get('selected_feature_indices')
                    best_algo     = alg['name']
            except Exception as e:
                _elapsed = _time.monotonic() - _t0
                print(f"FAILED ({_elapsed:.1f}s): {e}")
        return best_auc, best_feat_idx, best_algo

    def _eval_with_indices(indices, X_train, y_train, X_test, y_test):
        """Evaluate a pre-selected feature subset on the given split.

        Trains an ExtraTreesClassifier on X_train[:, valid_indices] and evaluates
        on X_test[:, valid_indices].  Returns AUC (float) or None on failure.
        This is NOT cross-validated — it is a single train/test evaluation.
        """
        from sklearn.ensemble import ExtraTreesClassifier
        if not indices:
            return None
        try:
            valid_idx = [i for i in indices if i < X_train.shape[1]]
            if not valid_idx:
                return None
            Xtr_sub = X_train[:, valid_idx]
            Xte_sub = X_test[:, valid_idx]
            model   = ExtraTreesClassifier(random_state=seed)
            result  = evaluate_once(model, Xtr_sub, Xte_sub, y_train, y_test,
                                    fixed_threshold)
            return float(result['auc'])
        except Exception as e:
            print(f"   ! _eval_with_indices error: {e}")
            return None

    # ------------------------------------------------------------------
    # Initialise baselines to None so _fail() can safely include them even
    # before the D=0 evaluation runs (e.g., early exit for no HD algorithms).
    baseline_hd           = None
    baseline_fs           = None
    _baseline_fs_source   = 'unknown'
    _feat_ev_source_final = 'unknown'

    # Track the last successfully evaluated peeled state for the terminal probe.
    # Updated after every successful HD evaluation step.
    _last_valid_X_cur = None
    _last_valid_y_cur = None
    _last_hd_val      = None   # peeled_hd at the last successful HD step
    _last_D_val       = None

    def _fail(status, reason):
        return dict(d_star=None, X_star=None, y_star=None,
                    peeled_no_fs_score=None, peeled_fs_score=None,
                    feature_evidence_score=None, best_feat_idx=None,
                    best_fs_algo_name=None,
                    run_baseline_hd=baseline_hd,
                    run_baseline_fs=baseline_fs,
                    feature_evidence_source=_feat_ev_source_final,
                    benchmark_evidence_algo=None,
                    benchmark_score_col=None,
                    benchmark_gt_candidates=[],
                    groundtruth_best_k=None,
                    groundtruth_n_candidates=0,
                    terminal_gt_probe_ran=False,
                    terminal_gt_probe_reason='not_attempted',
                    terminal_gt_candidates=[],
                    terminal_gt_best_score=None,
                    terminal_gt_best_k=None,
                    terminal_gt_n_candidates=0,
                    terminal_gt_last_hd=_last_hd_val,
                    terminal_gt_last_hd_drop=None,
                    terminal_gt_last_D=_last_D_val,
                    terminal_gt_last_train_size=None,
                    terminal_peeled_fs_score=None,
                    terminal_peeled_fs_algo=None,
                    terminal_peeled_fs_available=False,
                    pre_peeling_fs_algo_count=len(pre_peel_fs_algorithms),
                    peeling_fs_algo_count=len(peel_fs_algorithms),
                    traj_rows=traj_rows, completed_algo_names=done_names,
                    final_status=status, final_reason=reason)

    def _maybe_terminal_probe(fail_status, fail_reason):
        """Return _fail() dict, augmented with terminal groundtruth probe results if eligible.

        Terminal probe eligibility:
          - peeling_run_terminal_groundtruth_probe == True (config)
          - fail_status == 'run_completed_no_hard_candidate' (not a runtime error)
          - benchmark_candidates is non-empty
          - _last_hd_val is not None (at least one HD step completed)
          - (baseline_hd - _last_hd_val) >= peeling_terminal_groundtruth_min_hd_drop

        Uses the last valid peeled state (_last_valid_X_cur / _last_valid_y_cur) and the
        fixed test set (X_te, y_te). Same ExtraTreesClassifier evidence path as D* probe.
        Does NOT change final_status — result remains 'run_completed_no_hard_candidate'.
        """
        base = _fail(fail_status, fail_reason)

        # Only applicable to no-hard-candidate exits (not runtime failures or user aborts).
        if fail_status != 'run_completed_no_hard_candidate':
            base['terminal_gt_probe_reason'] = 'skipped_not_applicable_to_this_exit_type'
            return base

        if not peeling_run_terminal_groundtruth_probe:
            base['terminal_gt_probe_reason'] = 'disabled_in_config'
            return base

        if not benchmark_candidates:
            base['terminal_gt_probe_reason'] = 'no_benchmark_candidates_available'
            return base

        if _last_hd_val is None or _last_valid_X_cur is None:
            base['terminal_gt_probe_reason'] = 'no_valid_hd_state_reached'
            return base

        _hd_drop = (baseline_hd - _last_hd_val) if baseline_hd is not None else None
        base['terminal_gt_last_hd']      = _last_hd_val
        base['terminal_gt_last_hd_drop'] = _hd_drop
        base['terminal_gt_last_D']       = _last_D_val

        if _hd_drop is None or _hd_drop < peeling_terminal_groundtruth_min_hd_drop:
            base['terminal_gt_probe_reason'] = (
                f'hd_drop_below_threshold'
                f'(drop={_hd_drop:.4f} < min={peeling_terminal_groundtruth_min_hd_drop})')
            return base

        # Eligible — run the terminal peeled-FS probe first, then the GT probe.
        _N_last = len(_last_valid_y_cur)
        _col_w  = 20  # algo column width

        # Terminal peeled-FS probe: evaluate peel_fs_algorithms on the last valid state.
        # This gives a local FS AUC at the terminal peeled depth (analogous to Phase 2 FS eval
        # at D*, but here we never reached D*). Used for +Peeled FS in the summary and as the
        # GainVsFS reference in the GT probe table.
        if peel_fs_algorithms:
            print(f"\n   [Terminal Peeled-FS Probe @ D={_last_D_val}]  N_train={_N_last}")
            _term_peel_fs_score, _, _term_peel_fs_algo = _eval_fs(
                peel_fs_algorithms, _last_valid_X_cur, _last_valid_y_cur,
                _last_D_val, stage_label='terminal-peel-FS')
        else:
            _term_peel_fs_score = None
            _term_peel_fs_algo  = None
        _term_peel_fs_avail = _term_peel_fs_score is not None

        print(f"\n   [Terminal GT Probe @ D={_last_D_val}]  "
              f"N_train={_N_last}  hd_drop={_hd_drop:.4f}")
        print(f"   {'Rank':>4}  {'K':>4}  {'Algo':<{_col_w}}  {'EvalModel':<10}"
              f"  {'BenchAUC':>9}  {'ProbeAUC':>9}  {'GainVsHD':>9}  {'GainVsFS':>9}  {'Win'}")
        print(f"   {'----':>4}  {'----':>4}  {'----':<{_col_w}}  {'---------':<10}"
              f"  {'--------':>9}  {'--------':>9}  {'--------':>9}  {'--------':>9}  {'---'}")

        _tgt_candidates_eval = []
        for _cand in benchmark_candidates:
            _cand_ev = _eval_with_indices(
                _cand['indices'], _last_valid_X_cur, _last_valid_y_cur, X_te, y_te)
            _tgt_candidates_eval.append({
                'k':               _cand['k'],
                'algo':            _cand['algo'],
                'eval_model':      _cand['eval_model'],
                'benchmark_score': _cand['benchmark_score'],
                'score_col':       _cand['score_col'],
                'n_indices':       len(_cand['indices']),
                'terminal_gt_score': _cand_ev,
                'is_winner':       False,
            })

        _valid_evals = [c for c in _tgt_candidates_eval if c['terminal_gt_score'] is not None]
        if _valid_evals:
            _winner = max(_valid_evals, key=lambda c: c['terminal_gt_score'])
            _winner['is_winner'] = True
            _best_score = _winner['terminal_gt_score']
            _best_k     = _winner['k']
        else:
            _best_score = None
            _best_k     = None

        for _ri, _c in enumerate(_tgt_candidates_eval, 1):
            _ps  = _c['terminal_gt_score']
            _bs  = _c['benchmark_score']
            _ps_s  = f'{_ps:.4f}' if _ps is not None else '   n/a'
            _bs_s  = f'{_bs:.4f}' if _bs is not None else '   n/a'
            _gvhd  = (f'{(_ps - _last_hd_val):+.4f}'
                      if (_ps is not None and _last_hd_val is not None) else '   n/a')
            _gvfs  = (f'{(_ps - _term_peel_fs_score):+.4f}'
                      if (_ps is not None and _term_peel_fs_score is not None) else '   n/a')
            _algo_s = _c['algo'][:_col_w]
            _win_s  = '✓' if _c['is_winner'] else ''
            print(f"   {_ri:>4}  {str(_c['k']):>4}  {_algo_s:<{_col_w}}  {_c['eval_model']:<10}"
                  f"  {_bs_s:>9}  {_ps_s:>9}  {_gvhd:>9}  {_gvfs:>9}  {_win_s}")
        print(f"   → NOT a hard dataset result")

        base.update({
            'terminal_gt_probe_ran':         True,
            'terminal_gt_probe_reason':       (
                f'hd_drop={_hd_drop:.4f} >= threshold={peeling_terminal_groundtruth_min_hd_drop}'),
            'terminal_gt_candidates':         _tgt_candidates_eval,
            'terminal_gt_best_score':         _best_score,
            'terminal_gt_best_k':             _best_k,
            'terminal_gt_n_candidates':       len(_tgt_candidates_eval),
            'terminal_gt_last_train_size':    _N_last,
            'terminal_peeled_fs_score':       _term_peel_fs_score,
            'terminal_peeled_fs_algo':        _term_peel_fs_algo,
            'terminal_peeled_fs_available':   _term_peel_fs_avail,
        })
        return base

    # ------------------------------------------------------------------
    if not hd_algorithms:
        return _fail('failed_runtime',
                     'no HD algorithms in scope — cannot drive global peeling')

    # ---- single global train state; test set is fixed throughout ----
    X_cur, y_cur = X_tr.copy(), y_tr.copy()
    D = 0.0

    # ---- Baseline evaluation (D=0, original split) ----
    # HD baseline is always computed locally (needed for Δhd stopping condition).
    # FS baseline: if pre_peel_fs_algorithms is non-empty, compute locally;
    #              otherwise use benchmark_auc_fs (labeled 'benchmark_based').
    baseline_hd = _eval_hd(X_cur, y_cur, D)
    if baseline_hd is None:
        return _fail('failed_runtime', 'all HD algorithms failed at D=0 (baseline)')
    if pre_peel_fs_algorithms:
        baseline_fs, _, _ = _eval_fs(pre_peel_fs_algorithms, X_cur, y_cur, D, stage_label='pre-peel-FS')
        _baseline_fs_source   = 'local_pre_peeling_fs'
        _feat_ev_source_final = 'proxy_peeled_fs_at_D_star'
    else:
        _bm = benchmark_auc_fs
        baseline_fs = float(_bm) if (_bm is not None and not pd.isna(_bm)) else None
        _baseline_fs_source   = 'benchmark_based' if baseline_fs is not None else 'benchmark_based_unavailable'
        # Feature evidence source will be set precisely at D* (benchmark indices re-eval or proxy).
        _feat_ev_source_final = 'pending_D_star'
    print(f"   [D=0 baseline] HD={baseline_hd:.4f}  best_FS={baseline_fs}"
          f"  fs_source={_baseline_fs_source}  (LowT={LowT}, HighT={HighT})")

    # ---- Peeling loop ----
    # Phase 1: HD evaluated every step; FS evaluated only once HD is broken.
    # Phase 2: D* accepted when BOTH HD and FS are broken in the same step.
    while True:
        # Size guard before advancing
        if len(y_cur) < peeling_min_N_train:
            return _maybe_terminal_probe(
                'run_completed_no_hard_candidate',
                f'train set too small ({len(y_cur)} < min {peeling_min_N_train})')
        D_next = D + 1 if D < 9 else D + 0.5
        if D_next > 9.5:
            return _maybe_terminal_probe(
                'run_completed_no_hard_candidate',
                f'reached max peeling depth (D={D}) without finding D*')
        D = D_next
        X_cur, y_cur, _ = remove_phase_percent(X_cur, y_cur, D, removal_mode=peeling_removal_mode)

        # Always evaluate HD; test set (X_te, y_te) is fixed throughout.
        peeled_hd = _eval_hd(X_cur, y_cur, D)
        if peeled_hd is None:
            return _fail('failed_runtime', f'all HD algorithms failed at D={D}')

        # Save last valid state for the terminal groundtruth probe (used if no D* is found).
        # Saved after every successful HD eval; X_cur/y_cur are new arrays from remove_phase_percent,
        # so saving the reference is safe — they will not be modified in-place.
        _last_valid_X_cur = X_cur
        _last_valid_y_cur = y_cur
        _last_hd_val      = peeled_hd
        _last_D_val       = D

        # Check whether HD is broken (Phase 1 gate).
        # Δhd_from_D0 = baseline_hd (D=0) minus current peeled_hd.
        delta_hd = baseline_hd - peeled_hd
        hd_broken = (peeled_hd < LowT) or (delta_hd > 0.10)
        print(f"   [D={D}] HD={peeled_hd:.4f}  Δhd_from_D0={delta_hd:.3f}  hd_broken={hd_broken}")

        if not hd_broken:
            # Phase 1: HD not yet degraded enough — continue peeling, skip FS.
            continue

        # Phase 2: HD is broken — evaluate peel_fs_algorithms to check if FS is also broken.
        # Optional confirmation gate: prompt before heavy FS evaluation.
        if peeling_confirm_before_heavy_fs and len(peel_fs_algorithms) > peeling_heavy_fs_threshold:
            _ans = input(
                f"\n   [Confirm] About to run {len(peel_fs_algorithms)} peel-FS algorithms at D={D} "
                f"(threshold={peeling_heavy_fs_threshold}). Continue? [y/N] "
            ).strip().lower()
            if _ans != 'y':
                return _fail('run_completed_no_hard_candidate',
                             f'user aborted peel-FS evaluation at D={D}')

        peeled_fs, fs_feat_idx, fs_algo = _eval_fs(peel_fs_algorithms, X_cur, y_cur, D)
        # Δfs_from_D0 = baseline_fs (D=0) minus current best peeled_fs.
        delta_fs = ((baseline_fs - peeled_fs)
                    if (baseline_fs is not None and peeled_fs is not None) else None)
        fs_broken = (peeled_fs is None or
                     peeled_fs < LowT or
                     (delta_fs is not None and delta_fs > 0.10))
        print(f"   [D={D}] best_FS={peeled_fs}  Δfs_from_D0={delta_fs}  fs_broken={fs_broken}")

        if not fs_broken:
            # HD is broken but FS still has signal — continue peeling.
            continue

        # Both HD and FS are broken → D* accepted.
        cond_a = (peeled_hd < LowT) and (peeled_fs is None or peeled_fs < LowT)
        cond_b = (delta_hd > 0.10) and (delta_fs is not None and delta_fs > 0.10)
        which = ('A+B' if (cond_a and cond_b)
                 else ('A:absolute' if cond_a else 'B:relative'))

        # Feature evidence: re-evaluate benchmark-derived candidates on the D* peeled state.
        # Up to 3 candidates (distinct K) are evaluated; the best score is saved.
        # Each candidate uses the same ExtraTreesClassifier evidence path.
        # Labeled clearly as NOT ground-truth — proxy evidence only.
        _gt_candidates_eval = []
        if benchmark_candidates:
            for _cand in benchmark_candidates:
                _cand_ev = _eval_with_indices(_cand['indices'], X_cur, y_cur, X_te, y_te)
                _gt_candidates_eval.append({
                    'k':               _cand['k'],
                    'algo':            _cand['algo'],
                    'eval_model':      _cand['eval_model'],
                    'benchmark_score': _cand['benchmark_score'],
                    'score_col':       _cand['score_col'],
                    'n_indices':       len(_cand['indices']),
                    'groundtruth_score': _cand_ev,
                    'is_winner':       False,
                })
            _valid_evals = [c for c in _gt_candidates_eval if c['groundtruth_score'] is not None]
            if _valid_evals:
                _winner = max(_valid_evals, key=lambda c: c['groundtruth_score'])
                _winner['is_winner'] = True
                feat_ev = _winner['groundtruth_score']
                _feat_ev_source_final = (
                    f'groundtruth_best_candidate'
                    f'(K={_winner["k"]}, algo={_winner["algo"]}, '
                    f'n_candidates={len(_gt_candidates_eval)})')
                _gt_winner_algo = _winner['algo']
                _gt_winner_col  = _winner['score_col']
                _gt_winner_k    = _winner['k']
            else:
                feat_ev = peeled_fs  # fallback: all evals failed
                _feat_ev_source_final = 'benchmark_candidates_all_failed_fallback_proxy'
                _gt_winner_algo = None
                _gt_winner_col  = None
                _gt_winner_k    = None
            _dstar_col_w = 20
            print(f"\n   [GT Candidates @ D*={D}]  N_train={len(y_cur)}")
            print(f"   {'Rank':>4}  {'K':>4}  {'Algo':<{_dstar_col_w}}  {'EvalModel':<10}"
                  f"  {'BenchAUC':>9}  {'ProbeAUC':>9}  {'GainVsFS':>9}  {'Win'}")
            print(f"   {'----':>4}  {'----':>4}  {'----':<{_dstar_col_w}}  {'---------':<10}"
                  f"  {'--------':>9}  {'--------':>9}  {'--------':>9}  {'---'}")
            for _ri, _c in enumerate(_gt_candidates_eval, 1):
                _ps  = _c['groundtruth_score']
                _bs  = _c['benchmark_score']
                _ps_s = f'{_ps:.4f}' if _ps is not None else '   n/a'
                _bs_s = f'{_bs:.4f}' if _bs is not None else '   n/a'
                _gvfs = (f'{(_ps - peeled_fs):+.4f}'
                         if (_ps is not None and peeled_fs is not None) else '   n/a')
                _win_s = '✓' if _c['is_winner'] else ''
                print(f"   {_ri:>4}  {str(_c['k']):>4}  {_c['algo'][:_dstar_col_w]:<{_dstar_col_w}}"
                      f"  {_c['eval_model']:<10}  {_bs_s:>9}  {_ps_s:>9}"
                      f"  {_gvfs:>9}  {_win_s}")
        else:
            feat_ev = peeled_fs  # proxy; no benchmark candidates available
            _feat_ev_source_final = 'proxy_peeled_fs_at_D_star'
            _gt_winner_algo = None
            _gt_winner_col  = None
            _gt_winner_k    = None

        return dict(
            d_star=D, X_star=X_cur.copy(), y_star=y_cur.copy(),
            peeled_no_fs_score=peeled_hd,
            peeled_fs_score=peeled_fs,
            feature_evidence_score=feat_ev,
            best_feat_idx=fs_feat_idx,
            best_fs_algo_name=fs_algo,
            run_baseline_hd=baseline_hd,
            run_baseline_fs=baseline_fs,
            feature_evidence_source=_feat_ev_source_final,
            benchmark_evidence_algo=_gt_winner_algo,
            benchmark_score_col=_gt_winner_col,
            benchmark_gt_candidates=_gt_candidates_eval,
            groundtruth_best_k=_gt_winner_k,
            groundtruth_n_candidates=len(_gt_candidates_eval),
            pre_peeling_fs_algo_count=len(pre_peel_fs_algorithms),
            peeling_fs_algo_count=len(peel_fs_algorithms),
            traj_rows=traj_rows,
            completed_algo_names=done_names,
            final_status='accepted_hard_dataset',
            final_reason=(
                f'D*={D}: condition {which} — '
                f'HD={peeled_hd:.4f} (Δhd={delta_hd:.3f}), '
                f'best_FS={peeled_fs} (Δfs={delta_fs}), '
                f'LowT={LowT}'
            ),
        )


# -----------------------------------------------------------------------------
#  Evaluate one algorithm for a list of K (parallelised)
# -----------------------------------------------------------------------------

def evaluate_algorithm(algo_name, algo_fn, hyper_df,
                       X_tr, y_tr, X_te, y_te,
                       k_list, FS_HD,
                       repository, data_name,
                       train_size):

    def _run_k(k):
        return process_input_Convert_Hard(
            k, P=X_tr.shape[1],
            train_data=X_tr, train_labels=y_tr,
            test_data=X_te,  test_labels=y_te,
            data_name=data_name, hyperparamters=hyper_df,
            repository=repository, algo_name=algo_name,
            train_size=train_size,
            no_hyperparameters=no_hyperparameters)

    if algo_name in GPU_ALGOS and torch.cuda.is_available():
        dfs = [_run_k(k) for k in k_list]
    else:
        dfs = Parallel(n_jobs=max(1, mp.cpu_count()-1))(delayed(_run_k)(k) for k in k_list)

    return pd.concat(dfs, ignore_index=True)


# -----------------------------------------------------------------------------
if __name__ == "__main__":
    Convert_Data_To_Hard()
