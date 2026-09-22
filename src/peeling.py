from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, AdaBoostClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC


def _auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Binary/multiclass AUC from predict_proba output, matching the HD driver's convention."""
    if len(np.unique(y_true)) < 2:
        return 1.0
    if probs.shape[1] == 2:
        return roc_auc_score(y_true, probs[:, 1])
    return roc_auc_score(y_true, probs, multi_class="ovr")


def _eval_hd(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, random_state: int
) -> tuple[float, float, float, str]:
    """Fit ExtraTrees + AdaBoost on the full feature set; return (best_auc, et_auc, abc_auc, winner_name)."""
    et = ExtraTreesClassifier(random_state=random_state)
    abc = AdaBoostClassifier(random_state=random_state)
    et.fit(X_tr, y_tr)
    abc.fit(X_tr, y_tr)
    et_auc = _auc(y_te, et.predict_proba(X_te))
    abc_auc = _auc(y_te, abc.predict_proba(X_te))
    winner = "ETree" if et_auc >= abc_auc else "AdaBoost"
    return max(et_auc, abc_auc), et_auc, abc_auc, winner


def _fs_rankings(X_tr: np.ndarray, y_tr: np.ndarray, random_state: int) -> dict[str, np.ndarray]:
    """Best-first feature index ranking for each of the 4 fixed FS channels."""
    rankings: dict[str, np.ndarray] = {}

    skb = SelectKBest(f_classif, k="all").fit(X_tr, y_tr)
    anova_scores = np.nan_to_num(skb.scores_, nan=-np.inf)
    rankings["ANOVA"] = np.argsort(-anova_scores)

    svc = LinearSVC(random_state=random_state).fit(X_tr, y_tr)
    coef = np.abs(svc.coef_)
    svc_importance = coef.sum(axis=0) if coef.ndim > 1 else coef.ravel()
    rankings["LinearSVC"] = np.argsort(-svc_importance)

    # NOTE: same model family as the HD driver, so this channel is correlated with the
    # HD gate by construction — the other 3 channels (2 non-tree supervised + 1
    # unsupervised) exist precisely so the FS phase isn't just "HD again".
    et = ExtraTreesClassifier(random_state=random_state).fit(X_tr, y_tr)
    rankings["ExtraTrees"] = np.argsort(-et.feature_importances_)

    vt = VarianceThreshold().fit(X_tr)
    rankings["low_variance"] = np.argsort(-vt.variances_)

    return rankings


def _fs_sweep(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    k_list: list[int],
    random_state: int,
) -> tuple[float, str, int, list[int], dict[str, float]]:
    """Evaluate all 4 FS channels x k_list; return the single best (auc, algo, k, feat_idx)
    plus each algorithm's own best AUC across K (for reporting/CSV)."""
    rankings = _fs_rankings(X_tr, y_tr, random_state)

    best_auc, best_algo, best_k, best_idx = -np.inf, None, None, None
    per_algo_best: dict[str, float] = {}
    for algo_name, ranking in rankings.items():
        algo_best = -np.inf
        for k in k_list:
            idx = ranking[:k]
            evaluator = ExtraTreesClassifier(random_state=random_state)
            evaluator.fit(X_tr[:, idx], y_tr)
            auc = _auc(y_te, evaluator.predict_proba(X_te[:, idx]))
            algo_best = max(algo_best, auc)
            if auc > best_auc:
                best_auc, best_algo, best_k, best_idx = auc, algo_name, k, idx.tolist()
        per_algo_best[algo_name] = algo_best

    return best_auc, best_algo, best_k, best_idx, per_algo_best


def peeling_procedure(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    tau: int = 50,
    low_auc_threshold: float | None = None,
    random_state: int = 42,
    output_csv_path: str | None = None,
) -> dict:
    """Two-phase HD-then-FS 'Peeling Procedure' for dataset hardening.

    At each depth D the training set is stratified-sampled down to
    keep_frac = 1 - D/10 of the ORIGINAL (D=0) per-class sample counts (D runs
    1..9 in steps of 1, then 9.5). At every step an HD gate is evaluated on the
    full feature set (ExtraTrees + AdaBoost, hd_auc = max of the two, both fit
    on the current peeled train set and scored on the fixed test set). Only
    once HD is broken (hd_auc < LowT or a >0.10 drop from the D=0 HD baseline)
    does an FS gate run: 4 fixed feature-selection channels (ANOVA f-test,
    LinearSVC |coef|, ExtraTrees importances, VarianceThreshold variance —
    unsupervised) are each ranked and swept over a small K list; a shared
    ExtraTreesClassifier evaluates every (algorithm, K) subset and the best AUC
    across all of them is fs_auc. FS is broken under the same
    threshold/relative-drop rule against the D=0 FS baseline. D* (status
    "Success") is accepted the first step where both gates are broken in the
    same iteration; if D exceeds 9.5 first, status is "Fail". LowT defaults to
    min(0.70, round(max(baseline_hd, baseline_fs) * 0.9, 2)) when
    low_auc_threshold is None. tau is a safety floor: peeling stops early
    (Fail) if any class's target count would drop below 2 samples, or the
    total peeled size would drop below tau.
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test)
    y_test = np.asarray(y_test)

    P = X_train.shape[1]
    k_list = sorted(set(min(P, k) for k in (max(1, P // 10), max(1, P // 4), max(1, P // 2))))

    rng = np.random.RandomState(random_state)

    orig_classes, orig_counts = np.unique(y_train, return_counts=True)
    orig_count_by_class = dict(zip(orig_classes, orig_counts))

    baseline_hd, baseline_et_auc, baseline_abc_auc, baseline_hd_winner = _eval_hd(
        X_train, y_train, X_test, y_test, random_state
    )
    baseline_fs, baseline_fs_algo, baseline_fs_k, _baseline_fs_idx, baseline_fs_by_algo = _fs_sweep(
        X_train, y_train, X_test, y_test, k_list, random_state
    )

    LowT = (
        low_auc_threshold
        if low_auc_threshold is not None
        else min(0.70, round(max(baseline_hd, baseline_fs) * 0.9, 2))
    )

    traj_rows = [
        {
            "D": 0.0,
            "N_train": len(y_train),
            "hd_auc": baseline_hd,
            "et_auc": baseline_et_auc,
            "abc_auc": baseline_abc_auc,
            "hd_winner": baseline_hd_winner,
            "fs_auc": baseline_fs,
            "best_fs_algo": baseline_fs_algo,
            "best_fs_k": baseline_fs_k,
            "fs_auc_ANOVA": baseline_fs_by_algo.get("ANOVA"),
            "fs_auc_LinearSVC": baseline_fs_by_algo.get("LinearSVC"),
            "fs_auc_ExtraTrees": baseline_fs_by_algo.get("ExtraTrees"),
            "fs_auc_low_variance": baseline_fs_by_algo.get("low_variance"),
            "hd_broken": False,
            "fs_broken": False,
        }
    ]

    X_cur, y_cur = X_train.copy(), y_train.copy()
    d_star = None
    peeled_hd_score = peeled_fs_score = None
    best_fs_algo = best_fs_k = best_feat_idx = None
    final_status = "Fail"
    final_reason = "reached max peeling depth without both gates breaking"

    D = 0.0
    while True:
        D = D + 1 if D < 9 else D + 0.5
        if D > 9.5:
            final_reason = f"exceeded max peeling depth (D={D}) without finding D*"
            break

        keep_frac = 1 - D / 10
        parts_X, parts_y = [], []
        floor_hit = False
        for cls in orig_classes:
            target_n = int(round(keep_frac * orig_count_by_class[cls]))
            if target_n < 2:
                floor_hit = True
                break
            cur_idx = np.where(y_cur == cls)[0]
            target_n = min(target_n, len(cur_idx))
            chosen = rng.choice(cur_idx, size=target_n, replace=False)
            parts_X.append(X_cur[chosen])
            parts_y.append(y_cur[chosen])

        if floor_hit or sum(len(p) for p in parts_y) < tau:
            final_reason = f"safety floor hit at D={D} (class<2 samples or total<tau={tau})"
            break

        X_cur = np.concatenate(parts_X, axis=0)
        y_cur = np.concatenate(parts_y, axis=0)

        hd_auc, et_auc, abc_auc, hd_winner = _eval_hd(X_cur, y_cur, X_test, y_test, random_state)
        delta_hd = baseline_hd - hd_auc
        hd_broken = (hd_auc < LowT) or (delta_hd > 0.10)

        fs_auc = fs_algo = fs_k = fs_idx = None
        fs_by_algo: dict[str, float] = {}
        fs_broken = False
        if hd_broken:
            fs_auc, fs_algo, fs_k, fs_idx, fs_by_algo = _fs_sweep(
                X_cur, y_cur, X_test, y_test, k_list, random_state
            )
            delta_fs = baseline_fs - fs_auc
            fs_broken = (fs_auc < LowT) or (delta_fs > 0.10)

        traj_rows.append(
            {
                "D": D,
                "N_train": len(y_cur),
                "hd_auc": hd_auc,
                "et_auc": et_auc,
                "abc_auc": abc_auc,
                "hd_winner": hd_winner,
                "fs_auc": fs_auc,
                "best_fs_algo": fs_algo,
                "best_fs_k": fs_k,
                "fs_auc_ANOVA": fs_by_algo.get("ANOVA"),
                "fs_auc_LinearSVC": fs_by_algo.get("LinearSVC"),
                "fs_auc_ExtraTrees": fs_by_algo.get("ExtraTrees"),
                "fs_auc_low_variance": fs_by_algo.get("low_variance"),
                "hd_broken": hd_broken,
                "fs_broken": fs_broken,
            }
        )

        if hd_broken and fs_broken:
            d_star = D
            peeled_hd_score, peeled_fs_score = hd_auc, fs_auc
            best_fs_algo, best_fs_k, best_feat_idx = fs_algo, fs_k, fs_idx
            final_status = "Success"
            final_reason = f"D*={D}: hd_auc={hd_auc:.4f}, fs_auc={fs_auc:.4f}, LowT={LowT}"
            break

    result = {
        "d_star": d_star,
        "X_star": X_cur,
        "y_star": y_cur,
        "peeled_hd_score": peeled_hd_score,
        "peeled_fs_score": peeled_fs_score,
        "best_fs_algo": best_fs_algo,
        "best_fs_k": best_fs_k,
        "best_feat_idx": best_feat_idx,
        "run_baseline_hd": baseline_hd,
        "run_baseline_fs": baseline_fs,
        "LowT": LowT,
        "final_status": final_status,
        "final_reason": final_reason,
        "traj_rows": traj_rows,
    }

    if output_csv_path is not None:
        pd.DataFrame(traj_rows).to_csv(output_csv_path, index=False)

    return result
