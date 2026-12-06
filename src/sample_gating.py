"""Phase 6.0.0: size-neutral cost functions and Continuous Sample STG (sample-level stochastic gates).

Two pieces:

* ``build_cost_evaluator`` -- the Phase 6 cost family. It reuses the Report 4 penalty terms of
  ``src.hardening.build_subset_evaluator`` (which is left unchanged) but replaces the
  ``+ selected_N`` term by ``- size_weight * selected_N``:
      size_weight = 0          -> Cost_1 (size-neutral / pure hardness)
      size_weight = lambda > 0 -> Cost_2 (mild reward for keeping more samples)

  ``fs_check="multi"`` (Phase 6.0.2) replaces the in-loop ANOVA-only AUC_AFTER_FS by the maximum over
  the three reporting selectors (ANOVA, ExtraTrees importance, L1-LinearSVC; ``build_fs_candidates``).

* ``optimize_sample_stg`` -- a gradient-based relaxation of the binary sample mask, following the
  per-sample stochastic gates of Lindenbaum, Aizenbud & Kluger (PRAE, "Transductive and Inductive
  Outlier Detection with Robust Autoencoders", Eq. 2) and Yamada et al. (2020):
      z_i = clip(mu_i + eps_i, 0, 1),  eps_i ~ N(0, sigma^2).
  The true cost uses ExtraTrees AUCs, which have no gradient. The gates are therefore trained on a
  differentiable surrogate of the same cost: sample-weighted kernel ridge classifiers whose test
  scores are a closed-form function of z, a soft (sigmoid) AUC, and a soft top-k ANOVA selector.
  Every ``eval_every`` steps the current mask (mu_i > 0) is scored with the *true* evaluator, and at
  the end a short sweep over masks built from the mu ranking is scored too; the best true-cost mask
  is returned. The surrogate only proposes masks; the reported cost is always the true one.
  ``l1_proxy=True`` (Phase 6.0.2, "STG-DualProxy") adds a second soft selector to the surrogate: the
  z-weighted L1 squared-hinge SVM (the LinearSVC objective of ``build_fs_candidates``) is solved by
  warm-started, unrolled FISTA, and its soft top-k |beta| features feed a third kernel-ridge soft AUC.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from src.hardening import (EvalResult, HardeningConstraints, OptimizerResult, build_fs_candidates, fit_etree_auc,
                           fit_fast_fs_auc)

PENALTY = 1000.0


def build_cost_evaluator(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    gt_indices: np.ndarray,
    seed: int,
    constraints: HardeningConstraints,
    fs_k: int | None = None,
    size_weight: float = 0.0,
    fs_check: str = "anova",
) -> Callable[[np.ndarray], EvalResult]:
    """Phase 6 cost: penalties of Report 4 plus ``- size_weight * selected_N`` (Cost_1 when 0).

    ``size_weight = -1`` gives the legacy +N cost. ``fs_check`` = "anova" (Reports 4-6.0.1) or
    "multi" (max AUC_AFTER_FS over ANOVA / ExtraTrees / LinearSVC; per-selector values in ``fs_detail``).
    """
    if fs_check not in ("anova", "multi"):
        raise ValueError(f"Unknown fs_check: {fs_check}")
    cache: dict[bytes, EvalResult] = {}
    fs_detail: dict[bytes, dict[str, float]] = {}
    fs_k = int(gt_indices.size) if fs_k is None else int(fs_k)

    def evaluate_subset(w: np.ndarray) -> EvalResult:
        w = np.asarray(w, dtype=np.uint8)
        key = w.tobytes()
        if key in cache:
            return cache[key]
        selected = np.flatnonzero(w)
        n_sel = int(selected.size)
        if n_sel == 0:
            result = EvalResult(
                cost=5.0 * PENALTY, auc_all=0.5, auc_gt=0.5, auc_after_fs=0.5, hardness_penalty=0.0,
                size_penalty=PENALTY * float(constraints.min_dataset_size),
                balance_penalty=PENALTY * constraints.min_minority_ratio,
                gt_penalty=PENALTY * constraints.min_auc_gt, selected_size=0, positive_ratio=0.0,
                minority_ratio=0.0,
            )
            cache[key] = result
            return result
        X_sub, y_sub = X_pool[selected], y_pool[selected]
        positive_ratio = float(np.mean(y_sub == 1))
        minority_ratio = float(min(positive_ratio, 1.0 - positive_ratio))
        auc_all = fit_etree_auc(X_sub, y_sub, X_test, y_test, seed)
        auc_gt = fit_etree_auc(X_sub[:, gt_indices], y_sub, X_test[:, gt_indices], y_test, seed)
        if fs_check == "anova":
            auc_fs = fit_fast_fs_auc(X_sub, y_sub, X_test, y_test, seed, fs_k)
        elif np.unique(y_sub).size < 2:
            auc_fs = 0.5
        else:
            fs_detail[key] = {name: fit_etree_auc(X_sub[:, idx], y_sub, X_test[:, idx], y_test, seed)
                              for name, idx in build_fs_candidates(X_sub, y_sub, seed, fs_k)}
            auc_fs = max(fs_detail[key].values())

        hardness = PENALTY * max(0.0, max(auc_all, auc_fs) - constraints.max_auc_all)
        gt_pen = PENALTY * max(0.0, constraints.min_auc_gt - auc_gt)
        size_pen = PENALTY * max(0.0, float(constraints.min_dataset_size - n_sel))
        balance_pen = PENALTY * max(0.0, constraints.min_minority_ratio - minority_ratio)
        cost = -size_weight * n_sel + hardness + gt_pen + size_pen + balance_pen
        result = EvalResult(
            cost=float(cost), auc_all=float(auc_all), auc_gt=float(auc_gt), auc_after_fs=float(auc_fs),
            hardness_penalty=float(hardness), size_penalty=float(size_pen),
            balance_penalty=float(balance_pen), gt_penalty=float(gt_pen), selected_size=n_sel,
            positive_ratio=positive_ratio, minority_ratio=minority_ratio,
        )
        cache[key] = result
        return result

    evaluate_subset.cache = cache  # type: ignore[attr-defined]
    evaluate_subset.fs_detail = fs_detail  # type: ignore[attr-defined]
    return evaluate_subset


# ----------------------------------------------------------------------------- STG surrogate


def _rbf(A: torch.Tensor, B: torch.Tensor, feat_w: torch.Tensor | None, gamma: float) -> torch.Tensor:
    """exp(-gamma * sum_j w_j (a_j - b_j)^2) + 1 (the +1 acts as an intercept)."""
    if feat_w is not None:
        s = torch.sqrt(feat_w.clamp_min(0.0))
        A, B = A * s, B * s
    d2 = (A * A).sum(1, keepdim=True) - 2.0 * A @ B.T + (B * B).sum(1)[None, :]
    return torch.exp(-gamma * d2.clamp_min(0.0)) + 1.0


def _weighted_krr_scores(K: torch.Tensor, K_test: torch.Tensor, z: torch.Tensor, y_pm: torch.Tensor,
                         ridge: float) -> torch.Tensor:
    """Test scores of sample-weighted kernel ridge regression on +/-1 labels.

    Primal  beta = (X^T Z X + a I)^-1 X^T Z y  <=>  dual  c = (Z K + a I)^-1 Z y,  f(x) = k(x)^T c.
    A gate z_i = 0 removes sample i exactly (c_i = 0), so z interpolates between masks.
    """
    n = K.shape[0]
    A = z[:, None] * K + ridge * torch.eye(n, dtype=K.dtype)
    c = torch.linalg.solve(A, z * y_pm)
    return K_test @ c


def _soft_auc(scores: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor, temp: float = 0.25) -> torch.Tensor:
    s = (scores - scores.mean()) / (scores.std().detach() + 1e-8)
    diff = s[pos][:, None] - s[neg][None, :]
    return torch.sigmoid(diff / temp).mean()


def _weighted_anova(X: torch.Tensor, y1: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Per-feature two-class F-like statistic (mean gap^2 / pooled variance) under sample weights z."""
    w1, w0 = z * y1, z * (1.0 - y1)
    n1, n0 = w1.sum() + 1e-8, w0.sum() + 1e-8
    m1 = (w1[:, None] * X).sum(0) / n1
    m0 = (w0[:, None] * X).sum(0) / n0
    v1 = (w1[:, None] * (X - m1) ** 2).sum(0)
    v0 = (w0[:, None] * (X - m0) ** 2).sum(0)
    pooled = (v1 + v0) / (n1 + n0) + 1e-6
    return (m1 - m0) ** 2 / pooled


def _soft_topk(score: torch.Tensor, k: int) -> torch.Tensor:
    """Feature weights ~1 for scores above the k-th largest, ~0 below (sigmoid around the k/k+1 gap)."""
    top = torch.topk(score.detach(), k + 1).values
    thr = top[-2:].mean() if top[-1] > 0 else top[-2] / 2.0
    return torch.sigmoid((score - thr) / (score.detach().std() * 0.05 + 1e-8))


def _fista_l1_svc(X: torch.Tensor, y_pm: torch.Tensor, z: torch.Tensor, C: float, L: float,
                  beta0: torch.Tensor, iters: int) -> torch.Tensor:
    """FISTA on  ||beta||_1 + C * sum_i z_i max(0, 1 - y_i x_i beta)^2  (liblinear's L1 LinearSVC with
    sample weights z; X carries an intercept column, penalised as in liblinear). Differentiable in z."""
    beta, v, t = beta0, beta0, 1.0
    for _ in range(iters):
        h = torch.relu(1.0 - y_pm * (X @ v))
        b_new = v + (2.0 * C / L) * (X.T @ (z * y_pm * h))
        b_new = torch.sign(b_new) * torch.relu(b_new.abs() - 1.0 / L)
        t_new = (1.0 + (1.0 + 4.0 * t * t) ** 0.5) / 2.0
        v = b_new + ((t - 1.0) / t_new) * (b_new - beta)
        beta, t = b_new, t_new
    return beta


def _class_balanced_top(mu: np.ndarray, y: np.ndarray, m: int) -> np.ndarray:
    """Mask of the m highest-mu samples, taken per class in proportion to the pool class ratio."""
    w = np.zeros(mu.size, dtype=np.uint8)
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        take = int(round(m * idx.size / y.size))
        w[idx[np.argsort(-mu[idx])[:take]]] = 1
    return w


def optimize_sample_stg(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    gt_indices: np.ndarray,
    evaluate_subset: Callable[[np.ndarray], EvalResult],
    constraints: HardeningConstraints,
    seed: int,
    fs_k: int,
    size_weight: float = 0.0,
    steps: int = 300,
    lr: float = 0.05,
    sigma: float = 0.5,
    mu_init: float = 0.5,
    mu_bound: float = 3.0,
    eval_every: int = 10,
    n_rank_masks: int = 12,
    hardness_margin: float = 0.05,
    gt_margin: float = 0.03,
    ridge: float = 1.0,
    n_mc: int = 2,
    n_threads: int = 2,
    l1_proxy: bool = False,
    l1_C: float = 1.0,
    l1_warmup_iters: int = 2000,
    l1_free_iters: int = 40,
    l1_grad_iters: int = 10,
    method_name: str = "Sample STG",
) -> tuple[OptimizerResult, list[dict[str, Any]]]:
    """Continuous Sample STG. Returns the best true-cost mask and a per-step history.

    With ``l1_proxy`` the L1-SVM coefficients are warm-started across steps: per Monte-Carlo draw,
    ``l1_free_iters`` FISTA iterations run without gradient and the last ``l1_grad_iters`` are
    unrolled for backpropagation (truncated implicit gradient of the L1 support w.r.t. z).
    """
    torch.set_num_threads(n_threads)
    gen = torch.Generator().manual_seed(seed)
    dt = torch.float64

    mean, std = X_pool.mean(0), X_pool.std(0) + 1e-8
    Xp = torch.tensor((X_pool - mean) / std, dtype=dt)
    Xt = torch.tensor((X_test - mean) / std, dtype=dt)
    y1 = torch.tensor(y_pool == 1, dtype=dt)
    y_pm = 2.0 * y1 - 1.0
    pos = torch.tensor(np.flatnonzero(y_test == 1))
    neg = torch.tensor(np.flatnonzero(y_test != 1))
    n_pool, p = Xp.shape
    gt = torch.tensor(np.asarray(gt_indices, dtype=np.int64))
    k = int(fs_k)

    # Fixed kernels: linear on all P features (surrogate of AUC_all) and RBF on the GT columns.
    K_all = Xp @ Xp.T / p + 1.0
    K_all_t = Xt @ Xp.T / p + 1.0
    g_gt = 1.0 / (2.0 * gt.numel())
    K_gt = _rbf(Xp[:, gt], Xp[:, gt], None, g_gt)
    K_gt_t = _rbf(Xt[:, gt], Xp[:, gt], None, g_gt)
    g_fs = 1.0 / (2.0 * k)

    target_h = constraints.max_auc_all - hardness_margin
    target_gt = constraints.min_auc_gt + gt_margin
    target_bal = constraints.min_minority_ratio + 0.02
    target_n = constraints.min_dataset_size + 5
    normal = torch.distributions.Normal(torch.tensor(0.0, dtype=dt), torch.tensor(1.0, dtype=dt))

    mu = torch.full((n_pool,), mu_init, dtype=dt, requires_grad=True)
    opt = torch.optim.Adam([mu], lr=lr)

    if l1_proxy:
        # Raw (unstandardised) features, as LinearSVC sees them in build_fs_candidates.
        Xa = torch.tensor(np.hstack([X_pool, np.ones((n_pool, 1))]), dtype=dt)
        L_l1 = 2.0 * l1_C * float(torch.linalg.matrix_norm(Xa, ord=2)) ** 2
        with torch.no_grad():
            beta_ws = _fista_l1_svc(Xa, y_pm, torch.clamp(mu, 0.0, 1.0), l1_C, L_l1,
                                    torch.zeros(p + 1, dtype=dt), l1_warmup_iters)

    best_w = np.ones(n_pool, dtype=np.uint8)
    best_eval = evaluate_subset(best_w)
    best_feas_w = best_w.copy() if best_eval.is_feasible else None
    best_feas_eval = best_eval if best_eval.is_feasible else None
    history: list[dict[str, Any]] = []

    def consider(w: np.ndarray, source: str, step: int) -> EvalResult:
        nonlocal best_w, best_eval, best_feas_w, best_feas_eval
        ev = evaluate_subset(w)
        if ev.cost < best_eval.cost:
            best_w, best_eval = w.copy(), ev
        if ev.is_feasible and (best_feas_eval is None or ev.cost < best_feas_eval.cost):
            best_feas_w, best_feas_eval = w.copy(), ev
        history.append({"step": step, "source": source, "true_cost": ev.cost, "true_auc_all": ev.auc_all,
                        "true_auc_after_fs": ev.auc_after_fs, "true_auc_gt": ev.auc_gt,
                        "true_n": ev.selected_size, "true_feasible": ev.is_feasible})
        return ev

    for step in range(1, steps + 1):
        opt.zero_grad()
        loss_mc = 0.0
        stats = {"s_auc_all": 0.0, "s_auc_fs": 0.0, "s_auc_gt": 0.0}
        if l1_proxy:
            stats["s_auc_l1"] = 0.0
            betas = []
        for _ in range(n_mc):
            eps = torch.randn(n_pool, generator=gen, dtype=dt) * sigma
            z = torch.clamp(mu + eps, 0.0, 1.0)
            a_all = _soft_auc(_weighted_krr_scores(K_all, K_all_t, z, y_pm, ridge), pos, neg)
            a_gt = _soft_auc(_weighted_krr_scores(K_gt, K_gt_t, z, y_pm, ridge), pos, neg)
            # Soft top-k ANOVA: features whose weighted F is above the k-th largest get weight ~1.
            feat_w = _soft_topk(_weighted_anova(Xp, y1, z), k)
            K_fs = _rbf(Xp, Xp, feat_w, g_fs)
            K_fs_t = _rbf(Xt, Xp, feat_w, g_fs)
            a_fs = _soft_auc(_weighted_krr_scores(K_fs, K_fs_t, z, y_pm, ridge), pos, neg)
            a_hard = torch.maximum(a_all, a_fs)
            if l1_proxy:
                # Soft L1-LinearSVC selector: same soft top-k + kernel-ridge AUC as the ANOVA branch.
                with torch.no_grad():
                    b0 = _fista_l1_svc(Xa, y_pm, z.detach(), l1_C, L_l1, beta_ws, l1_free_iters)
                beta = _fista_l1_svc(Xa, y_pm, z, l1_C, L_l1, b0, l1_grad_iters)
                betas.append(beta.detach())
                feat_l1 = _soft_topk(beta[:-1].abs(), k)
                K_l1 = _rbf(Xp, Xp, feat_l1, g_fs)
                K_l1_t = _rbf(Xt, Xp, feat_l1, g_fs)
                a_l1 = _soft_auc(_weighted_krr_scores(K_l1, K_l1_t, z, y_pm, ridge), pos, neg)
                a_hard = torch.maximum(a_hard, a_l1)
                stats["s_auc_l1"] += float(a_l1.detach()) / n_mc
            zs = z.sum() + 1e-8
            minority = torch.minimum((z * y1).sum(), (z * (1 - y1)).sum()) / zs
            loss = (PENALTY * torch.relu(a_hard - target_h)
                    + PENALTY * torch.relu(target_gt - a_gt)
                    + PENALTY * torch.relu(target_bal - minority))
            loss_mc = loss_mc + loss / n_mc
            stats["s_auc_all"] += float(a_all.detach()) / n_mc
            stats["s_auc_fs"] += float(a_fs.detach()) / n_mc
            stats["s_auc_gt"] += float(a_gt.detach()) / n_mc
        if l1_proxy:
            beta_ws = torch.stack(betas).mean(0)
        expected_n = normal.cdf(mu / sigma).sum()  # E||z||_0 = sum_i P(z_i > 0)
        total = loss_mc + PENALTY * torch.relu(target_n - expected_n) - size_weight * expected_n
        total.backward()
        opt.step()
        with torch.no_grad():
            mu.clamp_(-mu_bound, mu_bound)
        history.append({"step": step, "source": "surrogate", "loss": float(total.detach()), "expected_n": float(expected_n.detach()),
                        "mask_n": int((mu > 0).sum()), **stats})
        if step % eval_every == 0 or step == steps:
            w = (mu.detach().numpy() > 0).astype(np.uint8)
            if w.sum() >= 2:
                consider(w, "threshold", step)

    # Rank sweep: mu is a per-sample "keep" score (PRAE's inductive score); score class-balanced
    # top-m masks along it with the true cost.
    mu_np = mu.detach().numpy()
    for m in np.unique(np.linspace(constraints.min_dataset_size, n_pool, n_rank_masks).round().astype(int)):
        consider(_class_balanced_top(mu_np, y_pool, int(m)), f"rank_top{m}", steps)

    result = OptimizerResult(method=method_name, best_w=best_w, best_eval=best_eval,
                             best_feasible_w=best_feas_w, best_feasible_eval=best_feas_eval)
    return result, history


def n_true_evals(history: list[dict[str, Any]]) -> int:
    return sum(1 for h in history if h["source"] != "surrogate")


__all__ = ["build_cost_evaluator", "optimize_sample_stg", "n_true_evals", "PENALTY"]
