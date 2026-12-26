"""
16-core parallel 5-fold cross-validation benchmark for comparing physics-engineered
feature sets on the two-stage 5D exoplanet photoevaporation MLP emulator.

Implements:
  - Single-threaded BLAS per worker + flat cross-set joblib.Parallel pool (default: 16 cores)
  - Optional --skip-stage1 flag for fast Stage 2-only tie-breakers
  - Leakage-free 80/20 stratified holdout (20% test set untouched)
  - 5-fold StratifiedKFold (Stage 1) and 5-fold KFold on retained planets (Stage 2)
  - In-fold StandardScaler fitting and multi-seed ensemble averaging
  - Exact McNemar's test on paired Stage 1 out-of-fold predictions
  - Paired fold-by-fold deltas, 95% bootstrap CI on pooled OOF R^2,
    relative error percentiles (P50/P95/P99), and regional cliff/high-X_int
    diagnostics on physically reconstructed Stage 2 predictions
"""

from __future__ import annotations

import os

# Must be set before importing numpy / scipy / scikit-learn to prevent
# BLAS thread oversubscription across 16 parallel worker processes.
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import contextlib
import itertools
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover

    @contextlib.contextmanager
    def threadpool_limits(limits: int = 1):
        yield


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_DATA_PATH = (
    "/home/matthew/Documents/Masters/code/Masters/"
    "evolution_model/training_data_5D.csv"
)

T_START_MYR = 10.0
T_STOP_MYR = 5000.0
RETENTION_THRESHOLD = 1e-3
CLIFF_UPPER = 3e-3
HIGH_X_INT_THRESHOLD = 0.1

TEST_SIZE = 0.20
SPLIT_RANDOM_STATE = 42
N_SPLITS = 5
DEFAULT_ENSEMBLE_SEEDS = (42, 43, 44)
DEFAULT_N_BOOT = 2000
DEFAULT_N_JOBS = 16

STAGE1_HIDDEN = (64, 32)
STAGE2_HIDDEN = (100, 100, 50, 15)

FEATURE_SETS: Dict[str, List[str]] = {
    "baseline": [
        "log10_P",
        "M_star",
        "M_core",
        "rho",
        "log10_X_int",
    ],
    "lean_physics": [
        "log10_P",
        "M_star",
        "M_core",
        "rho",
        "log10_X_int",
        "R_core",
        "log10_v_esc_prop",
        "log10_T_eq_prop",
    ],
    "energy_limited": [
        "log10_P",
        "M_star",
        "M_core",
        "rho",
        "log10_X_int",
        "R_core",
        "log10_v_esc_prop",
        "log10_T_eq_prop",
        "log10_F_xuv_prop",
        "log10_psi_prop",
    ],
    "full_physics": [
        "log10_P",
        "M_star",
        "M_core",
        "rho",
        "log10_X_int",
        "R_core",
        "log10_v_esc_prop",
        "log10_T_eq_prop",
        "log10_F_xuv_prop",
        "log10_psi_prop",
        "log10_sonic_prop",
    ],
}


# ---------------------------------------------------------------------------
# Physics Feature Engineering
# ---------------------------------------------------------------------------
def compute_physics_table(
    df: pd.DataFrame,
    t_start: float = T_START_MYR,
    t_stop: float = T_STOP_MYR,
) -> pd.DataFrame:
    """Compute all base and derived physics features matching fast_evolver.py."""
    P = df["Period (days)"].to_numpy(dtype=np.float64)
    M_star = df["Stellar Mass (M_sun)"].to_numpy(dtype=np.float64)
    M_core = df["M_core"].to_numpy(dtype=np.float64)
    rho = df["rho"].to_numpy(dtype=np.float64)
    X_int = df["X_int"].to_numpy(dtype=np.float64)

    # Fortney et al. (2007) core radius in R_earth
    log_M = np.log10(M_core)
    log_M2 = log_M * log_M

    imf = -rho
    rmf = 1.0 - rho
    r_ice = (
        (0.0912 * imf + 0.1603) * log_M2
        + (0.3330 * imf + 0.7387) * log_M
        + (0.4639 * imf + 1.1193)
    )
    r_rock = (
        (0.0592 * rmf + 0.0975) * log_M2
        + (0.2337 * rmf + 0.4938) * log_M
        + (0.3102 * rmf + 0.7932)
    )
    R_core = np.where(rho <= 0.0, r_ice, r_rock)

    # Orbital, thermal, and escape proportionalities
    a_prop = np.cbrt((P ** 2) * M_star)
    T_eq_prop = (a_prop ** (-0.5)) * (M_star ** 1.125)
    v_esc_prop = np.sqrt(M_core / R_core)
    eta_prop = v_esc_prop ** (-0.42)

    # Closed-form XUV fluence proportionality
    t_sat = 100.0 / M_star
    t1 = np.minimum(t_start, t_sat)
    t2 = np.maximum(t_start, t_sat)
    t3 = np.maximum(t_stop, t_sat)
    fluence_int = (t2 - t1) + (t_sat / 0.3) * (
        (t2 / t_sat) ** (-0.3) - (t3 / t_sat) ** (-0.3)
    )
    F_xuv_prop = (M_star ** 0.5) * fluence_int / (a_prop ** 2)

    # Dimensionless stripping ratio and sonic-to-core radius proportionalities
    psi_prop = (eta_prop * (R_core ** 3) * F_xuv_prop) / ((M_core ** 2) * X_int)
    sonic_prop = (M_core * (1.0 + X_int)) / (T_eq_prop * R_core)

    feats = pd.DataFrame(
        {
            "log10_P": np.log10(P),
            "M_star": M_star,
            "M_core": M_core,
            "rho": rho,
            "log10_X_int": np.log10(X_int),
            "R_core": R_core,
            "log10_v_esc_prop": np.log10(v_esc_prop),
            "log10_T_eq_prop": np.log10(T_eq_prop),
            "log10_F_xuv_prop": np.log10(F_xuv_prop),
            "log10_psi_prop": np.log10(psi_prop),
            "log10_sonic_prop": np.log10(sonic_prop),
        },
        index=df.index,
    )

    if not np.all(np.isfinite(feats.to_numpy())):
        bad_cols = [c for c in feats.columns if not np.all(np.isfinite(feats[c]))]
        raise ValueError(f"Non-finite values detected in derived features: {bad_cols}")

    return feats


def build_features(
    df: pd.DataFrame,
    feature_set: str,
    t_start: float = T_START_MYR,
    t_stop: float = T_STOP_MYR,
    physics_table: pd.DataFrame | None = None,
) -> Tuple[np.ndarray, List[str]]:
    """Return feature matrix X and column names for a named candidate feature set."""
    if feature_set not in FEATURE_SETS:
        raise KeyError(
            f"Unknown feature_set '{feature_set}'. Choose from {list(FEATURE_SETS)}"
        )
    table = (
        physics_table
        if physics_table is not None
        else compute_physics_table(df, t_start=t_start, t_stop=t_stop)
    )
    cols = FEATURE_SETS[feature_set]
    return table[cols].to_numpy(dtype=np.float64), cols


# ---------------------------------------------------------------------------
# Metrics & Statistical Tests
# ---------------------------------------------------------------------------
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def exact_mcnemar_test(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> Dict[str, float | int]:
    """Exact two-sided McNemar's test on paired binary predictions."""
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n10 = int(np.sum(a_ok & ~b_ok))  # A correct, B wrong
    n01 = int(np.sum(~a_ok & b_ok))  # A wrong, B correct
    n_disc = n10 + n01
    if n_disc == 0:
        p_value = 1.0
    else:
        p_value = float(
            binomtest(min(n10, n01), n_disc, p=0.5, alternative="two-sided").pvalue
        )
    return {
        "n10": n10,
        "n01": n01,
        "net_b_minus_a": n01 - n10,
        "p_value": p_value,
    }


def bootstrap_r2_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Point estimate and (1 - alpha) percentile bootstrap CI for R^2."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = float(r2_score(y_true, y_pred))
    boot_scores = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        boot_scores[b] = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

    low = float(np.nanpercentile(boot_scores, 100.0 * (alpha / 2.0)))
    high = float(np.nanpercentile(boot_scores, 100.0 * (1.0 - alpha / 2.0)))
    return point, low, high


def compute_stage1_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1_ret": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_strip": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
    }


def reconstruct_y_frac(
    delta_log10_pred: np.ndarray, x_int: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Enforce physical upper bound Delta_log10_X <= 0 and reconstruct Y_frac."""
    clipped_delta = np.minimum(delta_log10_pred, 0.0)
    y_frac_hat = x_int * (10.0 ** clipped_delta)
    return clipped_delta, y_frac_hat


def compute_stage2_metrics(
    y_frac_true: np.ndarray,
    y_frac_pred: np.ndarray,
    delta_true: np.ndarray,
    delta_pred_clipped: np.ndarray,
) -> Dict[str, float]:
    rel_err = np.abs(y_frac_pred - y_frac_true) / y_frac_true
    return {
        "r2_y": float(r2_score(y_frac_true, y_frac_pred)),
        "mae_y": float(mean_absolute_error(y_frac_true, y_frac_pred)),
        "r2_delta": float(r2_score(delta_true, delta_pred_clipped)),
        "rmse_delta": rmse(delta_true, delta_pred_clipped),
        "rel_p50": float(np.percentile(rel_err, 50)),
        "rel_p95": float(np.percentile(rel_err, 95)),
        "rel_p99": float(np.percentile(rel_err, 99)),
    }


def compute_regional_diagnostics(
    y_frac_true: np.ndarray,
    y_frac_pred: np.ndarray,
    delta_true: np.ndarray,
    delta_pred_clipped: np.ndarray,
    x_int: np.ndarray,
) -> Dict[str, Dict[str, float | int]]:
    """Regional OOF error breakdown across cliff, bulk retained, and high X_int."""
    masks = {
        "cliff (1e-3 < Y < 3e-3)": (y_frac_true > RETENTION_THRESHOLD)
        & (y_frac_true < CLIFF_UPPER),
        "bulk (Y >= 3e-3)": y_frac_true >= CLIFF_UPPER,
        "high_X_int (X_int >= 0.1)": x_int >= HIGH_X_INT_THRESHOLD,
    }
    out: Dict[str, Dict[str, float | int]] = {}
    for name, mask in masks.items():
        n_reg = int(np.sum(mask))
        if n_reg == 0:
            out[name] = {"n": 0}
            continue
        metrics = compute_stage2_metrics(
            y_frac_true[mask],
            y_frac_pred[mask],
            delta_true[mask],
            delta_pred_clipped[mask],
        )
        metrics["n"] = n_reg
        out[name] = metrics
    return out


# ---------------------------------------------------------------------------
# Parallel Workers (Single-Threaded BLAS Inside Each Process)
# ---------------------------------------------------------------------------
def _fit_stage1_worker(
    set_name: str,
    fold_idx: int,
    seed: int,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    hidden_layer_sizes: Tuple[int, ...],
    max_iter: int,
) -> Dict:
    """Fit a single (feature_set, fold, seed) Stage 1 classifier."""
    with threadpool_limits(limits=1):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_dev[tr_idx])
        X_va = scaler.transform(X_dev[va_idx])
        y_tr = y_dev[tr_idx]

        t0 = time.perf_counter()
        clf = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            solver="adam",
            batch_size=512,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            max_iter=max_iter,
            random_state=seed,
        )
        clf.fit(X_tr, y_tr)
        fit_sec = time.perf_counter() - t0

        return {
            "set_name": set_name,
            "fold_idx": fold_idx,
            "seed": seed,
            "tr_prob": clf.predict_proba(X_tr)[:, 1],
            "va_prob": clf.predict_proba(X_va)[:, 1],
            "fit_sec": fit_sec,
            "n_iter": int(clf.n_iter_),
            "hit_max_iter": int(clf.n_iter_ >= max_iter),
        }


def _fit_stage2_worker(
    set_name: str,
    fold_idx: int,
    seed: int,
    X_ret_dev: np.ndarray,
    delta_target: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    hidden_layer_sizes: Tuple[int, ...],
    max_iter: int,
) -> Dict:
    """Fit a single (feature_set, fold, seed) Stage 2 regressor."""
    with threadpool_limits(limits=1):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_ret_dev[tr_idx])
        X_va = scaler.transform(X_ret_dev[va_idx])
        delta_tr = delta_target[tr_idx]

        t0 = time.perf_counter()
        reg = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            solver="adam",
            learning_rate_init=1e-3,
            tol=1e-6,
            alpha=1e-6,
            max_iter=max_iter,
            random_state=seed,
        )
        reg.fit(X_tr, delta_tr)
        fit_sec = time.perf_counter() - t0

        return {
            "set_name": set_name,
            "fold_idx": fold_idx,
            "seed": seed,
            "tr_delta_raw": reg.predict(X_tr),
            "va_delta_raw": reg.predict(X_va),
            "fit_sec": fit_sec,
            "n_iter": int(reg.n_iter_),
            "hit_max_iter": int(reg.n_iter_ >= max_iter),
        }


# ---------------------------------------------------------------------------
# Parallel Cross-Validation Orchestrators
# ---------------------------------------------------------------------------
def run_stage1_benchmark_parallel(
    X_by_set: Dict[str, np.ndarray],
    y_dev: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    set_names: List[str],
    seeds: Sequence[int],
    n_jobs: int,
    verbose: int,
    hidden_layer_sizes: Tuple[int, ...] = STAGE1_HIDDEN,
    max_iter: int = 3000,
) -> Tuple[Dict[str, Dict], float]:
    """Dispatch all Stage 1 (set, fold, seed) fits across n_jobs workers."""
    tasks = [
        delayed(_fit_stage1_worker)(
            set_name=name,
            fold_idx=fold_idx,
            seed=seed,
            X_dev=X_by_set[name],
            y_dev=y_dev,
            tr_idx=tr_idx,
            va_idx=va_idx,
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=max_iter,
        )
        for name in set_names
        for fold_idx, (tr_idx, va_idx) in enumerate(splits)
        for seed in seeds
    ]

    print(
        f"\n>>> Launching Stage 1 parallel pool: {len(tasks)} fits across {n_jobs} cores..."
    )
    t0 = time.perf_counter()
    raw_outputs = Parallel(n_jobs=n_jobs, backend="loky", verbose=verbose)(tasks)
    wall_sec = time.perf_counter() - t0

    # Group worker outputs by (set_name, fold_idx)
    grouped: Dict[Tuple[str, int], List[Dict]] = {}
    for item in raw_outputs:
        grouped.setdefault((item["set_name"], item["fold_idx"]), []).append(item)

    results: Dict[str, Dict] = {}
    n_samples = len(y_dev)

    for name in set_names:
        oof_prob = np.empty(n_samples, dtype=np.float64)
        fold_val_metrics: List[Dict[str, float]] = []
        fold_train_metrics: List[Dict[str, float]] = []
        seed_fit_times: List[float] = []
        all_n_iters: List[int] = []
        hit_max_iter = 0

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            items = grouped[(name, fold_idx)]
            tr_prob = np.mean([it["tr_prob"] for it in items], axis=0)
            va_prob = np.mean([it["va_prob"] for it in items], axis=0)
            oof_prob[va_idx] = va_prob

            fold_train_metrics.append(compute_stage1_metrics(y_dev[tr_idx], tr_prob))
            fold_val_metrics.append(compute_stage1_metrics(y_dev[va_idx], va_prob))
            seed_fit_times.extend(it["fit_sec"] for it in items)
            all_n_iters.extend(it["n_iter"] for it in items)
            hit_max_iter += sum(it["hit_max_iter"] for it in items)

        results[name] = {
            "fold_val": fold_val_metrics,
            "fold_train": fold_train_metrics,
            "oof_prob": oof_prob,
            "oof_pred": (oof_prob >= 0.5).astype(int),
            "oof_metrics": compute_stage1_metrics(y_dev, oof_prob),
            "seed_fit_times_sec": seed_fit_times,
            "n_iters": all_n_iters,
            "hit_max_iter": hit_max_iter,
        }

    print(f"    Stage 1 pool finished in {wall_sec:.1f}s wall-clock.")
    return results, wall_sec


def run_stage2_benchmark_parallel(
    X_ret_by_set: Dict[str, np.ndarray],
    y_frac_ret_dev: np.ndarray,
    x_int_ret_dev: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    set_names: List[str],
    seeds: Sequence[int],
    n_jobs: int,
    verbose: int,
    hidden_layer_sizes: Tuple[int, ...] = STAGE2_HIDDEN,
    max_iter: int = 3000,
    n_boot: int = DEFAULT_N_BOOT,
) -> Tuple[Dict[str, Dict], float]:
    """Dispatch all Stage 2 (set, fold, seed) fits across n_jobs workers."""
    delta_target = np.log10(y_frac_ret_dev) - np.log10(x_int_ret_dev)

    tasks = [
        delayed(_fit_stage2_worker)(
            set_name=name,
            fold_idx=fold_idx,
            seed=seed,
            X_ret_dev=X_ret_by_set[name],
            delta_target=delta_target,
            tr_idx=tr_idx,
            va_idx=va_idx,
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=max_iter,
        )
        for name in set_names
        for fold_idx, (tr_idx, va_idx) in enumerate(splits)
        for seed in seeds
    ]

    print(
        f"\n>>> Launching Stage 2 parallel pool: {len(tasks)} fits across {n_jobs} cores..."
    )
    t0 = time.perf_counter()
    raw_outputs = Parallel(n_jobs=n_jobs, backend="loky", verbose=verbose)(tasks)
    wall_sec = time.perf_counter() - t0

    grouped: Dict[Tuple[str, int], List[Dict]] = {}
    for item in raw_outputs:
        grouped.setdefault((item["set_name"], item["fold_idx"]), []).append(item)

    results: Dict[str, Dict] = {}
    n_samples = len(y_frac_ret_dev)

    for name in set_names:
        oof_delta_pred = np.empty(n_samples, dtype=np.float64)
        oof_y_pred = np.empty(n_samples, dtype=np.float64)
        fold_val_metrics: List[Dict[str, float]] = []
        fold_train_metrics: List[Dict[str, float]] = []
        seed_fit_times: List[float] = []
        all_n_iters: List[int] = []
        hit_max_iter = 0

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            items = grouped[(name, fold_idx)]
            tr_delta_raw = np.mean([it["tr_delta_raw"] for it in items], axis=0)
            va_delta_raw = np.mean([it["va_delta_raw"] for it in items], axis=0)

            tr_delta_clip, tr_y_hat = reconstruct_y_frac(
                tr_delta_raw, x_int_ret_dev[tr_idx]
            )
            va_delta_clip, va_y_hat = reconstruct_y_frac(
                va_delta_raw, x_int_ret_dev[va_idx]
            )

            oof_delta_pred[va_idx] = va_delta_clip
            oof_y_pred[va_idx] = va_y_hat

            fold_train_metrics.append(
                compute_stage2_metrics(
                    y_frac_ret_dev[tr_idx], tr_y_hat, delta_target[tr_idx], tr_delta_clip
                )
            )
            fold_val_metrics.append(
                compute_stage2_metrics(
                    y_frac_ret_dev[va_idx], va_y_hat, delta_target[va_idx], va_delta_clip
                )
            )
            seed_fit_times.extend(it["fit_sec"] for it in items)
            all_n_iters.extend(it["n_iter"] for it in items)
            hit_max_iter += sum(it["hit_max_iter"] for it in items)

        oof_metrics = compute_stage2_metrics(
            y_frac_ret_dev, oof_y_pred, delta_target, oof_delta_pred
        )
        r2_point, r2_ci_lo, r2_ci_hi = bootstrap_r2_ci(
            y_frac_ret_dev, oof_y_pred, n_boot=n_boot, seed=SPLIT_RANDOM_STATE
        )
        regional = compute_regional_diagnostics(
            y_frac_ret_dev, oof_y_pred, delta_target, oof_delta_pred, x_int_ret_dev
        )

        results[name] = {
            "fold_val": fold_val_metrics,
            "fold_train": fold_train_metrics,
            "oof_delta_pred": oof_delta_pred,
            "oof_y_pred": oof_y_pred,
            "oof_metrics": oof_metrics,
            "oof_r2_boot": {
                "point": r2_point,
                "ci95_low": r2_ci_lo,
                "ci95_high": r2_ci_hi,
            },
            "regional": regional,
            "seed_fit_times_sec": seed_fit_times,
            "n_iters": all_n_iters,
            "hit_max_iter": hit_max_iter,
        }

    print(f"    Stage 2 pool finished in {wall_sec:.1f}s wall-clock.")
    return results, wall_sec


# ---------------------------------------------------------------------------
# Summary Formatting Helpers
# ---------------------------------------------------------------------------
def agg_metric(fold_dicts: List[Dict[str, float]], key: str) -> Tuple[float, float]:
    vals = np.array([d[key] for d in fold_dicts], dtype=np.float64)
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def print_stage1_summary(
    results: Dict[str, Dict], y_dev: np.ndarray, set_names: List[str]
) -> None:
    print("\n" + "=" * 118)
    print(
        "STAGE 1 (MLPClassifier) — 5-FOLD STRATIFIED CV SUMMARY "
        "(Gap = Val - Train; Fit/seed = 1-core CPU time)"
    )
    print("=" * 118)
    header = (
        f"{'Feature Set':<16} {'d':>2} | "
        f"{'Acc (Val ± std)':>17} {'Gap':>8} | "
        f"{'F1-Ret':>8} {'F1-Str':>8} {'ROC-AUC':>9} | "
        f"{'LogLoss (Val ± std)':>19} {'Gap':>8} | "
        f"{'Fit/seed':>8} {'n_iter':>10}"
    )
    print(header)
    print("-" * len(header))

    for name in set_names:
        res = results[name]
        d = len(FEATURE_SETS[name])
        acc_m, acc_s = agg_metric(res["fold_val"], "acc")
        acc_tr, _ = agg_metric(res["fold_train"], "acc")
        f1_r, _ = agg_metric(res["fold_val"], "f1_ret")
        f1_s, _ = agg_metric(res["fold_val"], "f1_strip")
        auc_m, _ = agg_metric(res["fold_val"], "roc_auc")
        ll_m, ll_s = agg_metric(res["fold_val"], "log_loss")
        ll_tr, _ = agg_metric(res["fold_train"], "log_loss")
        t_mean = float(np.mean(res["seed_fit_times_sec"]))
        it_m = float(np.mean(res["n_iters"]))
        it_s = float(np.std(res["n_iters"], ddof=1)) if len(res["n_iters"]) > 1 else 0.0

        print(
            f"{name:<16} {d:>2} | "
            f"{acc_m * 100:>7.3f}% ± {acc_s * 100:<5.3f}% {(acc_m - acc_tr) * 100:>+7.3f}% | "
            f"{f1_r:>8.5f} {f1_s:>8.5f} {auc_m:>9.6f} | "
            f"{ll_m:>9.5f} ± {ll_s:<7.5f} {ll_m - ll_tr:>+8.5f} | "
            f"{t_mean:>7.2f}s {it_m:>4.0f}±{it_s:<4.0f}"
        )
        if res["hit_max_iter"] > 0:
            print(f"   [!] {name}: hit max_iter in {res['hit_max_iter']} fit(s)")

    print("\n--- Stage 1 Exact McNemar's Test (Paired Out-of-Fold Predictions) ---")
    print(
        f"{'Comparison (A vs B)':<34} | {'n10 (A✓,B✗)':>11} {'n01 (A✗,B✓)':>11} "
        f"{'Net (B-A)':>9} | {'Exact p-val':>12} {'Verdict (α=0.05)':>18}"
    )
    print("-" * 104)
    for name_a, name_b in itertools.combinations(set_names, 2):
        mc = exact_mcnemar_test(
            y_dev, results[name_a]["oof_pred"], results[name_b]["oof_pred"]
        )
        sig = "SIGNIFICANT" if mc["p_value"] < 0.05 else "not significant"
        print(
            f"{name_a + ' vs ' + name_b:<34} | {mc['n10']:>11d} {mc['n01']:>11d} "
            f"{mc['net_b_minus_a']:>+9d} | {mc['p_value']:>12.4e} {sig:>18}"
        )


def print_stage2_summary(results: Dict[str, Dict], set_names: List[str]) -> None:
    print("\n" + "=" * 128)
    print(
        "STAGE 2 (MLPRegressor, Retained Planets) — 5-FOLD CV ON RECONSTRUCTED Y_frac "
        "(Gap = Val - Train; Fit/seed = 1-core CPU time)"
    )
    print("=" * 128)
    header = (
        f"{'Feature Set':<16} {'d':>2} | "
        f"{'R²(Y) Val ± std':>19} {'Gap':>9} | "
        f"{'Pooled OOF R² [95% Boot CI]':>30} | "
        f"{'MAE(Y)':>9} {'RMSE(ΔlogX)':>11} | "
        f"{'RelErr P50/P95/P99 (%)':>24} | {'Fit/seed':>8}"
    )
    print(header)
    print("-" * len(header))

    for name in set_names:
        res = results[name]
        d = len(FEATURE_SETS[name])
        r2_m, r2_s = agg_metric(res["fold_val"], "r2_y")
        r2_tr, _ = agg_metric(res["fold_train"], "r2_y")
        mae_m, _ = agg_metric(res["fold_val"], "mae_y")
        rmse_m, _ = agg_metric(res["fold_val"], "rmse_delta")
        oof = res["oof_metrics"]
        boot = res["oof_r2_boot"]
        t_mean = float(np.mean(res["seed_fit_times_sec"]))

        ci_str = (
            f"{boot['point']:.6f} [{boot['ci95_low']:.6f}, {boot['ci95_high']:.6f}]"
        )
        rel_str = (
            f"{oof['rel_p50'] * 100:>5.2f} / "
            f"{oof['rel_p95'] * 100:>5.2f} / "
            f"{oof['rel_p99'] * 100:>6.2f}"
        )
        print(
            f"{name:<16} {d:>2} | "
            f"{r2_m:>9.6f} ± {r2_s:<7.6f} {r2_m - r2_tr:>+9.6f} | "
            f"{ci_str:>30} | "
            f"{mae_m:>9.6f} {rmse_m:>11.5f} | "
            f"{rel_str:>24} | {t_mean:>7.2f}s"
        )
        if res["hit_max_iter"] > 0:
            print(f"   [!] {name}: hit max_iter in {res['hit_max_iter']} fit(s)")

    print("\n--- Stage 2 Raw Target (Δlog10 X) & Convergence Diagnostics ---")
    header2 = (
        f"{'Feature Set':<16} | "
        f"{'R²(ΔlogX) Val ± std':>20} {'Gap':>9} | "
        f"{'RMSE(ΔlogX) Val ± std':>21} {'Gap':>9} | "
        f"{'MAE(Y) Gap':>10} | {'n_iter (mean±std)':>17}"
    )
    print(header2)
    print("-" * len(header2))
    for name in set_names:
        res = results[name]
        r2d_m, r2d_s = agg_metric(res["fold_val"], "r2_delta")
        r2d_tr, _ = agg_metric(res["fold_train"], "r2_delta")
        rmd_m, rmd_s = agg_metric(res["fold_val"], "rmse_delta")
        rmd_tr, _ = agg_metric(res["fold_train"], "rmse_delta")
        mae_m, _ = agg_metric(res["fold_val"], "mae_y")
        mae_tr, _ = agg_metric(res["fold_train"], "mae_y")
        it_m = float(np.mean(res["n_iters"]))
        it_s = float(np.std(res["n_iters"], ddof=1)) if len(res["n_iters"]) > 1 else 0.0
        print(
            f"{name:<16} | "
            f"{r2d_m:>9.6f} ± {r2d_s:<8.6f} {r2d_m - r2d_tr:>+9.6f} | "
            f"{rmd_m:>9.5f} ± {rmd_s:<9.5f} {rmd_m - rmd_tr:>+9.5f} | "
            f"{mae_m - mae_tr:>+10.6f} | {it_m:>7.1f} ± {it_s:<7.1f}"
        )

    print(
        "\n--- Stage 2 Paired Fold-by-Fold Differences (Δ_k = Metric_B,k - Metric_A,k) ---"
    )
    pairs = list(zip(set_names[:-1], set_names[1:]))
    if len(set_names) > 2:
        pairs.append((set_names[0], set_names[-1]))

    for name_a, name_b in pairs:
        va_a = results[name_a]["fold_val"]
        va_b = results[name_b]["fold_val"]

        d_r2 = np.array([b["r2_y"] - a["r2_y"] for a, b in zip(va_a, va_b)])
        d_mae = np.array([b["mae_y"] - a["mae_y"] for a, b in zip(va_a, va_b)])
        d_rmse = np.array(
            [b["rmse_delta"] - a["rmse_delta"] for a, b in zip(va_a, va_b)]
        )
        d_p95 = np.array([b["rel_p95"] - a["rel_p95"] for a, b in zip(va_a, va_b)])

        print(f"\n  {name_a}  --->  {name_b}:")
        print(
            f"    Δ R²(Y)      : mean={np.mean(d_r2):+.6f} ± {np.std(d_r2, ddof=1):.6f} "
            f"| improved {int(np.sum(d_r2 > 0))}/{len(d_r2)} folds "
            f"| folds=[{', '.join(f'{x:+.6f}' for x in d_r2)}]"
        )
        print(
            f"    Δ MAE(Y)     : mean={np.mean(d_mae):+.6f} ± {np.std(d_mae, ddof=1):.6f} "
            f"| improved {int(np.sum(d_mae < 0))}/{len(d_mae)} folds "
            f"| folds=[{', '.join(f'{x:+.6f}' for x in d_mae)}]"
        )
        print(
            f"    Δ RMSE(ΔlogX): mean={np.mean(d_rmse):+.5f} ± {np.std(d_rmse, ddof=1):.5f} "
            f"| improved {int(np.sum(d_rmse < 0))}/{len(d_rmse)} folds "
            f"| folds=[{', '.join(f'{x:+.5f}' for x in d_rmse)}]"
        )
        print(
            f"    Δ RelErr P95 : mean={np.mean(d_p95) * 100:+.3f}% ± {np.std(d_p95, ddof=1) * 100:.3f}% "
            f"| improved {int(np.sum(d_p95 < 0))}/{len(d_p95)} folds"
        )

    print("\n--- Stage 2 Regional Out-of-Fold Error Diagnostics ---")
    regions = list(results[set_names[0]]["regional"].keys())
    for reg_name in regions:
        n_reg = results[set_names[0]]["regional"][reg_name]["n"]
        print(f"\n  Region: {reg_name}  (N = {n_reg})")
        r_hdr = (
            f"    {'Feature Set':<16} | {'R²(Y)':>9} {'MAE(Y)':>10} "
            f"{'RMSE(ΔlogX)':>11} | {'P50 Rel%':>9} {'P95 Rel%':>9} {'P99 Rel%':>9}"
        )
        print(r_hdr)
        print("    " + "-" * (len(r_hdr) - 4))
        for name in set_names:
            rm = results[name]["regional"][reg_name]
            if rm["n"] == 0:
                print(f"    {name:<16} | (no samples)")
                continue
            print(
                f"    {name:<16} | {rm['r2_y']:>9.5f} {rm['mae_y']:>10.6f} "
                f"{rm['rmse_delta']:>11.5f} | "
                f"{rm['rel_p50'] * 100:>8.2f}% {rm['rel_p95'] * 100:>8.2f}% "
                f"{rm['rel_p99'] * 100:>8.2f}%"
            )


def serialize_results(
    stage1_res: Dict[str, Dict] | None,
    stage2_res: Dict[str, Dict],
    y_dev: np.ndarray,
    set_names: List[str],
    meta: Dict,
) -> Dict:
    """Strip large OOF arrays and package summary metrics for JSON export."""
    s1_out = None
    mcnemar_out = None

    if stage1_res is not None:
        s1_out = {}
        for name in set_names:
            r = stage1_res[name]
            s1_out[name] = {
                "features": FEATURE_SETS[name],
                "fold_val": r["fold_val"],
                "fold_train": r["fold_train"],
                "oof_metrics": r["oof_metrics"],
                "seed_fit_times_sec": r["seed_fit_times_sec"],
                "n_iters": r["n_iters"],
                "hit_max_iter": r["hit_max_iter"],
            }

        mcnemar_out = {}
        for a, b in itertools.combinations(set_names, 2):
            mcnemar_out[f"{a}_vs_{b}"] = exact_mcnemar_test(
                y_dev, stage1_res[a]["oof_pred"], stage1_res[b]["oof_pred"]
            )

    s2_out = {}
    for name in set_names:
        r = stage2_res[name]
        s2_out[name] = {
            "features": FEATURE_SETS[name],
            "fold_val": r["fold_val"],
            "fold_train": r["fold_train"],
            "oof_metrics": r["oof_metrics"],
            "oof_r2_boot": r["oof_r2_boot"],
            "regional": r["regional"],
            "seed_fit_times_sec": r["seed_fit_times_sec"],
            "n_iters": r["n_iters"],
            "hit_max_iter": r["hit_max_iter"],
        }

    return {
        "metadata": meta,
        "stage1": s1_out,
        "stage1_mcnemar": mcnemar_out,
        "stage2": s2_out,
    }


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="16-core parallel 5-fold CV feature-set benchmark."
    )
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_ENSEMBLE_SEEDS),
        help="Ensemble seeds averaged inside each fold (default: 42 43 44).",
    )
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=DEFAULT_N_JOBS,
        help="Number of parallel worker processes (default: 16; -1 for all cores).",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=5,
        help="Joblib verbosity level for progress updates (default: 5; 0 for quiet).",
    )
    parser.add_argument(
        "--sets",
        type=str,
        nargs="+",
        default=list(FEATURE_SETS.keys()),
        choices=list(FEATURE_SETS.keys()),
        help="Subset of candidate feature sets to benchmark.",
    )
    parser.add_argument(
        "--skip-stage1",
        action="store_true",
        help="Skip Stage 1 classifier benchmark and run Stage 2 regressor CV only.",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Optional path to export benchmark results as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_total = time.perf_counter()

    df = pd.read_csv(args.data)
    y_frac_all = df["Final Envelope Fraction"].to_numpy(dtype=np.float64)
    y_bin_all = (y_frac_all > RETENTION_THRESHOLD).astype(int)
    x_int_all = df["X_int"].to_numpy(dtype=np.float64)

    # Compute physics feature table once
    physics_table = compute_physics_table(df, t_start=T_START_MYR, t_stop=T_STOP_MYR)

    # Leakage-free 80/20 stratified holdout (20% test indices untouched)
    all_idx = np.arange(len(df))
    dev_idx, test_idx = train_test_split(
        all_idx,
        test_size=TEST_SIZE,
        random_state=SPLIT_RANDOM_STATE,
        stratify=y_bin_all,
    )

    y_dev = y_bin_all[dev_idx]
    y_frac_dev = y_frac_all[dev_idx]
    x_int_dev = x_int_all[dev_idx]
    df_dev = df.iloc[dev_idx]
    phys_dev = physics_table.iloc[dev_idx]

    # Stage 2 subset: strictly retained planets within the 80% dev set
    ret_mask_dev = y_dev == 1
    y_frac_ret_dev = y_frac_dev[ret_mask_dev]
    x_int_ret_dev = x_int_dev[ret_mask_dev]

    print(
        f"Loaded {len(df):,} planets | Dev (80%): {len(dev_idx):,} "
        f"(retained: {int(ret_mask_dev.sum()):,}, {ret_mask_dev.mean() * 100:.1f}%) | "
        f"Untouched Test (20%): {len(test_idx):,}"
    )
    stage1_desc = "SKIPPED" if args.skip_stage1 else str(STAGE1_HIDDEN)
    print(
        f"CV protocol: {args.n_splits}-fold | Seeds/fold: {tuple(args.seeds)} | "
        f"Workers: {args.n_jobs} (1 BLAS thread/worker) | "
        f"Stage 1 MLP: {stage1_desc} | Stage 2 MLP: {STAGE2_HIDDEN}"
    )

    # Build feature arrays once per candidate set
    X_by_set: Dict[str, np.ndarray] = {}
    X_ret_by_set: Dict[str, np.ndarray] = {}
    for name in args.sets:
        X_mat, _ = build_features(df_dev, feature_set=name, physics_table=phys_dev)
        if not args.skip_stage1:
            X_by_set[name] = X_mat
        X_ret_by_set[name] = X_mat[ret_mask_dev]

    stage1_results: Dict[str, Dict] | None = None
    s1_wall_sec = 0.0
    if not args.skip_stage1:
        skf = StratifiedKFold(
            n_splits=args.n_splits, shuffle=True, random_state=SPLIT_RANDOM_STATE
        )
        stage1_splits = list(skf.split(np.zeros(len(y_dev)), y_dev))
        stage1_results, s1_wall_sec = run_stage1_benchmark_parallel(
            X_by_set=X_by_set,
            y_dev=y_dev,
            splits=stage1_splits,
            set_names=args.sets,
            seeds=args.seeds,
            n_jobs=args.n_jobs,
            verbose=args.verbose,
            hidden_layer_sizes=STAGE1_HIDDEN,
        )

    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=SPLIT_RANDOM_STATE)
    stage2_splits = list(kf.split(np.zeros(len(y_frac_ret_dev))))

    stage2_results, s2_wall_sec = run_stage2_benchmark_parallel(
        X_ret_by_set=X_ret_by_set,
        y_frac_ret_dev=y_frac_ret_dev,
        x_int_ret_dev=x_int_ret_dev,
        splits=stage2_splits,
        set_names=args.sets,
        seeds=args.seeds,
        n_jobs=args.n_jobs,
        verbose=args.verbose,
        hidden_layer_sizes=STAGE2_HIDDEN,
        n_boot=args.n_boot,
    )

    if stage1_results is not None:
        print_stage1_summary(stage1_results, y_dev, args.sets)
    print_stage2_summary(stage2_results, args.sets)

    elapsed = time.perf_counter() - t_total
    s1_str = "skipped" if args.skip_stage1 else f"{s1_wall_sec:.1f}s"
    print(
        f"\nTotal wall-clock runtime: {elapsed:.1f}s "
        f"(Stage 1: {s1_str} | Stage 2: {s2_wall_sec:.1f}s)"
    )

    if args.save_json:
        payload = serialize_results(
            stage1_results,
            stage2_results,
            y_dev,
            args.sets,
            meta={
                "data_path": args.data,
                "n_total": len(df),
                "n_dev": len(dev_idx),
                "n_dev_retained": int(ret_mask_dev.sum()),
                "n_test_holdout": len(test_idx),
                "n_splits": args.n_splits,
                "n_jobs": args.n_jobs,
                "seeds": list(args.seeds),
                "skip_stage1": args.skip_stage1,
                "stage1_hidden": None if args.skip_stage1 else list(STAGE1_HIDDEN),
                "stage2_hidden": list(STAGE2_HIDDEN),
                "stage1_wall_sec": None if args.skip_stage1 else s1_wall_sec,
                "stage2_wall_sec": s2_wall_sec,
                "runtime_sec": elapsed,
            },
        )
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Saved benchmark results to {out_path}")


if __name__ == "__main__":
    main()