"""Time-budgeted (~30 min) rough-pass hyperparameter search for five_d_MLRP_3.py.

Uses a wall-clock deadline instead of a fixed trial count, evaluates the current
baseline parameters as Trial 0, checkpoints every completed trial to CSV, and
refits the winning Stage 1 and Stage 2 configs on the full 80% training split
for final held-out test evaluation.
"""

from __future__ import annotations

import os

# Keep BLAS single-threaded inside each parallel worker to avoid CPU contention.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
import json
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    log_loss,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

from fiveD_training_data import t_start, t_stop

DEFAULT_DATA_PATH = Path(
    "/home/matthew/Documents/Masters/code/Masters/evolution_model/training_data_5D.csv"
)
DEFAULT_OUTPUT_DIR = Path("evolution_model/rough_tuning_results")
RETENTION_THRESHOLD = 1e-3
RANDOM_STATE = 42

# Broad architecture pools for a rough pass.
CLF_ARCHITECTURES: list[tuple[int, ...]] = [
    (64, 32),
    (64, 64, 32),
    (100, 100, 50, 15),
    (128, 64, 32),
    (128, 128, 64),
    (128, 128, 64, 32),
    (256, 128, 64),
    (256, 128, 64, 32),
]

REG_ARCHITECTURES: list[tuple[int, ...]] = [
    (64, 64, 32),
    (100, 100, 50, 15),
    (128, 128, 64),
    (128, 128, 128),
    (128, 128, 64, 32),
    (200, 100, 50),
    (256, 128, 64),
    (256, 128, 64, 32),
    (256, 256, 128, 64),
]

# Shared per-worker state initialized once per pool to avoid re-pickling arrays.
_WORKER_DATA: dict[str, Any] = {}


def _init_worker(payload: dict[str, Any]) -> None:
    _WORKER_DATA.clear()
    _WORKER_DATA.update(payload)


def calc_features(data: pd.DataFrame) -> np.ndarray:
    """Compute the 10-feature input matrix matching five_d_MLRP_3.py."""
    period = data["Period (days)"].to_numpy(dtype=np.float64)
    mass = data["Stellar Mass (M_sun)"].to_numpy(dtype=np.float64)
    m_core = data["M_core"].to_numpy(dtype=np.float64)
    rho = data["rho"].to_numpy(dtype=np.float64)
    x_int = data["X_int"].to_numpy(dtype=np.float64)

    log_m = np.log10(m_core)
    log_m2 = log_m * log_m
    ice_fraction = -rho
    rock_fraction = 1.0 - rho

    ice_radius = (
        (0.0912 * ice_fraction + 0.1603) * log_m2
        + (0.3330 * ice_fraction + 0.7387) * log_m
        + (0.4639 * ice_fraction + 1.1193)
    )
    rock_radius = (
        (0.0592 * rock_fraction + 0.0975) * log_m2
        + (0.2337 * rock_fraction + 0.4938) * log_m
        + (0.3102 * rock_fraction + 0.7932)
    )
    core_radius = np.where(rho <= 0.0, ice_radius, rock_radius)

    log_v_esc = np.log10(np.sqrt(m_core / core_radius))
    semi_major_axis = np.cbrt(period**2 * mass)
    t_eq = (mass**1.125) * (semi_major_axis ** (-0.5))

    t_sat = 100.0 / mass
    t_1 = np.minimum(t_start, t_sat)
    t_2 = np.maximum(t_start, t_sat)
    t_3 = np.maximum(t_stop, t_sat)

    f_xuv = (
        (mass**0.5)
        * (
            (t_2 - t_1)
            + (t_sat / 0.3)
            * (((t_2 / t_sat) ** (-0.3)) - ((t_3 / t_sat) ** (-0.3)))
        )
        / (semi_major_axis**2)
    )

    eta = (10.0**log_v_esc) ** (-0.42)
    psi = eta * (core_radius**3) * f_xuv / ((m_core**2) * x_int)

    return np.column_stack(
        (
            np.log10(period),
            mass,
            m_core,
            rho,
            np.log10(x_int),  # column 4: log10(X_int)
            core_radius,
            log_v_esc,
            np.log10(t_eq),
            np.log10(f_xuv),
            np.log10(psi),
        )
    )


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(10.0 ** rng.uniform(np.log10(low), np.log10(high)))


def sample_clf_params(rng: np.random.Generator, trial_id: int) -> dict[str, Any]:
    """Trial 0 tests the current baseline; subsequent trials sample broadly."""
    if trial_id == 0:
        return {
            "hidden_layer_sizes": (100, 100, 50, 15),
            "activation": "relu",
            "alpha": 1e-4,
            "learning_rate_init": 1e-3,
            "batch_size": 512,
            "n_iter_no_change": 15,
        }
    return {
        "hidden_layer_sizes": CLF_ARCHITECTURES[int(rng.integers(len(CLF_ARCHITECTURES)))],
        "activation": str(rng.choice(["relu", "tanh"])),
        "alpha": _log_uniform(rng, 1e-7, 1e-1),
        "learning_rate_init": _log_uniform(rng, 2e-4, 8e-3),
        "batch_size": int(rng.choice([128, 256, 512, 1024])),
        "n_iter_no_change": int(rng.choice([12, 20, 30])),
    }


def sample_reg_params(rng: np.random.Generator, trial_id: int) -> dict[str, Any]:
    """Trial 0 tests the current baseline; subsequent trials sample broadly."""
    if trial_id == 0:
        return {
            "hidden_layer_sizes": (100, 100, 50, 15),
            "activation": "relu",
            "alpha": 1e-6,
            "learning_rate_init": 1e-3,
            "batch_size": 200,
            "early_stopping": False,
            "n_iter_no_change": 20,
        }
    return {
        "hidden_layer_sizes": REG_ARCHITECTURES[int(rng.integers(len(REG_ARCHITECTURES)))],
        "activation": str(rng.choice(["relu", "tanh"])),
        "alpha": _log_uniform(rng, 1e-8, 1e-2),
        "learning_rate_init": _log_uniform(rng, 1e-4, 5e-3),
        "batch_size": int(rng.choice([64, 128, 256, 512])),
        "early_stopping": bool(rng.choice([True, False], p=[0.75, 0.25])),
        "n_iter_no_change": int(rng.choice([15, 25, 35])),
    }


def _eval_clf_trial(trial_id: int, params: dict[str, Any], max_iter: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = MLPClassifier(
            solver="adam",
            early_stopping=True,
            validation_fraction=0.1,
            max_iter=max_iter,
            random_state=RANDOM_STATE,
            **params,
        )
        model.fit(_WORKER_DATA["x_tr"], _WORKER_DATA["y_tr"])

    probs = model.predict_proba(_WORKER_DATA["x_val"])[:, 1]
    preds = (probs >= 0.5).astype(int)
    val_loss = float(log_loss(_WORKER_DATA["y_val"], probs))
    val_acc = float(accuracy_score(_WORKER_DATA["y_val"], preds))

    return {
        "trial_id": trial_id,
        "val_log_loss": val_loss,
        "val_accuracy": val_acc,
        "n_iter": int(model.n_iter_),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        **params,
    }


def _eval_reg_trial(trial_id: int, params: dict[str, Any], max_iter: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = MLPRegressor(
            solver="adam",
            validation_fraction=0.1,
            tol=1e-5,
            max_iter=max_iter,
            random_state=RANDOM_STATE,
            **params,
        )
        model.fit(_WORKER_DATA["a_tr"], _WORKER_DATA["b_tr_delta"])

    pred_delta = model.predict(_WORKER_DATA["a_val"])
    rmse_delta = float(root_mean_squared_error(_WORKER_DATA["b_val_delta"], pred_delta))

    # Apply the same physical clipping as five_d_MLRP_3.py for validation metrics.
    pred_log = _WORKER_DATA["a_val_log_x_int"] + np.minimum(pred_delta, 0.0)
    pred_frac = 10.0**pred_log
    true_frac = _WORKER_DATA["b_val_true_frac"]
    rel_err = np.abs(pred_frac - true_frac) / true_frac

    return {
        "trial_id": trial_id,
        "val_rmse_delta": rmse_delta,
        "val_r2": float(r2_score(true_frac, pred_frac)),
        "val_median_rel_err": float(np.median(rel_err)),
        "val_p95_rel_err": float(np.percentile(rel_err, 95)),
        "val_p99_rel_err": float(np.percentile(rel_err, 99)),
        "n_iter": int(model.n_iter_),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        **params,
    }


def run_timed_search(
    stage_name: str,
    budget_sec: float,
    workers: int,
    payload: dict[str, Any],
    sampler: Any,
    evaluator: Any,
    max_iter: int,
    metric_col: str,
    csv_path: Path,
) -> list[dict[str, Any]]:
    """Run parallel trials until the stage wall-clock budget is reached."""
    rng = np.random.default_rng(RANDOM_STATE)
    start = time.monotonic()
    deadline = start + budget_sec

    results: list[dict[str, Any]] = []
    best_score = float("inf")
    next_trial_id = 0
    in_flight: dict[Future[dict[str, Any]], int] = {}

    print(
        f"\n=== {stage_name}: budget={budget_sec / 60:.1f} min, "
        f"workers={workers}, max_iter={max_iter} ==="
    )

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(payload,),
    ) as pool:
        try:
            # Fill initial worker slots.
            for _ in range(workers):
                params = sampler(rng, next_trial_id)
                fut = pool.submit(evaluator, next_trial_id, params, max_iter)
                in_flight[fut] = next_trial_id
                next_trial_id += 1

            while in_flight:
                done, _ = wait(in_flight, timeout=5.0, return_when=FIRST_COMPLETED)
                for fut in done:
                    in_flight.pop(fut)
                    row = fut.result()
                    results.append(row)

                    # Checkpoint sorted results after every completed trial.
                    df = pd.DataFrame(results).sort_values(metric_col, ascending=True)
                    df.to_csv(csv_path, index=False)

                    score = float(row[metric_col])
                    is_best = score < best_score
                    if is_best:
                        best_score = score

                    elapsed_min = (time.monotonic() - start) / 60.0
                    budget_min = budget_sec / 60.0
                    tag = " *BEST*" if is_best else ""
                    extra = (
                        f"acc={row['val_accuracy']:.4%}"
                        if "val_accuracy" in row
                        else f"p95={row['val_p95_rel_err']:.2%} med={row['val_median_rel_err']:.2%}"
                    )
                    print(
                        f"[{stage_name} | {elapsed_min:4.1f}/{budget_min:4.1f}m | "
                        f"trial {row['trial_id']:03d}] {metric_col}={score:.5f} "
                        f"{extra} arch={row['hidden_layer_sizes']} act={row['activation']} "
                        f"({row['elapsed_sec']:.1f}s){tag}",
                        flush=True,
                    )

                    # Stop submitting once remaining time is likely shorter than one trial.
                    avg_trial = float(np.mean([r["elapsed_sec"] for r in results]))
                    remaining = deadline - time.monotonic()
                    if remaining > max(5.0, 0.5 * avg_trial):
                        params = sampler(rng, next_trial_id)
                        new_fut = pool.submit(evaluator, next_trial_id, params, max_iter)
                        in_flight[new_fut] = next_trial_id
                        next_trial_id += 1

        except KeyboardInterrupt:
            print(f"\nInterrupted during {stage_name}. Cancelling queued trials...")
            for fut in in_flight:
                fut.cancel()

    results.sort(key=lambda r: r[metric_col])
    return results


def _extract_model_params(row: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: row[k] for k in keys}


def _to_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def parse_args() -> argparse.Namespace:
    default_workers = max(1, (os.cpu_count() or 2) - 1)
    parser = argparse.ArgumentParser(
        description="30-minute rough-pass hyperparameter search for five_d_MLRP_3.py."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--minutes",
        type=float,
        default=30.0,
        help="Total wall-clock budget in minutes (default: 30).",
    )
    parser.add_argument(
        "--clf-frac",
        type=float,
        default=0.30,
        help="Fraction of search budget allocated to Stage 1 classifier (default: 0.30).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Parallel worker processes (default: {default_workers}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_start = time.monotonic()

    # Reserve ~2 minutes from a 30-min budget for final refit & test evaluation.
    reserve_sec = min(120.0, args.minutes * 60.0 * 0.1)
    search_budget_sec = max(60.0, args.minutes * 60.0 - reserve_sec)
    clf_budget_sec = search_budget_sec * args.clf_frac
    reg_budget_sec = search_budget_sec * (1.0 - args.clf_frac)

    data = pd.read_csv(args.data)
    x_all = calc_features(data)

    y_frac = data["Final Envelope Fraction"].to_numpy(dtype=np.float64)
    retained_mask = y_frac > RETENTION_THRESHOLD
    y_cls = retained_mask.astype(int)
    log_y_frac = np.where(retained_mask, np.log10(np.maximum(y_frac, 1e-12)), np.nan)

    # Identical 80/20 split to five_d_MLRP_3.py so held-out test metrics match directly.
    (
        x_train_full,
        x_test,
        y_train_full,
        y_test,
        log_y_train_full,
        log_y_test,
    ) = train_test_split(
        x_all,
        y_cls,
        log_y_frac,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=retained_mask,
    )

    # --- Stage 1 rough pass (85/15 validation split inside x_train_full) ---
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y_train_full,
    )
    clf_val_scaler = StandardScaler()
    clf_payload = {
        "x_tr": clf_val_scaler.fit_transform(x_tr),
        "x_val": clf_val_scaler.transform(x_val),
        "y_tr": y_tr,
        "y_val": y_val,
    }
    clf_results = run_timed_search(
        stage_name="Stage 1 CLF",
        budget_sec=clf_budget_sec,
        workers=args.workers,
        payload=clf_payload,
        sampler=sample_clf_params,
        evaluator=_eval_clf_trial,
        max_iter=800,
        metric_col="val_log_loss",
        csv_path=args.out_dir / "rough_clf_results.csv",
    )

    # --- Stage 2 rough pass (85/15 validation split inside retained training rows) ---
    a_train_full = x_train_full[y_train_full == 1]
    b_train_log_full = log_y_train_full[y_train_full == 1]
    b_train_delta_full = b_train_log_full - a_train_full[:, 4]

    a_tr, a_val, b_tr_delta, b_val_delta, _, b_val_log = train_test_split(
        a_train_full,
        b_train_delta_full,
        b_train_log_full,
        test_size=0.15,
        random_state=RANDOM_STATE,
    )
    reg_val_scaler = StandardScaler()
    reg_payload = {
        "a_tr": reg_val_scaler.fit_transform(a_tr),
        "a_val": reg_val_scaler.transform(a_val),
        "b_tr_delta": b_tr_delta,
        "b_val_delta": b_val_delta,
        "a_val_log_x_int": a_val[:, 4],
        "b_val_true_frac": 10.0**b_val_log,
    }
    reg_results = run_timed_search(
        stage_name="Stage 2 REG",
        budget_sec=reg_budget_sec,
        workers=args.workers,
        payload=reg_payload,
        sampler=sample_reg_params,
        evaluator=_eval_reg_trial,
        max_iter=1200,
        metric_col="val_rmse_delta",
        csv_path=args.out_dir / "rough_reg_results.csv",
    )

    # --- Refit best configs on full 80% training split & evaluate on 20% test set ---
    summary: dict[str, Any] = {}

    if clf_results:
        best_clf_params = _extract_model_params(
            clf_results[0],
            (
                "hidden_layer_sizes",
                "activation",
                "alpha",
                "learning_rate_init",
                "batch_size",
                "n_iter_no_change",
            ),
        )
        print("\nRefitting best Stage 1 classifier on full 80% training split...")
        clf_scaler = StandardScaler()
        x_train_sc = clf_scaler.fit_transform(x_train_full)
        x_test_sc = clf_scaler.transform(x_test)

        clf_final = MLPClassifier(
            solver="adam",
            early_stopping=True,
            validation_fraction=0.1,
            max_iter=3000,
            random_state=RANDOM_STATE,
            **best_clf_params,
        )
        clf_final.fit(x_train_sc, y_train_full)
        probs = clf_final.predict_proba(x_test_sc)[:, 1]
        preds = (probs >= 0.5).astype(int)
        test_acc = float(accuracy_score(y_test, preds))
        test_loss = float(log_loss(y_test, probs))

        print(f"Stage 1 Held-Out Test Accuracy: {test_acc:.4%} | Log Loss: {test_loss:.6f}")
        print(classification_report(y_test, preds))
        summary["classifier"] = {
            "trials_completed": len(clf_results),
            "best_params": best_clf_params,
            "best_val_log_loss": clf_results[0]["val_log_loss"],
            "test_accuracy": test_acc,
            "test_log_loss": test_loss,
        }

    if reg_results:
        best_reg_params = _extract_model_params(
            reg_results[0],
            (
                "hidden_layer_sizes",
                "activation",
                "alpha",
                "learning_rate_init",
                "batch_size",
                "early_stopping",
                "n_iter_no_change",
            ),
        )
        print("Refitting best Stage 2 regressor on full 80% retained training split...")
        reg_scaler = StandardScaler()
        a_train_sc = reg_scaler.fit_transform(a_train_full)
        a_test = x_test[y_test == 1]
        a_test_sc = reg_scaler.transform(a_test)
        b_test_true = 10.0 ** log_y_test[y_test == 1]

        reg_final = MLPRegressor(
            solver="adam",
            validation_fraction=0.1,
            tol=1e-6,
            max_iter=3000,
            random_state=RANDOM_STATE,
            **best_reg_params,
        )
        reg_final.fit(a_train_sc, b_train_delta_full)

        pred_delta = reg_final.predict(a_test_sc)
        pred_frac = 10.0 ** (a_test[:, 4] + np.minimum(pred_delta, 0.0))
        rel_err = np.abs(pred_frac - b_test_true) / b_test_true

        test_metrics = {
            "test_r2": float(r2_score(b_test_true, pred_frac)),
            "test_mae": float(mean_absolute_error(b_test_true, pred_frac)),
            "test_median_rel_err": float(np.median(rel_err)),
            "test_p95_rel_err": float(np.percentile(rel_err, 95)),
            "test_p99_rel_err": float(np.percentile(rel_err, 99)),
        }
        print(
            f"Stage 2 Held-Out Test -> R²: {test_metrics['test_r2']:.6f} | "
            f"Median err: {test_metrics['test_median_rel_err']:.2%} | "
            f"95th: {test_metrics['test_p95_rel_err']:.2%} | "
            f"99th: {test_metrics['test_p99_rel_err']:.2%}"
        )
        summary["regressor"] = {
            "trials_completed": len(reg_results),
            "best_params": best_reg_params,
            "best_val_rmse_delta": reg_results[0]["val_rmse_delta"],
            **test_metrics,
        }

    summary["total_elapsed_min"] = round((time.monotonic() - run_start) / 60.0, 2)
    out_json = args.out_dir / "rough_best_hyperparameters.json"
    out_json.write_text(json.dumps(_to_json_safe(summary), indent=2))
    print(f"\nDone in {summary['total_elapsed_min']} min. Summary saved to {out_json}")


if __name__ == "__main__":
    main()