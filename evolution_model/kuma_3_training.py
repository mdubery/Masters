from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from time import time
from typing import Any

# Prevent BLAS thread oversubscription across worker processes on small 128x8 matrices.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

_KUMA_AB_MIN = 0.01
_KUMA_AB_MAX = 150.0
_LOG_AB_MIN = float(np.log(_KUMA_AB_MIN))
_LOG_AB_MAX = float(np.log(_KUMA_AB_MAX))

# Per-worker read-only state initialized once when each worker spawns.
_WORKER_LOG_TAU: NDArray[np.float64] | None = None
_WORKER_K: int = 3
_WORKER_R_SCALE: str = "linear"


def _unpack_kuma(
    theta: NDArray[np.float64],
    k: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Map unconstrained (3k - 1) vector -> (weights, a, b)."""
    if k == 1:
        weights = np.array([1.0], dtype=np.float64)
        a = np.exp(theta[0:1])
        b = np.exp(theta[1:2])
        return weights, a, b

    logits = np.empty(k, dtype=np.float64)
    logits[:-1] = theta[: k - 1]
    logits[-1] = 0.0
    logits -= np.max(logits)
    exp_z = np.exp(logits)
    weights = exp_z / np.sum(exp_z)

    a = np.exp(theta[k - 1 : 2 * k - 1])
    b = np.exp(theta[2 * k - 1 : 3 * k - 1])
    return weights, a, b


def _eval_kuma_interior(
    log_tau_col: NDArray[np.float64],
    weights: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate K-component Kumaraswamy mixture on interior tau in (0, 1)."""
    a_log_t = a[None, :] * log_tau_col
    v = np.maximum(-np.expm1(a_log_t), 1e-300)
    k_mat = np.exp(np.clip(b[None, :] * np.log(v), -700.0, 0.0))
    return k_mat @ weights


def _residual_and_jac_interior(
    theta: NDArray[np.float64],
    log_tau_col: NDArray[np.float64],
    target_int: NDArray[np.float64],
    k: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute interior residual y(tau) - target and exact (M, 3k - 1) Jacobian."""
    weights, a, b = _unpack_kuma(theta, k)
    m = log_tau_col.shape[0]
    jac = np.empty((m, 3 * k - 1), dtype=np.float64)

    a_log_t = a[None, :] * log_tau_col
    u = np.exp(a_log_t)
    v = np.maximum(-np.expm1(a_log_t), 1e-300)
    log_v = np.log(v)

    k_mat = np.exp(np.clip(b[None, :] * log_v, -700.0, 0.0))
    y_int = k_mat @ weights

    if k > 1:
        jac[:, : k - 1] = weights[: k - 1][None, :] * (
            k_mat[:, : k - 1] - y_int[:, None]
        )

    expo = (b[None, :] - 1.0) * log_v
    v_pow = np.where(expo > -700.0, np.exp(np.clip(expo, -700.0, 700.0)), 0.0)
    jac[:, k - 1 : 2 * k - 1] = (
        -weights[None, :] * a[None, :] * b[None, :] * v_pow * u * log_tau_col
    )
    jac[:, 2 * k - 1 : 3 * k - 1] = weights[None, :] * b[None, :] * k_mat * log_v

    return y_int - target_int, jac


def _build_seeds_and_bounds(
    k: int,
) -> tuple[list[NDArray[np.float64]], NDArray[np.float64], NDArray[np.float64]]:
    """Create primary + fallback initial guesses and box bounds for K components."""
    z0 = np.zeros(k - 1, dtype=np.float64)
    if k == 1:
        seeds = [
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([np.log(3.0), np.log(0.5)], dtype=np.float64),
        ]
    else:
        a1 = np.geomspace(0.35, 6.0, k)
        b1 = np.geomspace(3.0, 0.6, k)
        a2 = np.geomspace(0.15, 18.0, k)
        b2 = np.geomspace(8.0, 0.25, k)
        seeds = [
            np.concatenate([z0, np.log(a1), np.log(b1)]),
            np.concatenate([z0, np.log(a2), np.log(b2)]),
        ]

    lb = np.concatenate(
        [
            np.full(k - 1, -12.0, dtype=np.float64),
            np.full(2 * k, _LOG_AB_MIN, dtype=np.float64),
        ]
    )
    ub = np.concatenate(
        [
            np.full(k - 1, 12.0, dtype=np.float64),
            np.full(2 * k, _LOG_AB_MAX, dtype=np.float64),
        ]
    )
    return seeds, lb, ub


def _fit_single_curve(
    y_int: NDArray[np.float64],
    log_tau_col: NDArray[np.float64],
    k: int,
    seeds: list[NDArray[np.float64]],
    lb: NDArray[np.float64],
    ub: NDArray[np.float64],
    retry_mae_threshold: float = 0.015,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """Fit one rescaled interior curve and return (weights, a, b, y_pred_int, mae_re)."""
    best_cost = np.inf
    best_x = seeds[0]

    for attempt, x0 in enumerate(seeds):
        cache: dict[str, Any] = {"theta": None, "res": None, "jac": None}

        def _eval_cached(
            th: NDArray[np.float64],
            _cache: dict[str, Any] = cache,
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            if _cache["theta"] is None or not np.array_equal(th, _cache["theta"]):
                r, j = _residual_and_jac_interior(th, log_tau_col, y_int, k)
                _cache["theta"] = th.copy()
                _cache["res"] = r
                _cache["jac"] = j
            return _cache["res"], _cache["jac"]

        opt = least_squares(
            fun=lambda th: _eval_cached(th)[0],
            x0=x0,
            jac=lambda th: _eval_cached(th)[1],
            bounds=(lb, ub),
            method="trf",
            ftol=1e-6,
            xtol=1e-6,
            gtol=1e-6,
            max_nfev=120,
        )
        if opt.cost < best_cost:
            best_cost = float(opt.cost)
            best_x = opt.x

        # Skip fallback retry if the primary fit is already tight.
        if attempt == 0 and float(np.mean(np.abs(opt.fun))) <= retry_mae_threshold:
            break

    weights, a, b = _unpack_kuma(best_x, k)
    order = np.argsort(a)
    weights = weights[order]
    a = a[order]
    b = b[order]

    y_pred_int = _eval_kuma_interior(log_tau_col, weights, a, b)
    # Include both pinned endpoints (error = 0 at tau=0 and tau=1) in full-track MAE.
    mae_re = float(np.sum(np.abs(y_pred_int - y_int)) / (y_int.size + 2))
    return weights, a, b, y_pred_int, mae_re


def _init_worker(tau: NDArray[np.float64], k: int, r_scale: str) -> None:
    global _WORKER_LOG_TAU, _WORKER_K, _WORKER_R_SCALE
    _WORKER_LOG_TAU = np.log(tau[1:-1])[:, None]
    _WORKER_K = k
    _WORKER_R_SCALE = r_scale


def _fit_chunk(
    payload: tuple[int, NDArray[np.float64], NDArray[np.float64]],
) -> dict[str, Any]:
    """Fit a chunk of (X_warped, Rtr_warped) rows inside a worker process."""
    start_idx, x_chunk, r_chunk = payload
    assert _WORKER_LOG_TAU is not None
    log_tau_col = _WORKER_LOG_TAU
    k = _WORKER_K
    r_scale = _WORKER_R_SCALE
    seeds, lb, ub = _build_seeds_and_bounds(k)

    n = x_chunk.shape[0]
    valid_x = np.zeros(n, dtype=bool)
    valid_r = np.zeros(n, dtype=bool)

    x_w = np.full((n, k), np.nan, dtype=np.float64)
    x_a = np.full((n, k), np.nan, dtype=np.float64)
    x_b = np.full((n, k), np.nan, dtype=np.float64)
    x_mae_re = np.full(n, np.nan, dtype=np.float64)
    x_mae_dex = np.full(n, np.nan, dtype=np.float64)

    r_w = np.full((n, k), np.nan, dtype=np.float64)
    r_a = np.full((n, k), np.nan, dtype=np.float64)
    r_b = np.full((n, k), np.nan, dtype=np.float64)
    r_mae_re = np.full(n, np.nan, dtype=np.float64)
    r_mae_phys = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        # --- Fit X_re ---
        x_row = x_chunk[i]
        if np.all(np.isfinite(x_row)) and np.all(x_row > 0.0):
            log10_x = np.log10(x_row)
            dx = log10_x[0] - log10_x[-1]
            if dx > 1e-6:
                x_re_int = np.clip((log10_x[1:-1] - log10_x[-1]) / dx, 0.0, 1.0)
                w, a, b, y_pred_int, mae_re = _fit_single_curve(
                    x_re_int, log_tau_col, k, seeds, lb, ub
                )
                valid_x[i] = True
                x_w[i] = w
                x_a[i] = a
                x_b[i] = b
                x_mae_re[i] = mae_re
                pred_log10_x = log10_x[-1] + y_pred_int * dx
                x_mae_dex[i] = float(
                    np.sum(np.abs(pred_log10_x - log10_x[1:-1])) / log10_x.size
                )

        # --- Fit R_re ---
        r_row = r_chunk[i]
        if np.all(np.isfinite(r_row)) and np.all(r_row > 0.0):
            if r_scale == "log":
                log_r = np.log(r_row)
                d_r = log_r[0] - log_r[-1]
                if abs(d_r) > 1e-6:
                    r_re_int = np.clip((log_r[1:-1] - log_r[-1]) / d_r, 0.0, 1.0)
                    w, a, b, y_pred_int, mae_re = _fit_single_curve(
                        r_re_int, log_tau_col, k, seeds, lb, ub
                    )
                    valid_r[i] = True
                    r_w[i] = w
                    r_a[i] = a
                    r_b[i] = b
                    r_mae_re[i] = mae_re
                    pred_r = np.exp(log_r[-1] + y_pred_int * d_r)
                    r_mae_phys[i] = float(
                        np.sum(np.abs(pred_r - r_row[1:-1])) / r_row.size
                    )
            else:
                d_r = r_row[0] - r_row[-1]
                if abs(d_r) > 1e-6:
                    r_re_int = np.clip((r_row[1:-1] - r_row[-1]) / d_r, 0.0, 1.0)
                    w, a, b, y_pred_int, mae_re = _fit_single_curve(
                        r_re_int, log_tau_col, k, seeds, lb, ub
                    )
                    valid_r[i] = True
                    r_w[i] = w
                    r_a[i] = a
                    r_b[i] = b
                    r_mae_re[i] = mae_re
                    pred_r = r_row[-1] + y_pred_int * d_r
                    r_mae_phys[i] = float(
                        np.sum(np.abs(pred_r - r_row[1:-1])) / r_row.size
                    )

    return {
        "start": start_idx,
        "count": n,
        "valid_x": valid_x,
        "valid_r": valid_r,
        "x_w": x_w,
        "x_a": x_a,
        "x_b": x_b,
        "x_mae_re": x_mae_re,
        "x_mae_dex": x_mae_dex,
        "r_w": r_w,
        "r_a": r_a,
        "r_b": r_b,
        "r_mae_re": r_mae_re,
        "r_mae_phys": r_mae_phys,
    }


def _print_summary(
    label: str,
    mask: NDArray[np.bool_],
    x_mae_re: NDArray[np.float64],
    x_mae_dex: NDArray[np.float64],
    r_mae_re: NDArray[np.float64],
    r_mae_phys: NDArray[np.float64],
) -> None:
    cnt = int(mask.sum())
    if cnt == 0:
        print(f"  {label:<10s}: n=0")
        return
    print(
        f"  {label:<10s} (n={cnt:>7,}) | "
        f"X_re MAE={np.nanmean(x_mae_re[mask]):.4f} | "
        f"|d log10 X| MAE={np.nanmean(x_mae_dex[mask]):.4f} p99={np.nanquantile(x_mae_dex[mask], 0.99):.4f} dex | "
        f"R_re MAE={np.nanmean(r_mae_re[mask]):.4f} | "
        f"|d R_tr| MAE={np.nanmean(r_mae_phys[mask]):.4f} p99={np.nanquantile(r_mae_phys[mask], 0.99):.4f} Re"
    )


def parse_args() -> argparse.Namespace:
    default_in = Path(__file__).with_name("NA_training_data_5D_logwarped.npz")
    parser = argparse.ArgumentParser(
        description="Fit K-component Kumaraswamy parameters to all warped tracks in an NPZ file."
    )
    parser.add_argument("--input", type=Path, default=default_in, help="Input warped tracks .npz path.")
    parser.add_argument("--output", type=Path, default=None, help="Output weights .npz path.")
    parser.add_argument("--k", type=int, default=3, help="Number of Kumaraswamy components (default: 3).")
    parser.add_argument(
        "--r-scale",
        choices=("linear", "log"),
        default="linear",
        help="Rescaling mode for Rtr_warped (default: linear; use 'log' to cut stripped radius tail error).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(os.cpu_count() or 4, 32),
        help="Number of parallel worker processes.",
    )
    parser.add_argument("--chunk-size", type=int, default=512, help="Tracks per worker task.")
    parser.add_argument(
        "--max-tracks",
        type=int,
        default=None,
        help="Optional cap on number of tracks for a quick pilot run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.k < 1:
        raise ValueError("--k must be >= 1")

    in_path: Path = args.input
    out_path: Path = args.output or in_path.with_name(
        f"{in_path.stem}_kuma{args.k}_{args.r_scale}R_weights.npz"
    )

    t0 = time()
    with np.load(in_path) as data:
        tau = np.asarray(data["tau"], dtype=np.float64)
        params = np.asarray(data["params"], dtype=np.float64)
        is_stripped = np.asarray(data["is_stripped"], dtype=bool).ravel()
        t_strip = np.asarray(data["t_strip"], dtype=np.float64).ravel()
        r_core = np.asarray(data["R_core"], dtype=np.float64).ravel()
        x_warped = np.asarray(data["X_warped"], dtype=np.float64)
        r_warped = np.asarray(data["Rtr_warped"], dtype=np.float64)

    if tau[0] != 0.0 or tau[-1] != 1.0 or not np.all(np.diff(tau) > 0.0):
        raise ValueError("Expected strictly increasing tau grid spanning [0.0, 1.0].")

    n_total = x_warped.shape[0]
    if args.max_tracks is not None:
        n_total = min(n_total, args.max_tracks)
        params = params[:n_total]
        is_stripped = is_stripped[:n_total]
        t_strip = t_strip[:n_total]
        r_core = r_core[:n_total]
        x_warped = x_warped[:n_total]
        r_warped = r_warped[:n_total]

    k = args.k
    print(
        f"Fitting {k}K Kumaraswamy ({args.r_scale} R scaling) on {n_total:,} tracks "
        f"from {in_path.name} using {args.workers} workers..."
    )

    # Pre-allocate output arrays
    valid_x = np.zeros(n_total, dtype=bool)
    valid_r = np.zeros(n_total, dtype=bool)
    x_w = np.full((n_total, k), np.nan, dtype=np.float64)
    x_a = np.full((n_total, k), np.nan, dtype=np.float64)
    x_b = np.full((n_total, k), np.nan, dtype=np.float64)
    x_mae_re = np.full(n_total, np.nan, dtype=np.float64)
    x_mae_dex = np.full(n_total, np.nan, dtype=np.float64)

    r_w = np.full((n_total, k), np.nan, dtype=np.float64)
    r_a = np.full((n_total, k), np.nan, dtype=np.float64)
    r_b = np.full((n_total, k), np.nan, dtype=np.float64)
    r_mae_re = np.full(n_total, np.nan, dtype=np.float64)
    r_mae_phys = np.full(n_total, np.nan, dtype=np.float64)

    # Save endpoints so downstream reconstruction needs only this file
    x_init = x_warped[:, 0].copy()
    x_end = x_warped[:, -1].copy()
    r_init = r_warped[:, 0].copy()
    r_end = r_warped[:, -1].copy()

    chunk_starts = list(range(0, n_total, args.chunk_size))
    next_chunk_idx = 0
    done_tracks = 0
    max_in_flight = max(1, args.workers * 2)
    in_flight: set[Future[dict[str, Any]]] = set()

    def _consume(res: dict[str, Any]) -> None:
        nonlocal done_tracks
        s = res["start"]
        e = s + res["count"]
        valid_x[s:e] = res["valid_x"]
        valid_r[s:e] = res["valid_r"]
        x_w[s:e] = res["x_w"]
        x_a[s:e] = res["x_a"]
        x_b[s:e] = res["x_b"]
        x_mae_re[s:e] = res["x_mae_re"]
        x_mae_dex[s:e] = res["x_mae_dex"]
        r_w[s:e] = res["r_w"]
        r_a[s:e] = res["r_a"]
        r_b[s:e] = res["r_b"]
        r_mae_re[s:e] = res["r_mae_re"]
        r_mae_phys[s:e] = res["r_mae_phys"]
        done_tracks += res["count"]

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_worker,
        initargs=(tau, k, args.r_scale),
    ) as pool:
        last_print = 0.0
        while next_chunk_idx < len(chunk_starts) or in_flight:
            while next_chunk_idx < len(chunk_starts) and len(in_flight) < max_in_flight:
                s = chunk_starts[next_chunk_idx]
                e = min(s + args.chunk_size, n_total)
                in_flight.add(pool.submit(_fit_chunk, (s, x_warped[s:e], r_warped[s:e])))
                next_chunk_idx += 1

            finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in finished:
                _consume(fut.result())

            now = time()
            if (now - last_print >= 2.0) or done_tracks == n_total:
                elapsed = max(now - t0, 1e-6)
                rate = done_tracks / elapsed
                eta = (n_total - done_tracks) / max(rate, 1e-6)
                print(
                    f"  {100.0 * done_tracks / n_total:5.1f}% ({done_tracks:,}/{n_total:,}) | "
                    f"{rate:,.0f} tracks/s | elapsed {elapsed:.1f}s | ETA {eta:.1f}s"
                )
                last_print = now

    print("\n================ FIT SUMMARY ================")
    both_valid = valid_x & valid_r
    print(
        f"Valid X: {int(valid_x.sum()):,}/{n_total:,} | "
        f"Valid R: {int(valid_r.sum()):,}/{n_total:,} | "
        f"Both: {int(both_valid.sum()):,}/{n_total:,}"
    )
    _print_summary("Stripped", both_valid & is_stripped, x_mae_re, x_mae_dex, r_mae_re, r_mae_phys)
    _print_summary("Retained", both_valid & ~is_stripped, x_mae_re, x_mae_dex, r_mae_re, r_mae_phys)

    np.savez_compressed(
        out_path,
        tau=tau,
        params=params,
        R_core=r_core,
        is_stripped=is_stripped,
        t_strip=t_strip,
        X_init=x_init,
        X_end=x_end,
        R_init=r_init,
        R_end=r_end,
        valid_x=valid_x,
        valid_r=valid_r,
        X_weights=x_w,
        X_a=x_a,
        X_b=x_b,
        X_mae_re=x_mae_re,
        X_mae_dex=x_mae_dex,
        R_weights=r_w,
        R_a=r_a,
        R_b=r_b,
        R_mae_re=r_mae_re,
        R_mae_phys=r_mae_phys,
        n_components=np.int32(k),
        r_scale=np.str_(args.r_scale),
        source_file=np.str_(in_path.name),
    )
    print(f"\nSaved optimal {k}K parameters to {out_path} in {time() - t0:.1f}s.")


if __name__ == "__main__":
    main()