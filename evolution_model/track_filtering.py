from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

DATA_PATH = Path(__file__).with_name("training_data_5D_logwarped.npz")
AUDIT_PLOT_PATH = Path(__file__).with_name("track_filter_audit.png")
DIAG_AUDIT_PLOT_PATH = Path(__file__).with_name("track_filter_diag_audit.png")
PARAM_PLOT_PATH = Path(__file__).with_name("track_filter_params.png")
PARAM_NAMES = ("Period", "M_star", "M_core", "rho", "X_int")
SHOW_PLOTS = False

with np.load(DATA_PATH) as data:
    tau = np.asarray(data["tau"], dtype=np.float64)
    X_raw = np.asarray(data["X_warped"])  # linear X; inspect before log10
    is_stripped = np.asarray(data["is_stripped"], dtype=bool).ravel()
    parameters = np.asarray(data["params"], dtype=np.float64)

# Safe log10 transform: non-positive/non-finite entries stay NaN (no warnings)
out_dtype = np.float64 if X_raw.dtype == np.float64 else np.float32
pos_mask = np.isfinite(X_raw) & (X_raw > 0.0)
X_warped = np.full(X_raw.shape, np.nan, dtype=out_dtype)
np.log10(X_raw, out=X_warped, where=pos_mask)


@dataclass(frozen=True)
class WarpedFilterConfig:
    """Thresholds for filtering log-warped (tau, log10 X) tracks.

    Tune these after inspecting the printed quantile table and audit plots.
    """

    # Parameter column format
    params_are_linear_px: bool = True  # True if params[:, 4] is linear X_int

    # Domain & retention floor
    x_max: float = 1.0 + 1e-6          # max valid linear envelope fraction
    strip_log10: float = -3.0          # nominal retention/stripping cutoff (1e-3)
    floor_tol: float = 1e-3            # slack for retained minimum diagnostic
    strip_end_tol: float = 0.05        # max dex above strip_log10 at stripped end
    check_min_logx: float = -3.5       # ignore tiny jitter strictly below this floor

    # Envelope regrowth (d log10 X > 0) and resurrection
    max_dlog_up: float = 0.005         # single-step jump upward (~1.16%)
    max_cum_dlog_up: float = 0.015     # cumulative upward drift (~3.5%)
    resurrect_dex: float = 0.05        # rebound above strip_log10 after hitting floor

    # Step 0->1 steepness (isolated from interior checks)
    ignore_initial_steps: int = 1      # skip first k steps for interior drop/kink
    max_step0_drop: float = 0.50       # diagnostic threshold on tau[0] -> tau[1]

    # Sharp interior drops, localized kinks, and sawtooth ringing
    max_dlog_drop: float = 0.50        # single-step interior plunge (dex)
    max_dlog_kink: float = 0.25        # max |delta(dlogX)| interior change (dex)
    stripped_tail_ignore: int = 3      # skip final k steps of stripped tracks
    flip_noise_dex: float = 5e-4       # ignore sign flips smaller than ~0.12%
    max_sign_flips: int = 4            # minimum sign reversals to flag ringing

    # Optional / diagnostic-only toggles (flip True only after inspecting audit plots)
    init_log_tol: float = 0.05         # |log10 X[:, 0] - log10(X_int)| tolerance (dex)
    drop_init_mismatch: bool = False   # enable only if tau[0] is strictly t0
    drop_label_mismatch: bool = False  # enable only if solver uses strip_log10 strictly
    drop_step0_jump: bool = False      # enable only if step 0->1 cliff is a solver bug
    drop_zero_tail_stripped: bool = False
    drop_exact_flat: bool = False
    flat_span_tol: float = 1e-12

    chunk_size: int = 50_000


# Maps flag -> (metric_name | None, worse_direction)
FLAG_META: dict[str, tuple[str | None, str]] = {
    "bad_tau": (None, "high"),
    "has_nan": (None, "high"),
    "has_inf": (None, "high"),
    "neg_x": (None, "high"),
    "x_gt_max": ("max_x_raw", "high"),
    "zero_interior": (None, "high"),
    "zero_tail_stripped": (None, "high"),
    "init_mismatch": ("init_diff", "high"),
    "retained_below_floor": ("min_logx", "low"),
    "stripped_above_floor": ("end_logx", "high"),
    "zombie_resurrection": ("max_dlog_up", "high"),
    "regrowth_spike": ("max_dlog_up", "high"),
    "regrowth_cum": ("cum_dlog_up", "high"),
    "step0_jump": ("step0_drop", "high"),
    "drop_jump": ("max_dlog_drop", "high"),
    "kink_spike": ("max_dlog_kink", "high"),
    "ringing_flips": ("n_flips", "high"),
    "exact_flat": ("span_logx", "low"),
}


def inspect_raw_dataset(
    tau_arr: NDArray[np.float64],
    raw_x: NDArray[np.floating],
    log_x: NDArray[np.floating],
    stripped: NDArray[np.bool_],
    params: NDArray[np.float64],
    cfg: WarpedFilterConfig,
    param_names: tuple[str, ...] = PARAM_NAMES,
) -> None:
    """Print shape, tau spacing, parameter ranges, corruption, and endpoints."""
    n, t = raw_x.shape
    print("================ RAW DATASET OVERVIEW ================")
    print(
        f"Tracks: {n:,} | steps: {t} | "
        f"stripped: {int(stripped.sum()):,} ({100.0 * stripped.mean():.2f}%) | "
        f"retained: {int((~stripped).sum()):,} ({100.0 * (~stripped).mean():.2f}%)"
    )
    print(f"X_raw dtype: {raw_x.dtype} | params shape: {params.shape} | tau shape: {tau_arr.shape}")

    if tau_arr.ndim == 1:
        dt = np.diff(tau_arr)
        is_inc = bool(np.all(np.isfinite(tau_arr)) and np.all(dt > 0.0))
        ratio = float(np.ptp(dt) / np.median(dt)) if dt.size else 0.0
        print(
            f"tau[0]={tau_arr[0]:.5g}, tau[-1]={tau_arr[-1]:.5g}, "
            f"strictly_inc={is_inc}, dt_rel_spread={ratio:.4g}"
        )
        print(f"tau[:6]={np.round(tau_arr[:6], 6)} | tau[-4:]={np.round(tau_arr[-4:], 6)}")
    else:
        print(f"tau min={np.nanmin(tau_arr):.5g}, max={np.nanmax(tau_arr):.5g} (per-track 2D)")

    if params.ndim == 2:
        names = (
            param_names
            if params.shape[1] == len(param_names)
            else tuple(f"p{j}" for j in range(params.shape[1]))
        )
        parts = [
            f"{names[j]}:[{np.nanmin(params[:, j]):.4g}, {np.nanmax(params[:, j]):.4g}]"
            for j in range(len(names))
        ]
        print("Param ranges: " + " | ".join(parts))

    nan_mask = np.isnan(raw_x)
    n_rows_nan = int(np.any(nan_mask, axis=1).sum())
    non_nan_seen_from_end = np.cumsum(~nan_mask[:, ::-1], axis=1)[:, ::-1] > 0
    n_rows_nan_interior = int(np.any(nan_mask & non_nan_seen_from_end, axis=1).sum())
    print(
        f"Rows with NaN: {n_rows_nan:,} (interior NaN: {n_rows_nan_interior:,}, "
        f"trailing-only: {n_rows_nan - n_rows_nan_interior:,})"
    )
    print(
        f"Rows with inf: {int(np.any(np.isinf(raw_x), axis=1).sum()):,} | "
        f"< 0: {int(np.any(raw_x < 0.0, axis=1).sum()):,} | "
        f"== 0: {int(np.any(raw_x == 0.0, axis=1).sum()):,} | "
        f"> 1: {int(np.any(raw_x > 1.0, axis=1).sum()):,}"
    )

    for label, m in (("Retained", ~stripped), ("Stripped", stripped)):
        start_v = log_x[m, 0]
        end_v = log_x[m, -1]
        start_v = start_v[np.isfinite(start_v)]
        end_v = end_v[np.isfinite(end_v)]
        if start_v.size:
            qs = np.quantile(start_v, [0.0, 0.01, 0.5, 1.0])
            print(
                f"{label:<8} log10 X[:,  0] [min, p01, p50, max] = "
                f"[{qs[0]:+.4f}, {qs[1]:+.4f}, {qs[2]:+.4f}, {qs[3]:+.4f}]"
            )
        if end_v.size:
            qe = np.quantile(end_v, [0.0, 0.01, 0.5, 0.99, 1.0])
            print(
                f"{label:<8} log10 X[:, -1] [min, p01, p50, p99, max] = "
                f"[{qe[0]:+.4f}, {qe[1]:+.4f}, {qe[2]:+.4f}, {qe[3]:+.4f}, {qe[4]:+.4f}]"
            )

    if params.ndim == 2 and params.shape[1] >= 5:
        x_int_col = params[:, 4]
        if cfg.params_are_linear_px:
            expected_logx0 = np.full(n, np.nan, dtype=np.float64)
            pos_p = np.isfinite(x_int_col) & (x_int_col > 0.0)
            np.log10(x_int_col, out=expected_logx0, where=pos_p)
        else:
            expected_logx0 = x_int_col
        init_diff = np.abs(log_x[:, 0].astype(np.float64) - expected_logx0)
        init_diff = init_diff[np.isfinite(init_diff)]
        if init_diff.size:
            qi = np.quantile(init_diff, [0.5, 0.95, 0.99, 1.0])
            print(
                f"|log10 X[:, 0] - log10(X_int)| [p50, p95, p99, max] = "
                f"[{qi[0]:.5f}, {qi[1]:.5f}, {qi[2]:.5f}, {qi[3]:.5f}] dex"
            )


def filter_warped_tracks(
    tau_arr: NDArray[np.float64],
    raw_x: NDArray[np.floating],
    log_x: NDArray[np.floating],
    stripped: NDArray[np.bool_],
    params: NDArray[np.float64],
    cfg: WarpedFilterConfig = WarpedFilterConfig(),
) -> tuple[NDArray[np.bool_], dict[str, NDArray[np.bool_]], dict[str, NDArray[np.float64]], set[str]]:
    """Run vectorized diagnostics & filtering over (N, T) log-warped tracks."""
    if raw_x.ndim != 2:
        raise ValueError(f"Expected 2D X_warped (N, T), got shape {raw_x.shape}.")
    n, t = raw_x.shape
    if t < 3:
        raise ValueError(f"Expected at least 3 time steps, got {t}.")
    if stripped.shape != (n,):
        raise ValueError(f"is_stripped shape {stripped.shape} does not match N={n}.")

    shared_tau = tau_arr.ndim == 1
    if shared_tau:
        if tau_arr.shape != (t,):
            raise ValueError(f"1D tau shape {tau_arr.shape} does not match T={t}.")
        dt_1d = np.diff(tau_arr)
        if not (np.all(np.isfinite(tau_arr)) and np.all(dt_1d > 0.0)):
            raise ValueError("Shared 1D tau grid must be finite and strictly increasing.")
        tau_non_uniform = float(np.ptp(dt_1d) / np.median(dt_1d)) > 1e-2
        tau_step_scale = float(np.median(dt_1d))
    elif tau_arr.shape != (n, t):
        raise ValueError(f"2D tau shape {tau_arr.shape} does not match X_warped {(n, t)}.")
    else:
        tau_non_uniform = True
        tau_step_scale = float(np.nanmedian(np.diff(tau_arr, axis=1)))

    reasons = {name: np.zeros(n, dtype=bool) for name in FLAG_META}
    metrics = {
        "max_x_raw": np.full(n, np.nan, dtype=np.float64),
        "min_logx": np.full(n, np.nan, dtype=np.float64),
        "end_logx": np.full(n, np.nan, dtype=np.float64),
        "init_diff": np.full(n, np.nan, dtype=np.float64),
        "span_logx": np.full(n, np.nan, dtype=np.float64),
        "max_dlog_up": np.zeros(n, dtype=np.float64),
        "cum_dlog_up": np.zeros(n, dtype=np.float64),
        "step0_drop": np.zeros(n, dtype=np.float64),
        "max_dlog_drop": np.zeros(n, dtype=np.float64),
        "max_dlog_kink": np.zeros(n, dtype=np.float64),
        "n_flips": np.zeros(n, dtype=np.float64),
    }

    has_param_xint = params.ndim == 2 and params.shape[1] >= 5
    init_skip = max(0, cfg.ignore_initial_steps)
    tail_skip = max(0, cfg.stripped_tail_ignore)

    for start in range(0, n, cfg.chunk_size):
        end = min(start + cfg.chunk_size, n)
        b = end - start
        raw_c = np.asarray(raw_x[start:end], dtype=np.float64)
        log_c = np.asarray(log_x[start:end], dtype=np.float64)
        s_c = stripped[start:end]

        if not shared_tau:
            tau_c = tau_arr[start:end]
            dt_c = np.diff(tau_c, axis=1)
            reasons["bad_tau"][start:end] = (
                ~np.all(np.isfinite(tau_c), axis=1) | np.any(dt_c <= 0.0, axis=1)
            )
        else:
            dt_c = dt_1d[None, :]

        # Domain checks on linear X_raw
        reasons["has_nan"][start:end] = np.any(np.isnan(raw_c), axis=1)
        reasons["has_inf"][start:end] = np.any(np.isinf(raw_c), axis=1)
        reasons["neg_x"][start:end] = np.any(raw_c < 0.0, axis=1)
        max_raw = np.max(np.where(np.isfinite(raw_c), raw_c, -np.inf), axis=1)
        metrics["max_x_raw"][start:end] = np.where(np.isfinite(max_raw), max_raw, np.nan)
        reasons["x_gt_max"][start:end] = np.isfinite(max_raw) & (max_raw > cfg.x_max)

        is_zero = raw_c == 0.0
        zero_interior = np.any(is_zero[:, :-1], axis=1) | (~s_c & is_zero[:, -1])
        zero_tail_s = s_c & is_zero[:, -1] & ~np.any(is_zero[:, :-1], axis=1)
        reasons["zero_interior"][start:end] = zero_interior
        reasons["zero_tail_stripped"][start:end] = zero_tail_s

        # Endpoints, min/span, and label consistency
        finite_c = np.isfinite(log_c)
        end_v = log_c[:, -1]
        metrics["end_logx"][start:end] = end_v

        min_logx = np.min(np.where(finite_c, log_c, np.inf), axis=1)
        max_logx = np.max(np.where(finite_c, log_c, -np.inf), axis=1)
        min_clean = np.where(np.isfinite(min_logx), min_logx, np.nan)
        metrics["min_logx"][start:end] = min_clean

        span_v = np.where(np.isfinite(min_logx) & np.isfinite(max_logx), max_logx - min_logx, np.nan)
        metrics["span_logx"][start:end] = span_v
        reasons["exact_flat"][start:end] = (~s_c) & np.isfinite(span_v) & (span_v <= cfg.flat_span_tol)

        reasons["retained_below_floor"][start:end] = (
            (~s_c) & np.isfinite(min_clean) & (min_clean <= cfg.strip_log10 - cfg.floor_tol)
        )
        reasons["stripped_above_floor"][start:end] = (
            s_c & np.isfinite(end_v) & (end_v > cfg.strip_log10 + cfg.strip_end_tol)
        )

        # Initial X consistency (comparing in log10 dex)
        if has_param_xint:
            x_int_col = params[start:end, 4]
            if cfg.params_are_linear_px:
                expected_logx0 = np.full(b, np.nan, dtype=np.float64)
                pos_p = np.isfinite(x_int_col) & (x_int_col > 0.0)
                np.log10(x_int_col, out=expected_logx0, where=pos_p)
            else:
                expected_logx0 = x_int_col
            init_diff = np.abs(log_c[:, 0] - expected_logx0)
            metrics["init_diff"][start:end] = init_diff
            reasons["init_mismatch"][start:end] = (
                np.isfinite(init_diff) & (init_diff > cfg.init_log_tol)
            )

        # Zombie resurrection: drops <= strip_log10, later rebounds > strip_log10 + resurrect_dex
        below = finite_c & (log_c <= cfg.strip_log10)
        seen_below = np.maximum.accumulate(below, axis=1)
        rebound = finite_c & (log_c > cfg.strip_log10 + cfg.resurrect_dex)
        reasons["zombie_resurrection"][start:end] = np.any(seen_below[:, :-1] & rebound[:, 1:], axis=1)

        # First differences in log10(X)
        both_finite = finite_c[:, :-1] & finite_c[:, 1:]
        dlog = np.zeros((b, t - 1), dtype=np.float64)
        np.subtract(log_c[:, 1:], log_c[:, :-1], out=dlog, where=both_finite)

        above = finite_c & (log_c >= cfg.check_min_logx)
        valid_step = above[:, :-1] & above[:, 1:]
        # Catch upward jumps landing >= check_min_logx even if starting below it
        up_valid = both_finite & (log_c[:, 1:] >= cfg.check_min_logx)

        pos_dlog = np.maximum(np.where(up_valid, dlog, 0.0), 0.0)
        row_max_up = pos_dlog.max(axis=1)
        row_cum_up = pos_dlog.sum(axis=1)
        metrics["max_dlog_up"][start:end] = row_max_up
        metrics["cum_dlog_up"][start:end] = row_cum_up
        reasons["regrowth_spike"][start:end] = row_max_up > cfg.max_dlog_up
        reasons["regrowth_cum"][start:end] = row_cum_up > cfg.max_cum_dlog_up

        # Step 0->1 steepness (isolated so early-time resolution doesn't trigger interior flags)
        step0_valid = both_finite[:, 0] & (log_c[:, 0] >= cfg.check_min_logx)
        row_step0_drop = np.where(step0_valid, np.maximum(-dlog[:, 0], 0.0), 0.0)
        metrics["step0_drop"][start:end] = row_step0_drop
        reasons["step0_jump"][start:end] = row_step0_drop > cfg.max_step0_drop

        # Interior single-step drop (catches cliffs starting >= check_min_logx even if diving below)
        drop_valid = both_finite & (log_c[:, :-1] >= cfg.check_min_logx)
        if init_skip > 0:
            drop_valid[:, : min(init_skip, t - 1)] = False
        if tail_skip > 0 and (t - 1) > init_skip + tail_skip:
            drop_valid[s_c, -tail_skip:] = False

        row_max_drop = np.maximum(np.where(drop_valid, -dlog, 0.0), 0.0).max(axis=1)
        metrics["max_dlog_drop"][start:end] = row_max_drop
        reasons["drop_jump"][start:end] = row_max_drop > cfg.max_dlog_drop

        # Interior kink: step-to-step change in dlogX (scaled by median dt if non-uniform)
        kink_valid = valid_step[:, :-1] & valid_step[:, 1:]
        if init_skip > 0:
            kink_valid[:, : min(init_skip, t - 2)] = False
        if tail_skip > 0 and (t - 2) > init_skip + tail_skip:
            kink_valid[s_c, -tail_skip:] = False

        if tau_non_uniform:
            safe_dt = np.where(np.isfinite(dt_c) & (dt_c > 0.0), dt_c, 1.0)
            slope = dlog / safe_dt
            kink_mat = np.abs(np.diff(slope, axis=1)) * tau_step_scale
        else:
            kink_mat = np.abs(np.diff(dlog, axis=1))

        row_max_kink = np.where(kink_valid, kink_mat, 0.0).max(axis=1)
        metrics["max_dlog_kink"][start:end] = row_max_kink
        reasons["kink_spike"][start:end] = row_max_kink > cfg.max_dlog_kink

        # Ringing: exact sign reversals (only loop over tracks with both + and - moves)
        flip_valid = up_valid | valid_step
        has_pos = np.any(flip_valid & (dlog > cfg.flip_noise_dex), axis=1)
        has_neg = np.any(flip_valid & (dlog < -cfg.flip_noise_dex), axis=1)
        for local_i in np.flatnonzero(has_pos & has_neg):
            active = dlog[local_i][flip_valid[local_i] & (np.abs(dlog[local_i]) > cfg.flip_noise_dex)]
            if active.size >= 2:
                signs = np.sign(active)
                n_flips = int(np.sum((signs[1:] * signs[:-1]) < 0.0))
                metrics["n_flips"][start + local_i] = n_flips
                if n_flips >= cfg.max_sign_flips:
                    reasons["ringing_flips"][start + local_i] = True

    active_flags: set[str] = set(FLAG_META.keys())
    if not cfg.drop_init_mismatch:
        active_flags.discard("init_mismatch")
    if not cfg.drop_label_mismatch:
        active_flags.discard("retained_below_floor")
        active_flags.discard("stripped_above_floor")
    if not cfg.drop_step0_jump:
        active_flags.discard("step0_jump")
    if not cfg.drop_zero_tail_stripped:
        active_flags.discard("zero_tail_stripped")
    if not cfg.drop_exact_flat:
        active_flags.discard("exact_flat")

    drop_mask = np.zeros(n, dtype=bool)
    for name in active_flags:
        drop_mask |= reasons[name]

    keep_mask = ~drop_mask
    return keep_mask, reasons, metrics, active_flags


def print_filter_diagnostics(
    keep_mask: NDArray[np.bool_],
    reasons: dict[str, NDArray[np.bool_]],
    metrics: dict[str, NDArray[np.float64]],
    active_flags: set[str],
    stripped: NDArray[np.bool_],
    params: NDArray[np.float64],
    cfg: WarpedFilterConfig,
    param_names: tuple[str, ...] = PARAM_NAMES,
) -> None:
    """Print metric quantiles, drop counts (with exclusive counts), and 5D clustering."""
    n = keep_mask.size
    drop_mask = ~keep_mask
    names = (
        param_names
        if params.ndim == 2 and params.shape[1] == len(param_names)
        else tuple(f"p{j}" for j in range(params.shape[1]))
    )

    metric_checks: list[tuple[str, float, str]] = [
        ("max_dlog_up", cfg.max_dlog_up, "high"),
        ("cum_dlog_up", cfg.max_cum_dlog_up, "high"),
        ("step0_drop", cfg.max_step0_drop, "high"),
        ("max_dlog_drop", cfg.max_dlog_drop, "high"),
        ("max_dlog_kink", cfg.max_dlog_kink, "high"),
        ("n_flips", float(cfg.max_sign_flips), "high"),
        ("init_diff", cfg.init_log_tol, "high"),
        ("min_logx", cfg.strip_log10 - cfg.floor_tol, "low"),
    ]

    print("\n================ METRIC QUANTILES (CALIBRATE THRESHOLDS) ================")
    for m_name, thresh, direction in metric_checks:
        for grp, gm in (("Ret", ~stripped), ("Str", stripped)):
            vals = metrics[m_name][gm]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            if direction == "low":
                q = np.quantile(vals, [0.0, 0.001, 0.01, 0.05, 0.50])
                pct_hit = 100.0 * float((vals <= thresh).mean())
                print(
                    f"  {m_name:<14s} [{grp}] | thr={thresh:<7g} ({pct_hit:5.2f}%) | "
                    f"min={q[0]:.4g} p0.1={q[1]:.4g} p01={q[2]:.4g} p05={q[3]:.4g} p50={q[4]:.4g}"
                )
            else:
                q = np.quantile(vals, [0.50, 0.95, 0.99, 0.999, 1.0])
                pct_hit = 100.0 * float((vals > thresh).mean())
                print(
                    f"  {m_name:<14s} [{grp}] | thr={thresh:<7g} ({pct_hit:5.2f}%) | "
                    f"p50={q[0]:.4g} p95={q[1]:.4g} p99={q[2]:.4g} p99.9={q[3]:.4g} max={q[4]:.4g}"
                )

    print("\n================ FILTER SUMMARY ================")
    n_drop = int(drop_mask.sum())
    print(
        f"Kept: {int(keep_mask.sum()):,} / {n:,} | Dropped: {n_drop:,} ({100.0 * n_drop / n:.2f}%) "
        f"[Ret dropped: {int((drop_mask & ~stripped).sum()):,}, "
        f"Str dropped: {int((drop_mask & stripped).sum()):,}]"
    )

    n_active_hits = np.zeros(n, dtype=np.int32)
    for flag in active_flags:
        n_active_hits += reasons[flag]

    print(f"  {'flag':<22s} {'mode':<6s} {'total':>8s} {'%':>6s} {'ret':>8s} {'str':>8s} {'excl':>8s}")
    ordered = sorted(reasons.items(), key=lambda kv: int(kv[1].sum()), reverse=True)
    for flag, fm in ordered:
        cnt = int(fm.sum())
        if cnt == 0:
            continue
        mode = "DROP" if flag in active_flags else "DIAG"
        excl = int((fm & (n_active_hits == 1)).sum()) if flag in active_flags else 0
        print(
            f"  {flag:<22s} {mode:<6s} {cnt:>8,} {100.0 * cnt / n:5.2f}% "
            f"{int((fm & ~stripped).sum()):>8,} {int((fm & stripped).sum()):>8,} {excl:>8,}"
        )

    if n_drop > 0 and params.ndim == 2:
        print("\n================ 5D PARAMETER-SPACE CHECK (DROPPED) ================")
        print("  Kept vs Dropped [p10, p50, p90]:")
        for j, pname in enumerate(names):
            pk = np.quantile(params[keep_mask, j], [0.1, 0.5, 0.9])
            pd = np.quantile(params[drop_mask, j], [0.1, 0.5, 0.9])
            print(
                f"    {pname:<11s} | kept [{pk[0]:+7.3f}, {pk[1]:+7.3f}, {pk[2]:+7.3f}] "
                f"| drop [{pd[0]:+7.3f}, {pd[1]:+7.3f}, {pd[2]:+7.3f}]"
            )

        print("\n  Drop rate across quantile bins per parameter:")
        for j, pname in enumerate(names):
            edges = np.unique(np.quantile(params[:, j], [0.0, 0.25, 0.50, 0.75, 1.0]))
            parts = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                bm = (params[:, j] >= lo) & (params[:, j] <= hi if hi == edges[-1] else params[:, j] < hi)
                if bm.any():
                    parts.append(f"[{lo:+.2f},{hi:+.2f}]: {100.0 * drop_mask[bm].mean():4.1f}%")
            print(f"    {pname:<11s} | " + " | ".join(parts))

    if params.ndim == 2:
        print("\n  Top 3 worst examples per triggered flag:")
        for flag, fm in ordered:
            if not fm.any():
                continue
            mode = "DROP" if flag in active_flags else "DIAG"
            idx_pool = np.flatnonzero(fm)
            m_name, direction = FLAG_META[flag]
            if m_name is not None:
                vals = metrics[m_name][idx_pool]
                if direction == "low":
                    order = np.argsort(np.where(np.isfinite(vals), vals, np.inf))
                else:
                    order = np.argsort(np.where(np.isfinite(vals), vals, -np.inf))[::-1]
                top_idx = idx_pool[order[:3]]
            else:
                top_idx = idx_pool[:3]
            print(f"  [{mode}] {flag} (n={idx_pool.size:,}):")
            for idx in top_idx:
                mv = f"{m_name}={metrics[m_name][idx]:.4g}" if m_name is not None else "structural"
                p_str = " ".join(f"{names[j]}={params[idx, j]:.3g}" for j in range(len(names)))
                print(f"    idx={idx:<7d} stripped={int(stripped[idx])} {mv:<22s} | {p_str}")


def _draw_track_panel(
    ax: plt.Axes,
    tau_arr: NDArray[np.float64],
    log_x: NDArray[np.floating],
    pick_bad: NDArray[np.intp],
    pick_kept: NDArray[np.intp],
    *,
    title: str,
    bad_label: str,
    kept_label: str,
    zoom_steps: int | None = None,
) -> None:
    """Draw flagged tracks (red) against borderline non-flagged tracks (blue)."""
    sl = slice(None, zoom_steps)
    marker = "o" if zoom_steps is not None else None
    ms = 2.5 if zoom_steps is not None else None

    for k, idx in enumerate(pick_kept):
        tv = (tau_arr if tau_arr.ndim == 1 else tau_arr[idx])[sl]
        ax.plot(
            tv,
            log_x[idx][sl],
            color="tab:blue",
            alpha=0.45,
            lw=1.1,
            marker=marker,
            ms=ms,
            label=kept_label if k == 0 else None,
        )

    for k, idx in enumerate(pick_bad):
        tv = (tau_arr if tau_arr.ndim == 1 else tau_arr[idx])[sl]
        ax.plot(
            tv,
            log_x[idx][sl],
            color="tab:red",
            alpha=0.75,
            lw=1.2,
            marker=marker,
            ms=ms,
            label=bad_label if k == 0 else None,
        )

    ax.axhline(-3.0, color="0.4", ls="--", lw=0.8)
    ax.set_ylim(-4.2, 0.05)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("tau")
    ax.set_ylabel("log10 X")
    ax.legend(fontsize=8, loc="lower left")


def plot_filter_audit(
    tau_arr: NDArray[np.float64],
    log_x: NDArray[np.floating],
    keep_mask: NDArray[np.bool_],
    reasons: dict[str, NDArray[np.bool_]],
    metrics: dict[str, NDArray[np.float64]],
    stripped: NDArray[np.bool_],
    target_flags: set[str],
    active_flags: set[str],
    out_path: Path,
    *,
    label_tag: str = "DROP",
    n_samples: int = 8,
    max_panels: int = 6,
    zoom_first_n: int = 12,
    show: bool = False,
) -> None:
    """Plot flagged tracks (red) vs worst borderline reference tracks (blue)."""
    triggered = [
        (flag, reasons[flag])
        for flag in sorted(target_flags, key=lambda f: int(reasons[f].sum()), reverse=True)
        if reasons[flag].any()
    ][:max_panels]

    if not triggered:
        print(f"No {label_tag} flags triggered; skipping {out_path.name}.")
        return

    # Add an extra zoomed marker panel next to step0_jump to inspect tau[0]->tau[1]
    panels: list[tuple[str, NDArray[np.bool_], int | None]] = []
    for flag, fm in triggered:
        panels.append((flag, fm, None))
        if flag == "step0_jump":
            panels.append((flag, fm, min(zoom_first_n, log_x.shape[1])))

    rng = np.random.default_rng(0)
    n_panels = len(panels)
    ncols = min(3, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows), squeeze=False)

    for ax, (flag, fm, zoom_n) in zip(axes.ravel(), panels):
        m_name, direction = FLAG_META[flag]
        bad_idx = np.flatnonzero(fm)
        n_worst = max(1, n_samples // 2)

        if m_name is not None and bad_idx.size > n_samples:
            vals = metrics[m_name][bad_idx]
            if direction == "low":
                order = np.argsort(np.where(np.isfinite(vals), vals, np.inf))
                worst = bad_idx[order[:n_worst]]
            else:
                order = np.argsort(np.where(np.isfinite(vals), vals, -np.inf))
                worst = bad_idx[order[-n_worst:]]
            rest = np.setdiff1d(bad_idx, worst)
            pick_bad = np.concatenate([worst, rng.choice(rest, size=n_samples - worst.size, replace=False)])
        elif bad_idx.size > n_samples:
            pick_bad = rng.choice(bad_idx, size=n_samples, replace=False)
        else:
            pick_bad = bad_idx

        # Compare against the right non-flagged subset (direction-aware!)
        if flag == "retained_below_floor":
            ref_mask = (~stripped) & (~fm)
            kept_label = "borderline retained"
        elif flag == "stripped_above_floor":
            ref_mask = stripped & (~fm)
            kept_label = "borderline stripped"
        elif flag in active_flags:
            ref_mask = keep_mask
            kept_label = "borderline kept"
        else:
            ref_mask = ~fm
            kept_label = "borderline non-flagged"

        pick_kept = np.empty(0, dtype=np.intp)
        if m_name is not None and ref_mask.any():
            ref_idx = np.flatnonzero(ref_mask)
            rvals = metrics[m_name][ref_idx]
            valid_r = ref_idx[np.isfinite(rvals)]
            if valid_r.size:
                rvals = metrics[m_name][valid_r]
                take = min(n_samples, valid_r.size)
                order_r = np.argsort(rvals)
                pick_kept = valid_r[order_r[:take]] if direction == "low" else valid_r[order_r[-take:]]

        mode = "DROP" if flag in active_flags else "DIAG"
        suffix = f" [first {zoom_n} steps]" if zoom_n is not None else ""
        _draw_track_panel(
            ax,
            tau_arr,
            log_x,
            pick_bad,
            pick_kept,
            title=f"[{mode}] {flag}{suffix} (n={bad_idx.size:,})",
            bad_label="flagged (dropped)" if flag in active_flags else "flagged (diag)",
            kept_label=kept_label,
            zoom_steps=zoom_n,
        )

    for ax in axes.ravel()[n_panels:]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved {label_tag} curve audit plot to {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_param_clustering(
    params: NDArray[np.float64],
    keep_mask: NDArray[np.bool_],
    reasons: dict[str, NDArray[np.bool_]],
    active_flags: set[str],
    out_path: Path = PARAM_PLOT_PATH,
    param_names: tuple[str, ...] = PARAM_NAMES,
    show: bool = False,
) -> None:
    """Overlay dropped tracks on kept background across key 2D projections."""
    drop_mask = ~keep_mask
    if not drop_mask.any() or params.ndim != 2 or params.shape[1] < 5:
        print("No active dropped tracks; skipping parameter clustering plot.")
        return

    rng = np.random.default_rng(0)
    kept_idx = np.flatnonzero(keep_mask)
    bg_idx = rng.choice(kept_idx, size=min(15_000, kept_idx.size), replace=False)

    drop_idx = np.flatnonzero(drop_mask)
    if drop_idx.size > 15_000:
        drop_idx = rng.choice(drop_idx, size=15_000, replace=False)

    primary_flags = [
        f
        for f in sorted(active_flags, key=lambda k: int(reasons[k].sum()), reverse=True)
        if reasons[f].any()
    ][:5]
    pairs = [(2, 4), (0, 1), (2, 3), (0, 2)]  # (M_core, X_int), (Period, M_star), (M_core, rho), (Period, M_core)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))

    for ax, (ix, iy) in zip(axes.ravel(), pairs):
        ax.scatter(params[bg_idx, ix], params[bg_idx, iy], s=2, c="0.82", alpha=0.4, rasterized=True)
        claimed = np.zeros(drop_idx.size, dtype=bool)
        for flag in primary_flags:
            sub = reasons[flag][drop_idx] & ~claimed
            if sub.any():
                ax.scatter(
                    params[drop_idx[sub], ix],
                    params[drop_idx[sub], iy],
                    s=5,
                    alpha=0.65,
                    label=flag,
                    rasterized=True,
                )
                claimed |= sub
        if (~claimed).any():
            ax.scatter(
                params[drop_idx[~claimed], ix],
                params[drop_idx[~claimed], iy],
                s=5,
                c="k",
                alpha=0.65,
                label="other",
                rasterized=True,
            )
        ax.set_xlabel(param_names[ix])
        ax.set_ylabel(param_names[iy])

    axes[0, 0].legend(fontsize=8, markerscale=2.5, loc="best")
    fig.suptitle(f"Dropped tracks in 5D space (total dropped={int(drop_mask.sum()):,})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved parameter clustering plot to {out_path}")
    if show:
        plt.show()
    plt.close(fig)


# --- Run filter & diagnostics ---
cfg = WarpedFilterConfig()
inspect_raw_dataset(tau, X_raw, X_warped, is_stripped, parameters, cfg=cfg)
keep_mask, reasons, metrics, active_flags = filter_warped_tracks(
    tau, X_raw, X_warped, is_stripped, parameters, cfg=cfg
)
print_filter_diagnostics(keep_mask, reasons, metrics, active_flags, is_stripped, parameters, cfg)

diag_flags = set(FLAG_META.keys()) - active_flags
plot_filter_audit(
    tau,
    X_warped,
    keep_mask,
    reasons,
    metrics,
    is_stripped,
    active_flags,
    active_flags,
    out_path=AUDIT_PLOT_PATH,
    label_tag="DROP",
    show=SHOW_PLOTS,
)
plot_filter_audit(
    tau,
    X_warped,
    keep_mask,
    reasons,
    metrics,
    is_stripped,
    diag_flags,
    active_flags,
    out_path=DIAG_AUDIT_PLOT_PATH,
    label_tag="DIAG",
    show=SHOW_PLOTS,
)
plot_param_clustering(parameters, keep_mask, reasons, active_flags, show=SHOW_PLOTS)

# Filtered views for downstream training (once thresholds look right)
X_warped_clean = X_warped[keep_mask]
is_stripped_clean = is_stripped[keep_mask]
parameters_clean = parameters[keep_mask]
tau_clean = tau if tau.ndim == 1 else tau[keep_mask]