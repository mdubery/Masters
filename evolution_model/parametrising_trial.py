from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

DATA_PATH = Path(__file__).with_name("NA_training_data_5D_logwarped.npz")
N_SAMPLE = 5000  # per branch; fast (~15-30s total)
KNOT_TAU = np.array([0.0, 0.08, 0.25, 0.50, 0.75, 0.92, 1.0])


def kumaraswamy_1(tau: np.ndarray, p: np.ndarray) -> np.ndarray:
    a, b = p
    return (1.0 - np.power(tau, a)) ** b


def kumaraswamy_2(tau: np.ndarray, p: np.ndarray) -> np.ndarray:
    w, a1, b1, a2, b2 = p
    return w * ((1.0 - np.power(tau, a1)) ** b1) + (1.0 - w) * ((1.0 - np.power(tau, a2)) ** b2)


def fit_curve(tau: np.ndarray, y: np.ndarray, model: str) -> np.ndarray:
    if model == "kuma1":
        res = least_squares(
            lambda p: kumaraswamy_1(tau, p) - y,
            x0=np.array([1.0, 1.0]),
            bounds=([0.05, 0.05], [40.0, 40.0]),
        )
        return kumaraswamy_1(tau, res.x)

    if model == "kuma2":
        # Seed component 1 for early drop, component 2 for late plunge
        res = least_squares(
            lambda p: kumaraswamy_2(tau, p) - y,
            x0=np.array([0.5, 0.5, 2.0, 3.0, 0.8]),
            bounds=([0.0, 0.05, 0.05, 0.05, 0.05], [1.0, 40.0, 40.0, 40.0, 40.0]),
        )
        return kumaraswamy_2(tau, res.x)

    if model == "pchip5":
        # 5 interior knots (exact sample values at KNOT_TAU, forced monotone)
        y_knots = np.interp(KNOT_TAU, tau, y)
        y_knots = np.minimum.accumulate(np.clip(y_knots, 0.0, 1.0))
        y_knots[0], y_knots[-1] = 1.0, 0.0
        return PchipInterpolator(KNOT_TAU, y_knots)(tau)

    raise ValueError(model)


def main() -> None:
    with np.load(DATA_PATH) as d:
        tau = np.asarray(d["tau"], dtype=np.float64)
        is_str = np.asarray(d["is_stripped"], dtype=bool)
        X_w = np.asarray(d["X_warped"], dtype=np.float64)
        R_w = np.asarray(d["Rtr_warped"], dtype=np.float64)

    log10_x = np.log10(X_w)
    dx = log10_x[:, 0] - log10_x[:, -1]
    dr = R_w[:, 0] - R_w[:, -1]
    valid = np.all(np.isfinite(log10_x), axis=1) & (dx > 1e-4) & (np.abs(dr) > 1e-4)

    # Check if R_re is strictly monotonic in [0, 1] on clean tracks
    r_re_all = (R_w[valid] - R_w[valid, -1:]) / dr[valid, None]
    r_out = np.mean((r_re_all.min(axis=1) < -1e-3) | (r_re_all.max(axis=1) > 1.001))
    print(f"Valid tracks: {int(valid.sum()):,} | R_re non-monotonic / outside [0,1]: {100*r_out:.2f}%")

    rng = np.random.default_rng(42)
    for label, mask in (("Stripped", valid & is_str), ("Retained", valid & ~is_str)):
        pool = np.flatnonzero(mask)
        pick = rng.choice(pool, size=min(N_SAMPLE, pool.size), replace=False)

        x_re = np.clip((log10_x[pick] - log10_x[pick, -1:]) / dx[pick, None], 0.0, 1.0)
        r_re = (R_w[pick] - R_w[pick, -1:]) / dr[pick, None]

        print(f"\n=== {label} representation floor (n={len(pick)}) ===")
        for m in ("kuma1", "kuma2", "pchip5"):
            xp = np.array([fit_curve(tau, row, m) for row in x_re])
            rp = np.array([fit_curve(tau, row, m) for row in np.clip(r_re, 0.0, 1.0)])

            logx_err = np.abs((log10_x[pick, -1:] + xp * dx[pick, None]) - log10_x[pick])
            r_err = np.abs((R_w[pick, -1:] + rp * dr[pick, None]) - R_w[pick])
            print(
                f"  {m:<7s} | X_re MAE={np.mean(np.abs(xp - x_re)):.4f} "
                f"| |d log10 X| MAE={logx_err.mean():.4f} p99={np.quantile(logx_err, 0.99):.4f} dex "
                f"| |d R_tr| MAE={r_err.mean():.4f} p99={np.quantile(r_err, 0.99):.4f} Re"
            )


if __name__ == "__main__":
    main()