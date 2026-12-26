from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

DATA_PATH = Path(__file__).with_name("NA_training_data_5D_logwarped.npz")
N_SAMPLE = 500


def kuma2(tau: np.ndarray, p: np.ndarray) -> np.ndarray:
    w, a1, b1, a2, b2 = p
    return w * ((1.0 - np.power(tau, a1)) ** b1) + (1.0 - w) * ((1.0 - np.power(tau, a2)) ** b2)


def fit_kuma2(tau: np.ndarray, y: np.ndarray) -> np.ndarray:
    res = least_squares(
        lambda p: kuma2(tau, p) - y,
        x0=np.array([0.5, 0.4, 2.5, 4.0, 0.8]),
        bounds=([0.0, 0.01, 0.01, 0.01, 0.01], [1.0, 120.0, 120.0, 120.0, 120.0]),
    )
    return kuma2(tau, res.x)


with np.load(DATA_PATH) as d:
    tau = np.asarray(d["tau"], dtype=np.float64)
    is_str = np.asarray(d["is_stripped"], dtype=bool)
    X_w = np.asarray(d["X_warped"], dtype=np.float64)
    R_w = np.asarray(d["Rtr_warped"], dtype=np.float64)

dx = np.log10(X_w[:, 0]) - np.log10(X_w[:, -1])
dr = R_w[:, 0] - R_w[:, -1]
valid = np.all(np.isfinite(R_w), axis=1) & (dx > 1e-4) & (dr > 1e-4)

rng = np.random.default_rng(42)
pick = rng.choice(np.flatnonzero(valid & is_str), size=N_SAMPLE, replace=False)
R_sub = R_w[pick]

# 1. Check the final-step bare-core snap size R[:, -2] - R[:, -1]
snap = R_sub[:, -2] - R_sub[:, -1]
print(f"Stripped final-step snap (R[-2] - R[-1]): med={np.median(snap):.3f} Re | p90={np.quantile(snap, 0.90):.3f} | p99={np.quantile(snap, 0.99):.3f}")
print(f"Stripped R_init (R[0])                  : med={np.median(R_sub[:, 0]):.2f} Re | p90={np.quantile(R_sub[:, 0], 0.90):.2f} | p99={np.quantile(R_sub[:, 0], 0.99):.2f}")

# 2. Compare linear-R rescaling vs log-R rescaling (and check interior tau[:-1] excluding the final snap)
r_lin = (R_sub - R_sub[:, -1:]) / (R_sub[:, :1] - R_sub[:, -1:])
logR = np.log(R_sub)
r_log = (logR - logR[:, -1:]) / (logR[:, :1] - logR[:, -1:])

pred_lin = np.array([fit_kuma2(tau, row) for row in r_lin])
R_pred_lin = R_sub[:, -1:] + pred_lin * (R_sub[:, :1] - R_sub[:, -1:])

pred_log = np.array([fit_kuma2(tau, row) for row in r_log])
R_pred_log = np.exp(logR[:, -1:] + pred_log * (logR[:, :1] - logR[:, -1:]))

for name, Rp in (("kuma2 linear-R", R_pred_lin), ("kuma2 log-R   ", R_pred_log)):
    abs_all = np.abs(Rp - R_sub)
    rel_all = abs_all / R_sub
    abs_int = np.abs(Rp[:, :-2] - R_sub[:, :-2])
    rel_int = abs_int / R_sub[:, :-2]
    print(
        f"  {name} | all tau: MAE={abs_all.mean():.4f} Re, p99={np.quantile(abs_all, 0.99):.4f} Re, rel p99={100*np.quantile(rel_all, 0.99):.2f}% "
        f"| excl last 2 steps: p99={np.quantile(abs_int, 0.99):.4f} Re, rel p99={100*np.quantile(rel_int, 0.99):.2f}%"
    )