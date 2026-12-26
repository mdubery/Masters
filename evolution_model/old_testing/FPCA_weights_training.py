from pathlib import Path

import constants as const
import filtering as fltr
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.polynomial import chebyshev as C
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

seed = 42
DATA_PATH = Path(__file__).with_name("training_data_5D_logwarped.npz")
OUTPUT_DIR = Path(__file__).parent
BUNDLE_PATH = OUTPUT_DIR / "FPCA_retained_cheb_emulator.joblib"


# 1) data


with np.load(DATA_PATH) as data:
    tau = data["tau"]
    X_warped = data["X_warped"]
    np.log10(X_warped, out=X_warped)
    is_stripped = data["is_stripped"]
    parameters = data["params"]

keep_mask = np.empty(len(is_stripped), dtype=bool)
filter_chunk_size = 25_000
for start in range(0, len(is_stripped), filter_chunk_size):
    stop = min(start + filter_chunk_size, len(is_stripped))
    keep_mask[start:stop] = fltr.filter_steep_cliff_tracks(
        tau,
        X_warped[start:stop],
        is_stripped[start:stop],
        verbose=False,
    )
print(
    f"Kept {keep_mask.sum():,} / {len(keep_mask):,} tracks after cliff filtering"
)

retained_mask = keep_mask & ~is_stripped
X_retained = fltr.calc_params(*parameters[retained_mask].T)
Y_retained = X_warped[retained_mask]

deg = const.N_cheb
u = 2 * tau - 1
V = C.chebvander(u, deg)
coeffs = C.chebfit(u, Y_retained.T, deg).T

in_cols = [
    "log10_Period",
    "Stellar_Mass",
    "M_core",
    "rho",
    "log10_X_int",
    "Core_Radius",
    "log_v_esc",
    "log_T_eq",
    "log_F_XUV",
    "log_Psi",
]
tgt_cols = [f"c{k}" for k in range(deg + 1)]
df = pd.DataFrame(np.hstack([X_retained, coeffs]), columns=in_cols + tgt_cols)
df.to_csv(OUTPUT_DIR / "retained_cheb_poc.csv", index=False)

print("Training data initialised")

idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.15, random_state=42)


scaler = StandardScaler()
X_tr = scaler.fit_transform(X_retained[idx_tr])
X_te = scaler.transform(X_retained[idx_te])
C_tr, C_te = coeffs[idx_tr], coeffs[idx_te]
Y_te = Y_retained[idx_te]

# --- 3. Fast smooth MLP PoC (no PyTorch boilerplate needed yet) ---
mlp = MLPRegressor(
    hidden_layer_sizes=(128, 128, 128),
    activation="tanh",
    learning_rate_init=1e-3,
    batch_size=256,
    max_iter=150,
    early_stopping=True,
    random_state=seed,
)
mlp.fit(X_tr, C_tr)
print("fitted mlp")
joblib.dump(
    {
        "model": mlp,
        "scaler": scaler,
        "tau": tau.copy(),
        "degree": deg,
        "feature_names": in_cols,
        "target": "log10_X",
        "training_population": "retained",
    },
    BUNDLE_PATH,
    compress=3,
)
print(f"Saved retained-track emulator to {BUNDLE_PATH}")

# --- 4. Reconstruct full curves and compare basis error vs. full MLP error ---
Y_basis = C_te @ V.T                  # best possible with deg=5 Chebyshev
predicted_coeffs = mlp.predict(X_te)
Y_pred = predicted_coeffs @ V.T       # end-to-end MLP reconstruction

for label, Y_hat in [
    (f"Chebyshev floor (deg={const.N_cheb})", Y_basis),
    ("MLP + Chebyshev (test)", Y_pred),
]:
    err = np.abs(Y_te - Y_hat)
    max_per_track = err.max(axis=1)
    print(
        f"{label:26s} | RMSE={np.sqrt(np.mean(err**2)):.4f} dex | "
        f"med max={np.median(max_per_track):.4f} | "
        f"p95 max={np.percentile(max_per_track, 95):.4f} | "
        f"p99 max={np.percentile(max_per_track, 99):.4f}"
    )

fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
example_indices = np.random.default_rng(seed).choice(
    len(Y_te), size=min(4, len(Y_te)), replace=False
)
for ax, idx in zip(axes.flat, example_indices):
    ax.plot(tau, Y_te[idx], label="Observed")
    ax.plot(tau, Y_pred[idx], "--", label="MLP reconstruction")
    ax.set_title(f"Test track {idx_te[idx]}")
    ax.set_ylabel(r"$\log_{10}(X)$")
    ax.grid(alpha=0.25)
for ax in axes[-1, :]:
    ax.set_xlabel(r"$\tau$")
axes[0, 0].legend()
fig.suptitle("Retained-track reconstructions")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "FPCA_weights_training_reconstructions.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
coefficient_sample = min(20_000, C_te.size)
coefficient_indices = np.random.default_rng(seed).choice(
    C_te.size, size=coefficient_sample, replace=False
)
axes[0, 0].scatter(
    C_te.ravel()[coefficient_indices],
    predicted_coeffs.ravel()[coefficient_indices],
    s=5,
    alpha=0.2,
)
coefficient_limits = np.concatenate((C_te.ravel(), predicted_coeffs.ravel()))
axes[0, 0].plot(
    [coefficient_limits.min(), coefficient_limits.max()],
    [coefficient_limits.min(), coefficient_limits.max()],
    color="black",
    linestyle="--",
)
axes[0, 0].set_xlabel("True Chebyshev coefficient")
axes[0, 0].set_ylabel("Predicted Chebyshev coefficient")
axes[0, 0].set_title("Coefficient predictions")
axes[0, 0].grid(alpha=0.25)

absolute_error = np.abs(Y_te - Y_pred)
median_error = np.median(absolute_error, axis=0)
p95_error = np.percentile(absolute_error, 95, axis=0)
axes[0, 1].plot(tau, median_error, label="Median")
axes[0, 1].plot(tau, p95_error, label="95th percentile")
axes[0, 1].set_xlabel(r"$\tau$")
axes[0, 1].set_ylabel("Absolute error [dex]")
axes[0, 1].set_title("Reconstruction error across tracks")
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.25)

track_rmse = np.sqrt(np.mean((Y_te - Y_pred) ** 2, axis=1))
axes[1, 0].hist(track_rmse, bins=40, color="tab:blue", alpha=0.8)
axes[1, 0].set_xlabel("Per-track RMSE [dex]")
axes[1, 0].set_ylabel("Number of test tracks")
axes[1, 0].set_title("Test reconstruction RMSE")
axes[1, 0].grid(alpha=0.25)

coefficient_rmse = np.sqrt(np.mean((C_te - predicted_coeffs) ** 2, axis=0))
axes[1, 1].bar(np.arange(deg + 1), coefficient_rmse, color="tab:orange")
axes[1, 1].set_xlabel("Chebyshev coefficient")
axes[1, 1].set_ylabel("RMSE")
axes[1, 1].set_title("Coefficient RMSE")
axes[1, 1].set_xticks(np.arange(deg + 1))
axes[1, 1].grid(axis="y", alpha=0.25)

fig.suptitle("Chebyshev/MLP test diagnostics")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "FPCA_weights_training_diagnostics.png", dpi=180)
plt.close(fig)

## validate
print("\n=== Validation Checks ===")

# 1. Convergence check
hit_cap = mlp.n_iter_ >= mlp.max_iter
print(
    f"MLP converged in {mlp.n_iter_}/{mlp.max_iter} epochs "
    f"(hit_cap={hit_cap}, best_val_R2={mlp.best_validation_score_:.5f})"
)

# 2. Separate MLP error vs. basis error and check where error lives
abs_err = np.abs(Y_te - Y_pred)
max_err = abs_err.max(axis=1)
basis_max_err = np.abs(Y_te - Y_basis).max(axis=1)

# Initial condition drift at tau=0 (where log10(X_int) is an exact input)
t0_err = abs_err[:, 0]
print(
    f"tau=0 drift (dex)  | med={np.median(t0_err):.4f}, "
    f"p95={np.percentile(t0_err, 95):.4f}, p99={np.percentile(t0_err, 99):.4f}"
)

# Physical monotonicity check (envelope mass should not grow with time)
max_upward_step = np.maximum(np.diff(Y_pred, axis=1), 0.0).max(axis=1)
n_nonmono = (max_upward_step > 0.01).sum()
print(
    f"Monotonicity (>0.01 dex upward step): {n_nonmono:,} / {len(Y_pred):,} "
    f"({100 * n_nonmono / len(Y_pred):.2f}%), worst bump={max_upward_step.max():.4f} dex"
)

# 3. Split accuracy: bulk retained vs. near-stripping boundary (final log10 X < -4.5)
near_edge = Y_te[:, -1] < -4.5
for name, m in [("Bulk retained (final log10X >= -4.5)", ~near_edge),
                ("Near stripping edge (final < -4.5)  ", near_edge)]:
    if m.any():
        e = abs_err[m]
        mp = max_err[m]
        print(
            f"{name} [n={m.sum():5,}] | RMSE={np.sqrt(np.mean(e**2)):.4f} | "
            f"med max={np.median(mp):.4f} | p95 max={np.percentile(mp, 95):.4f} | "
            f"p99 max={np.percentile(mp, 99):.4f}"
        )

# 4. Audit top-5 worst test tracks with their raw physical parameters
params_te_raw = parameters[retained_mask][idx_te]
worst_order = np.argsort(max_err)[::-1]
print("\nTop 5 worst test tracks:")
print("  rank | ret_idx | max_err | basis_err | final_logX |  P[d]   M*    Mc    rho    X_int")
for rank, i in enumerate(worst_order[:5], start=1):
    P_i, Ms_i, Mc_i, rho_i, X0_i = params_te_raw[i]
    print(
        f"  {rank:4d} | {idx_te[i]:7d} | {max_err[i]:7.4f} | {basis_max_err[i]:9.4f} | "
        f"{Y_te[i, -1]:10.3f} | {P_i:6.2f} {Ms_i:4.2f} {Mc_i:5.2f} {rho_i:+5.2f} {X0_i:.2e}"
    )

# 5. Plot worst-4 tracks (Observed vs. Chebyshev floor vs. MLP) + loss curve
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
for ax, i in zip(axes.flat, worst_order[:4]):
    P_i, Ms_i, Mc_i, rho_i, X0_i = params_te_raw[i]
    ax.plot(tau, Y_te[i], "k-", lw=1.8, label="Observed")
    ax.plot(tau, Y_basis[i], "g:", lw=1.5, label=f"Cheb floor (max {basis_max_err[i]:.3f})")
    ax.plot(tau, Y_pred[i], "r--", lw=1.5, label=f"MLP pred (max {max_err[i]:.3f})")
    ax.set_title(f"ret_idx={idx_te[i]} | P={P_i:.1f}d, M*={Ms_i:.2f}, Mc={Mc_i:.2f}, X0={X0_i:.1e}")
    ax.set_ylabel(r"$\log_{10}(X)$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
for ax in axes[-1, :]:
    ax.set_xlabel(r"$\tau$")
fig.suptitle("Worst-4 retained test reconstructions")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "FPCA_weights_validation_worst4.png", dpi=180)
plt.close(fig)

# 6. Continuous-tau interpolation sanity check (off-grid midpoints, as MCMC will query)
tau_mid = 0.5 * (tau[:-1] + tau[1:])
V_mid = C.chebvander(2.0 * tau_mid - 1.0, deg)
Y_mid_pred = predicted_coeffs @ V_mid.T
Y_mid_ref = 0.5 * (Y_te[:, :-1] + Y_te[:, 1:])  # linear midpoint reference
mid_rmse = np.sqrt(np.mean((Y_mid_ref - Y_mid_pred) ** 2))
print(f"\nOff-grid midpoint RMSE (continuous-tau check): {mid_rmse:.4f} dex")