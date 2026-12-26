import numpy as np
import matplotlib.pyplot as plt


def diagnose_boundary_layers(
    tau: np.ndarray,
    curves: np.ndarray,
    k_modes: tuple[int, ...] = (4, 5, 6, 8),
    edge_window: float = 0.05,
    max_tracks: int = 50_000,
    seed: int = 42,
    y_label: str = r"$\log_{10} X(\tau)$",
):
    """
    Diagnose boundary-layer behavior at tau -> 0 and tau -> 1 in resampled tracks.

    Parameters
    ----------
    tau : ndarray, shape (M,)
        Normalized time grid in [0, 1] (uniform or non-uniform, strictly increasing).
    curves : ndarray, shape (N, M)
        Training curves (e.g., log10(X) or rescaled X) evaluated on `tau`.
    k_modes : tuple of int
        FPCA truncation counts to compare pointwise reconstruction error.
    edge_window : float
        Width of left/right zoom panels (e.g., 0.05 inspects [0, 0.05] and [0.95, 1]).
    max_tracks : int
        Subsample size for fast plotting/percentiles when N is very large.
    """
    tau = np.asarray(tau, dtype=float)
    curves = np.asarray(curves, dtype=float)
    assert curves.ndim == 2 and curves.shape[1] == tau.size

    # Drop any non-finite rows and optionally subsample
    finite_mask = np.all(np.isfinite(curves), axis=1)
    if not np.all(finite_mask):
        print(f"Warning: dropped {(~finite_mask).sum()} non-finite tracks.")
    Y = curves[finite_mask]

    if Y.shape[0] > max_tracks:
        rng = np.random.default_rng(seed)
        idx = rng.choice(Y.shape[0], size=max_tracks, replace=False)
        Y = Y[idx]

    N, M = Y.shape
    mean = Y.mean(axis=0)
    std = Y.std(axis=0)

    # First derivative along tau (handles uniform or non-uniform grids)
    dY = np.gradient(Y, tau, axis=1)
    dY_p99 = np.percentile(np.abs(dY), 99, axis=0)

    # --- 1. Single-step edge-kink check (artifact detector) ---
    # Compares slope on the outermost grid interval vs the adjacent interior interval.
    dt = np.diff(tau)
    eps = 1e-12
    slope_L0 = np.abs(Y[:, 1] - Y[:, 0]) / dt[0]
    slope_L1 = np.abs(Y[:, 2] - Y[:, 1]) / dt[1]
    ratio_L = slope_L0 / np.maximum(slope_L1, eps)

    slope_R0 = np.abs(Y[:, -1] - Y[:, -2]) / dt[-1]
    slope_R1 = np.abs(Y[:, -2] - Y[:, -3]) / dt[-2]
    ratio_R = slope_R0 / np.maximum(slope_R1, eps)

    print(f"Analyzed N={N:,} tracks on M={M} grid points.")
    print(
        f"Left edge  |slope_0 / slope_1|  median={np.median(ratio_L):.2f}, "
        f"p95={np.percentile(ratio_L, 95):.2f}, p99={np.percentile(ratio_L, 99):.2f}"
    )
    print(
        f"Right edge |slope_-1 / slope_-2| median={np.median(ratio_R):.2f}, "
        f"p95={np.percentile(ratio_R, 95):.2f}, p99={np.percentile(ratio_R, 99):.2f}"
    )

    # --- 2. FPCA modes & pointwise reconstruction error ---
    Yc = Y - mean
    cov = (Yc.T @ Yc) / (N - 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]

    left_band = tau < 0.02
    right_band = tau > 0.98
    mid_band = (~left_band) & (~right_band)

    rmse_by_k = {}
    print("\nFPCA reconstruction RMSE (overall | tau<0.02 | interior | tau>0.98):")
    for k in k_modes:
        if k > M:
            continue
        Vk = evecs[:, :k]
        recon = mean + (Yc @ Vk) @ Vk.T
        err = Y - recon
        pt_rmse = np.sqrt(np.mean(err**2, axis=0))
        rmse_by_k[k] = pt_rmse
        print(
            f"  K={k:2d}:  all={np.sqrt(np.mean(err**2)):.4e} | "
            f"L={np.sqrt(np.mean(err[:, left_band]**2)):.4e} | "
            f"mid={np.sqrt(np.mean(err[:, mid_band]**2)):.4e} | "
            f"R={np.sqrt(np.mean(err[:, right_band]**2)):.4e}"
        )

    # --- 3. Diagnostic plots ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)

    # (0,0) Full-domain pointwise std
    ax = axes[0, 0]
    ax.plot(tau, std, color="C0", lw=2)
    ax.axvline(0.02, color="0.5", ls="--", lw=1)
    ax.axvline(0.98, color="0.5", ls="--", lw=1)
    ax.set_title("Pointwise Std Across Tracks")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(f"Std of {y_label}")
    ax.grid(alpha=0.3)

    # (0,1) Left-edge zoom: std + p99(|dY/dtau|)
    l_mask = tau <= edge_window
    ax = axes[0, 1]
    ax.plot(tau[l_mask], std[l_mask], "o-", ms=3, color="C0", label="Std(Y)")
    ax.axvline(0.02, color="0.5", ls="--", lw=1)
    ax.set_title(f"Left Boundary Zoom (tau <= {edge_window})")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Std(Y)", color="C0")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(tau[l_mask], dY_p99[l_mask], "s--", ms=3, color="C3", label="p99 |dY/dtau|")
    ax2.set_ylabel(r"p99 $|dY/d\tau|$", color="C3")

    # (0,2) Right-edge zoom: std + p99(|dY/dtau|)
    r_mask = tau >= (1.0 - edge_window)
    ax = axes[0, 2]
    ax.plot(tau[r_mask], std[r_mask], "o-", ms=3, color="C0", label="Std(Y)")
    ax.axvline(0.98, color="0.5", ls="--", lw=1)
    ax.set_title(f"Right Boundary Zoom (tau >= {1.0 - edge_window:.2f})")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Std(Y)", color="C0")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(tau[r_mask], dY_p99[r_mask], "s--", ms=3, color="C3", label="p99 |dY/dtau|")
    ax2.set_ylabel(r"p99 $|dY/d\tau|$", color="C3")

    # (1,0) Pointwise FPCA reconstruction RMSE
    ax = axes[1, 0]
    for k, pt_rmse in rmse_by_k.items():
        ax.semilogy(tau, pt_rmse, lw=1.8, label=f"K={k}")
    ax.axvline(0.02, color="0.5", ls="--", lw=1)
    ax.axvline(0.98, color="0.5", ls="--", lw=1)
    ax.set_title("FPCA Reconstruction RMSE vs. tau")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Pointwise RMSE")
    ax.legend()
    ax.grid(alpha=0.3, which="both")

    # (1,1) Top 5 steepest left-edge tracks (with grid markers)
    ax = axes[1, 1]
    top_L = np.argsort(slope_L0)[-5:][::-1]
    for i in top_L:
        ax.plot(tau[l_mask], Y[i, l_mask], "o-", ms=3, lw=1.4)
    ax.set_title("Top 5 Steepest Left-Edge Tracks")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.3)

    # (1,2) Top 5 steepest right-edge tracks (with grid markers)
    ax = axes[1, 2]
    top_R = np.argsort(slope_R0)[-5:][::-1]
    for i in top_R:
        ax.plot(tau[r_mask], Y[i, r_mask], "o-", ms=3, lw=1.4)
    ax.set_title("Top 5 Steepest Right-Edge Tracks")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.3)

    plt.show()
    return fig, rmse_by_k

from pathlib import Path
DATA_PATH = Path(__file__).parents[1] / "training_data_5D_logwarped.npz"


# --- Example usage ---
if __name__ == "__main__":
    # Replace with your actual tau grid (shape M,) and resampled log10(X) array (shape N, M)
    # data = np.load("your_tracks.npz")
    # tau, log10_X = data["tau"], data["log10_X"]
    # diagnose_boundary_layers(tau, log10_X)
    data = np.load(DATA_PATH)
    tau = data["tau"]
    log10_X = np.log10(data["X_warped"])
    diagnose_boundary_layers(tau, log10_X)
    pass