import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import filtering as fltr

DATA_PATH = Path(__file__).parents[1] / "NA_training_data_5D_logwarped.npz"
OUTPUT_DIR = Path(__file__).parent
N_MODES = 8
POPULATION_NAMES = ("all", "stripped", "retained")
RESPONSES = {
    "log10_X": "log10 envelope fraction",
    "excess_R": "relative radius above core",
}


def fit_fpca(
    tau: np.ndarray,
    curves: np.ndarray,
    population: str,
    response: str,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Fit discretized FPCA to regularly sampled warped curves."""
    if curves.shape[0] < N_MODES:
        raise ValueError(
            f"Population {population!r} has {curves.shape[0]} tracks; "
            f"at least {N_MODES} are required for FPCA."
        )

    model = PCA(n_components=N_MODES)
    scores = model.fit_transform(curves)
    summary = pd.DataFrame(
        {
            "population": population,
            "response": response,
            "component": np.arange(1, N_MODES + 1),
            "variance_explained": model.explained_variance_ratio_,
            "cumulative_variance": np.cumsum(model.explained_variance_ratio_),
        }
    )
    mode_rows = [
        {
            "population": population,
            "response": response,
            "component": component_idx + 1,
            "tau": tau_value,
            "mean": model.mean_[tau_idx],
            "mode": model.components_[component_idx, tau_idx],
        }
        for component_idx in range(N_MODES)
        for tau_idx, tau_value in enumerate(tau)
    ]
    return summary, pd.DataFrame(mode_rows), scores, model.mean_, model.components_


def save_fpca_mean_plot(
    tau: np.ndarray,
    results: dict[tuple[str, str], tuple[pd.DataFrame, np.ndarray, np.ndarray]],
) -> None:
    fig, axes = plt.subplots(
        len(POPULATION_NAMES),
        len(RESPONSES),
        figsize=(13, 10),
        sharex=True,
    )
    for row_idx, population in enumerate(POPULATION_NAMES):
        for col_idx, (response, response_label) in enumerate(RESPONSES.items()):
            _, _, mean_curve = results[(population, response)]
            curve_range = np.ptp(mean_curve)
            scaled_mean = (
                np.zeros_like(mean_curve)
                if curve_range == 0
                else (mean_curve - np.min(mean_curve)) / curve_range
            )
            ax = axes[row_idx, col_idx]
            ax.plot(tau, scaled_mean, color="black", linewidth=2)
            ax.set_title(f"{population.capitalize()}: {response_label}")
            ax.set_ylabel("Min-max scaled mean")
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.2)
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$\tau$")
    fig.suptitle("Min-max scaled mean curves")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fpca_mean_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_fpca_mode_plots(
    tau: np.ndarray,
    results: dict[tuple[str, str], tuple[pd.DataFrame, np.ndarray, np.ndarray]],
) -> None:
    for population in POPULATION_NAMES:
        for response, response_label in RESPONSES.items():
            summary, modes, _ = results[(population, response)]
            fig, axes = plt.subplots(4, 2, figsize=(13, 12), sharex=True)
            for component_idx, ax in enumerate(axes.flat):
                ax.plot(tau, modes[component_idx], color="C0")
                ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
                variance = summary.iloc[component_idx]["variance_explained"]
                ax.set_title(
                    f"Mode {component_idx + 1} "
                    f"({variance:.1%} variance explained)"
                )
                ax.set_ylabel("Mode loading")
                ax.grid(alpha=0.2)
            for ax in axes[-1, :]:
                ax.set_xlabel(r"$\tau$")
            fig.suptitle(
                f"{population.capitalize()} tracks: {response_label} FPCA modes"
            )
            fig.tight_layout()
            fig.savefig(
                OUTPUT_DIR / f"fpca_modes_{population}_{response}.png",
                dpi=180,
                bbox_inches="tight",
            )
            plt.close(fig)


def main() -> None:
    print(f"Loading data from {DATA_PATH}...", flush=True)
    with np.load(DATA_PATH) as data:
        tau = data["tau"]
        params = data["params"]
        is_stripped = data["is_stripped"]
        r_core = data["R_core"]
        x_warped = data["X_warped"]
        r_warped = data["Rtr_warped"]

    if x_warped.shape != r_warped.shape or x_warped.shape[1] != len(tau):
        raise ValueError("Warped responses and tau grid have inconsistent shapes.")

    log10_X = np.log10(x_warped)
    dt = np.diff(tau)
    slope_0 = np.abs(log10_X[:, 1] - log10_X[:, 0]) / dt[0]
    slope_1 = np.abs(log10_X[:, 2] - log10_X[:, 1]) / dt[1]
    ratio_L = slope_0 / np.maximum(slope_1, 1e-12)

    bad = ratio_L > 10.0
    print(
        f"Tracks with |slope_0/slope_1| > 10: "
        f"{bad.sum():,} ({100 * bad.mean():.2f}%)"
    )
    print("tau=0,1,2 values (5 worst):")
    worst = np.argsort(ratio_L)[-5:][::-1]
    for i in worst:
        print(
            f"  idx={i}  ratio={ratio_L[i]:.1f}  "
            f"Y[0:4]={np.round(log10_X[i, :4], 3)}  "
            f"Y[-1]={log10_X[i, -1]:.3f}"
        )
        print(f"    params={params[i]}  stripped={is_stripped[i]}")

    curves = {
        "log10_X": log10_X,
        "excess_R": (r_warped - r_core[:, None]) / r_core[:, None],
    }
    keep_mask = fltr.filter_steep_cliff_tracks(
        tau,
        log10_X,
        is_stripped,
    )
    populations = {
        "all": keep_mask,
        "stripped": is_stripped & keep_mask,
        "retained": ~is_stripped & keep_mask,
    }

    summaries = []
    modes = []
    fpca_results = {}
    score_arrays = {}
    for population in POPULATION_NAMES:
        mask = populations[population]
        source_indices = np.flatnonzero(mask)
        print(
            f"Fitting {N_MODES} modes for {population} "
            f"({len(source_indices)} tracks)...",
            flush=True,
        )
        for response, response_curves in curves.items():
            summary, mode_table, scores, mean_curve, components = fit_fpca(
                tau,
                response_curves[mask],
                population,
                response,
            )
            summaries.append(summary)
            modes.append(mode_table)
            fpca_results[(population, response)] = (
                summary,
                components,
                mean_curve,
            )
            score_arrays[f"{population}_{response}_indices"] = source_indices
            score_arrays[f"{population}_{response}_scores"] = scores

    pd.concat(summaries, ignore_index=True).to_csv(
        OUTPUT_DIR / "fpca_summary.csv",
        index=False,
    )
    pd.concat(modes, ignore_index=True).to_csv(
        OUTPUT_DIR / "fpca_modes.csv",
        index=False,
    )
    np.savez_compressed(OUTPUT_DIR / "fpca_scores.npz", **score_arrays)
    save_fpca_mean_plot(tau, fpca_results)
    save_fpca_mode_plots(tau, fpca_results)
    print(
        "FPCA complete. Saved summaries, modes, scores, and plots to "
        f"{OUTPUT_DIR}.",
        flush=True,
    )

    bad = ratio_L > 10.0

    # print("Bad tracks parameter ranges (min / median / max):")
    # names = ["P", "M_star", "M_core", "rho", "X_int"]
    # for j, name in enumerate(names):
    #     vals = params[bad, j]
    #     print(
    #         f"  {name:6s}: {vals.min():.3f} / {np.median(vals):.3f} / {vals.max():.3f}"
    #     )

    print("\nRetained fraction among bad tracks:", (~is_stripped[bad]).mean())

    # Check whether X_1 depends on X_int or collapses onto a surface X_crit(P, M_star, M_core, rho)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)

    sc0 = axes[0].scatter(
        params[bad, 2],
        params[bad, 4],
        c=np.log10(ratio_L[bad]),
        s=4,
        alpha=0.5,
        cmap="viridis",
    )
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"$M_{\mathrm{core}}\ (M_\oplus)$")
    axes[0].set_ylabel(r"$X_{\mathrm{int}}$")
    axes[0].set_title("Where |slope_0 / slope_1| > 10 occurs")
    fig.colorbar(sc0, ax=axes[0], label=r"$\log_{10}$(slope ratio)")

    sc1 = axes[1].scatter(
        params[bad, 4], 10 ** log10_X[bad, 1], c=params[bad, 2], s=4, alpha=0.5
    )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].plot([1e-3, 0.2], [1e-3, 0.2], "r--", lw=1)
    axes[1].set_xlabel(r"$X_{\mathrm{int}}$ (tau=0)")
    axes[1].set_ylabel(r"$X_1$ (tau=1)")
    axes[1].set_title(r"$X_1$ vs $X_{\mathrm{int}}$ (colored by $M_{\mathrm{core}}$)")
    fig.colorbar(sc1, ax=axes[1], label=r"$M_{\mathrm{core}}\ (M_\oplus)$")
    fig.savefig("left_edge_diag.png", dpi=150, bbox_inches="tight")
    plt.close(fig)



if __name__ == "__main__":
    main()
