"""Measure emulator holdout error as the training-set size increases.

Run with:

    python evolution_model/five_d_MLRP_convergence.py

The script uses nested training subsets of 2**16 through 2**20 rows and a
single fixed, stratified 20% holdout. It writes a CSV and a convergence plot
beside this file. The input CSV must contain enough rows for the largest
training subset and the holdout.
"""

import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from constants import t_start, t_stop
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

SAMPLE_SIZES = tuple(2**power for power in range(16, 21))
TEST_FRACTION = 0.2
RANDOM_STATE = 42
EVAL_THRESH = 1e-3
TRAIN_REG_THRESH = 5.01e-4
REQUIRED_COLUMNS = (
    "Period (days)",
    "Stellar Mass (M_sun)",
    "M_core",
    "rho",
    "X_int",
    "Final Envelope Fraction",
    "Final Radius (R_earth)",
    "t_strip (Myr)",
)


def build_features(data: pd.DataFrame) -> np.ndarray:
    period = data["Period (days)"].to_numpy(dtype=np.float64)
    mass = data["Stellar Mass (M_sun)"].to_numpy(dtype=np.float64)
    m_core = data["M_core"].to_numpy(dtype=np.float64)
    rho = data["rho"].to_numpy(dtype=np.float64)
    x_int = data["X_int"].to_numpy(dtype=np.float64)

    log_m_core = np.log10(m_core)
    log_m_core_squared = log_m_core**2
    ice_fraction = -rho
    rock_fraction = 1.0 - rho
    ice_radius = (
        (0.0912 * ice_fraction + 0.1603) * log_m_core_squared
        + (0.3330 * ice_fraction + 0.7387) * log_m_core
        + (0.4639 * ice_fraction + 1.1193)
    )
    rock_radius = (
        (0.0592 * rock_fraction + 0.0975) * log_m_core_squared
        + (0.2337 * rock_fraction + 0.4938) * log_m_core
        + (0.3102 * rock_fraction + 0.7932)
    )
    core_radius = np.where(rho <= 0.0, ice_radius, rock_radius)
    log_v_esc = np.log10(np.sqrt(m_core / core_radius))
    semi_major_axis = np.cbrt(period**2 * mass)
    equilibrium_temperature = mass**1.125 * semi_major_axis**-0.5

    t_sat = 100.0 / mass
    t_1 = np.minimum(t_start, t_sat)
    t_2 = np.maximum(t_start, t_sat)
    t_3 = np.maximum(t_stop, t_sat)
    f_xuv = (
        mass**0.5
        * (
            (t_2 - t_1)
            + (t_sat / 0.3)
            * ((t_2 / t_sat) ** -0.3 - (t_3 / t_sat) ** -0.3)
        )
        / semi_major_axis**2
    )
    eta = (10.0**log_v_esc) ** -0.42
    psi = eta * core_radius**3 * f_xuv / (m_core**2 * x_int)

    return np.column_stack(
        (
            np.log10(period),
            mass,
            m_core,
            rho,
            np.log10(x_int),
            core_radius,
            log_v_esc,
            np.log10(equilibrium_temperature),
            np.log10(f_xuv),
            np.log10(psi),
        )
    )


def make_classifier() -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        batch_size=512,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        max_iter=3000,
        random_state=RANDOM_STATE,
    )


def make_regressor() -> MLPRegressor:
    return MLPRegressor(
        hidden_layer_sizes=(100, 100, 50, 15),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=3000,
        random_state=RANDOM_STATE,
        tol=1e-6,
        alpha=1e-5,
    )


def mean_absolute_log_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def minimum_rows_for_training(max_train_rows: int) -> int:
    rows = math.ceil(max_train_rows / (1.0 - TEST_FRACTION))
    while rows - math.ceil(rows * TEST_FRACTION) < max_train_rows:
        rows += 1
    return rows


def run_benchmark() -> pd.DataFrame:
    data_path = Path(__file__).with_name("training_data_5D.csv")
    output_csv = Path(__file__).with_name("five_d_MLRP_convergence.csv")
    output_plot = Path(__file__).with_name("five_d_MLRP_convergence.png")
    available_columns = pd.read_csv(data_path, nrows=0).columns
    missing_columns = set(REQUIRED_COLUMNS) - set(available_columns)
    if missing_columns:
        raise ValueError(f"{data_path} is missing columns: {sorted(missing_columns)}")
    data = pd.read_csv(data_path, usecols=REQUIRED_COLUMNS)

    y_frac = data["Final Envelope Fraction"].to_numpy(dtype=np.float64)
    if not np.isfinite(y_frac).all() or np.any(y_frac <= 0.0):
        raise ValueError("Final Envelope Fraction must contain finite positive values")
    y = (y_frac > EVAL_THRESH).astype(np.int8)

    max_train_rows = SAMPLE_SIZES[-1]
    available_train_rows = len(data) - math.ceil(len(data) * TEST_FRACTION)
    if available_train_rows < max_train_rows:
        minimum_rows = minimum_rows_for_training(max_train_rows)
        raise ValueError(
            f"{data_path} has {len(data):,} rows; the stratified 80/20 split "
            f"leaves {available_train_rows:,} training rows, but the benchmark "
            f"needs {max_train_rows:,}. Add at least "
            f"{minimum_rows - len(data):,} rows (at least {minimum_rows:,} total)."
        )
    train_indices, test_indices = train_test_split(
        np.arange(len(data)),
        test_size=TEST_FRACTION,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X = build_features(data)
    log_y_frac = np.log10(y_frac)
    radius = data["Final Radius (R_earth)"].to_numpy(dtype=np.float64)
    if not np.isfinite(radius).all() or np.any(radius <= 0.0):
        raise ValueError("Final Radius (R_earth) must contain finite positive values")
    log_radius = np.log10(radius)
    t_strip = data["t_strip (Myr)"].to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError("The engineered input features contain non-finite values")

    X_test = X[test_indices]
    y_test = y[test_indices]
    y_frac_test = y_frac[test_indices]
    log_y_frac_test = log_y_frac[test_indices]
    log_radius_test = log_radius[test_indices]
    t_strip_test = t_strip[test_indices]
    ordered_train_indices = np.random.default_rng(RANDOM_STATE).permutation(
        train_indices
    )
    results = []

    for sample_size in SAMPLE_SIZES:
        started = time.perf_counter()
        sample_size_label = f"2^{sample_size.bit_length() - 1}"
        selected_indices = ordered_train_indices[:sample_size]
        X_train = X[selected_indices]
        y_train = y[selected_indices]
        y_frac_train = y_frac[selected_indices]
        log_y_frac_train = log_y_frac[selected_indices]
        log_radius_train = log_radius[selected_indices]
        t_strip_train = t_strip[selected_indices]

        classifier_scaler = StandardScaler()
        X_train_scaled = classifier_scaler.fit_transform(X_train)
        X_test_scaled = classifier_scaler.transform(X_test)
        classifier = make_classifier()
        print(f"Training classifier with {sample_size_label} samples", flush=True)
        classifier.fit(X_train_scaled, y_train)
        class_predictions = classifier.predict(X_test_scaled)
        class_probabilities = classifier.predict_proba(X_test_scaled)[:, 1]

        retained_train_mask = y_frac_train > TRAIN_REG_THRESH
        retained_test_mask = y_frac_test > EVAL_THRESH
        retained_train = X_train[retained_train_mask]
        retained_test = X_test[retained_test_mask]
        retained_targets = np.column_stack(
            (
                log_y_frac_train[retained_train_mask]
                - retained_train[:, 4],
                log_radius_train[retained_train_mask],
            )
        )
        retained_scaler = StandardScaler()
        retained_train_scaled = retained_scaler.fit_transform(retained_train)
        retained_test_scaled = retained_scaler.transform(retained_test)
        retained_regressor = make_regressor()
        print(
            f"Training retained regressor with {sample_size_label} samples",
            flush=True,
        )
        retained_regressor.fit(retained_train_scaled, retained_targets)
        retained_predictions = retained_regressor.predict(retained_test_scaled)
        retained_pred_log_frac = retained_test[:, 4] + np.minimum(
            retained_predictions[:, 0], 0.0
        )
        retained_log_frac_mae = mean_absolute_log_error(
            log_y_frac_test[retained_test_mask],
            retained_pred_log_frac,
        )
        retained_log_radius_mae = mean_absolute_log_error(
            log_radius_test[retained_test_mask],
            retained_predictions[:, 1],
        )

        stripped_train_mask = np.isfinite(t_strip_train) & (t_strip_train > 0.0)
        stripped_test_mask = np.isfinite(t_strip_test) & (t_strip_test > 0.0)
        stripped_train = X_train[stripped_train_mask]
        stripped_test = X_test[stripped_test_mask]
        stripped_targets = np.column_stack(
            (
                np.log10(t_strip_train[stripped_train_mask]),
                log_radius_train[stripped_train_mask],
            )
        )
        stripped_scaler = StandardScaler()
        stripped_train_scaled = stripped_scaler.fit_transform(stripped_train)
        stripped_test_scaled = stripped_scaler.transform(stripped_test)
        stripped_regressor = make_regressor()
        print(
            f"Training stripped regressor with {sample_size_label} samples",
            flush=True,
        )
        stripped_regressor.fit(stripped_train_scaled, stripped_targets)
        stripped_predictions = stripped_regressor.predict(stripped_test_scaled)
        stripped_pred_log_t = np.clip(
            stripped_predictions[:, 0],
            np.log10(t_start),
            np.log10(t_stop),
        )
        stripped_log_t_mae = mean_absolute_log_error(
            np.log10(t_strip_test[stripped_test_mask]),
            stripped_pred_log_t,
        )
        stripped_log_radius_mae = mean_absolute_log_error(
            log_radius_test[stripped_test_mask],
            stripped_predictions[:, 1],
        )

        result = {
            "training_samples": sample_size,
            "classifier_accuracy": accuracy_score(y_test, class_predictions),
            "classifier_balanced_accuracy": balanced_accuracy_score(
                y_test, class_predictions
            ),
            "classifier_brier_score": float(
                np.mean((class_probabilities - y_test) ** 2)
            ),
            "retained_regression_training_samples": int(retained_train_mask.sum()),
            "retained_log_envelope_mae_dex": retained_log_frac_mae,
            "retained_log_radius_mae_dex": retained_log_radius_mae,
            "retained_macro_log_mae_dex": (
                retained_log_frac_mae + retained_log_radius_mae
            )
            / 2.0,
            "stripped_regression_training_samples": int(stripped_train_mask.sum()),
            "stripped_log_time_mae_dex": stripped_log_t_mae,
            "stripped_log_radius_mae_dex": stripped_log_radius_mae,
            "stripped_macro_log_mae_dex": (
                stripped_log_t_mae + stripped_log_radius_mae
            )
            / 2.0,
            "stripped_time_median_relative_error": float(
                np.median(
                    np.abs(
                        10**stripped_pred_log_t
                        - t_strip_test[stripped_test_mask]
                    )
                    / t_strip_test[stripped_test_mask]
                )
            ),
            "elapsed_seconds": time.perf_counter() - started,
            "classifier_iterations": classifier.n_iter_,
            "retained_regressor_iterations": retained_regressor.n_iter_,
            "stripped_regressor_iterations": stripped_regressor.n_iter_,
        }
        results.append(result)
        result_frame = pd.DataFrame(results)
        result_frame.to_csv(output_csv, index=False)
        print(
            f"{sample_size_label} training samples | "
            f"retained MALE={result['retained_macro_log_mae_dex']:.5f} dex | "
            f"stripped MALE={result['stripped_macro_log_mae_dex']:.5f} dex | "
            f"balanced accuracy={result['classifier_balanced_accuracy']:.4f} | "
            f"{result['elapsed_seconds']:.1f}s"
        )
        save_convergence_plot(result_frame, output_plot)

    return pd.DataFrame(results)


def save_convergence_plot(results: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    x = results["training_samples"]

    axes[0].plot(
        x,
        results["retained_log_envelope_mae_dex"],
        marker="o",
        label="Final envelope fraction",
    )
    axes[0].plot(
        x,
        results["retained_log_radius_mae_dex"],
        marker="o",
        label="Final radius",
    )
    axes[0].plot(
        x,
        results["retained_macro_log_mae_dex"],
        marker="o",
        linestyle="--",
        label="Macro-average",
    )
    axes[0].set_title("Retained-planet regressor")
    axes[0].set_ylabel("Mean absolute log error (dex)")
    axes[0].legend()

    axes[1].plot(
        x,
        results["stripped_log_time_mae_dex"],
        marker="o",
        label="Time to stripping",
    )
    axes[1].plot(
        x,
        results["stripped_log_radius_mae_dex"],
        marker="o",
        label="Final radius",
    )
    axes[1].plot(
        x,
        results["stripped_macro_log_mae_dex"],
        marker="o",
        linestyle="--",
        label="Macro-average",
    )
    axes[1].set_title("Stripped-planet regressor")
    axes[1].legend()

    axes[2].plot(
        x,
        1.0 - results["classifier_balanced_accuracy"],
        marker="o",
        label="Balanced error",
    )
    axes[2].plot(
        x,
        results["classifier_brier_score"],
        marker="o",
        label="Brier score",
    )
    axes[2].set_title("Retained/stripped classifier")
    axes[2].set_ylabel("Error (lower is better)")
    axes[2].legend()

    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set_xticks(x)
        axis.set_xticklabels([f"2^{int(np.log2(n))}" for n in x])
        axis.set_xlabel("Training rows")
        axis.grid(True, which="both", alpha=0.25)

    fig.suptitle("Five-dimensional emulator: holdout error vs. training size")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run_benchmark()
