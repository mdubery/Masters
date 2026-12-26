import time

import constants as const
import joblib
import numpy as np
import pandas as pd
from fluence_utils import fluence_to_t_strip, t_strip_to_fluence, xuv_fluence_integral
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tf_models import train_tf_classifier, train_tf_regressor

ENSEMBLE_SEEDS = (42,43,44)


def train_and_evaluate(
    data=None,
    X=None,
    train_indices=None,
    test_indices=None,
    save_bundle=True,
    run_diagnostics=True,
    verbose=True,
):
    t1 = time.time()


    # 1. Load the dataset 
    data = pd.read_csv('/home/matthew/Documents/Masters/code/Masters/evolution_model/NA_training_data_5D.csv')
    valid_rows = (
        np.isfinite(data["Final Radius (R_earth)"])
        & (data["Final Radius (R_earth)"] > 0.0)
        & np.isfinite(data["Final Envelope Fraction"])
        & (data["Final Envelope Fraction"] > 0.0)
    )
    if not valid_rows.all():
        print(f"Dropped {(~valid_rows).sum():,} failed/non-positive rows")
        data = data.loc[valid_rows].reset_index(drop=True)
    Period = data["Period (days)"]
    Mass = data["Stellar Mass (M_sun)"]
    M_core = data["M_core"] 
    rho = data["rho"]
    X_int = data["X_int"]
    

    #precalculate some physical parameters to help the neural net

    def calc_params():
        rho_array = rho.to_numpy(dtype=np.float64)
        M_core_array = M_core.to_numpy(dtype=np.float64)
        logM = np.log10(M_core_array)
        logM2 = logM * logM
        ice_fraction = -rho_array
        rock_fraction = 1.0 - rho_array
        ice_radius = (
            (0.0912 * ice_fraction + 0.1603) * logM2
            + (0.3330 * ice_fraction + 0.7387) * logM
            + (0.4639 * ice_fraction + 1.1193)
            )
        rock_radius = (
            (0.0592 * rock_fraction + 0.0975) * logM2
            + (0.2337 * rock_fraction + 0.4938) * logM
            + (0.3102 * rock_fraction + 0.7932)
            )
        Core_Radius = np.where(rho_array <= 0.0, ice_radius, rock_radius)

        log_v_esc = np.log10(np.sqrt((M_core)/ (Core_Radius))) # log v_esc in earth units
        a = np.cbrt(Period**2 * Mass) # semi-major axis in AU
        T_eq = Mass ** 1.125 * a ** (-0.5) # equilibrium T in earth tempuratures  nb. uses M^4.5

        F_XUV = (Mass**0.5) * xuv_fluence_integral(Mass) / (a**2)
        eta = (10**log_v_esc)**(-0.42)

        Psi = eta * Core_Radius**3 * F_XUV / ( M_core**2 * X_int )
        log_T_eq = np.log10(T_eq)
        log_F_XUV = np.log10(F_XUV)
        log_Psi = np.log10(Psi)

        X = np.column_stack((np.log10(Period), Mass, M_core, rho, np.log10(X_int), Core_Radius, log_v_esc, log_T_eq, log_F_XUV, log_Psi))

        return X

    X = calc_params()

    X_STRIP_FLOOR = float(const.Stripping_Threshold)          # Matches solver stripping threshold in NA_*.npz
    BUFFER_T_STRIP_MIN = 4500.0     # Optional late-stripper buffer for retained regressor (set to np.inf to disable)

    Y_frac = data["Final Envelope Fraction"].to_numpy(dtype=np.float64)
    Y_radius = data["Final Radius (R_earth)"].to_numpy(dtype=np.float64)
    t_strip = data["t_strip (Myr)"].to_numpy(dtype=np.float64)

    # Define classes directly from the stripping event (zero gap down to X_STRIP_FLOOR)
    is_stripped = np.isfinite(t_strip) & (t_strip > const.t_start)
    retained_mask = (~is_stripped) & (Y_frac > X_STRIP_FLOOR)
    Y = retained_mask.astype(int)

    # Floor Y_frac before log10 so stripped rows (if Y_frac == 0) never produce -inf
    log_Y_frac = np.log10(np.maximum(Y_frac, X_STRIP_FLOOR))
    log_Y_radius = np.log10(Y_radius)


    # 2. Test train split
    (
        X_train,
        X_test,
        Y_train,
        Y_test,
        log_Y_frac_train,
        log_Y_frac_test,
        Y_frac_train,
        Y_frac_test,
        log_Y_radius_train,
        log_Y_radius_test,
        t_strip_train,
        t_strip_test,
    ) = train_test_split(
        X,
        Y,
        log_Y_frac,
        Y_frac,
        log_Y_radius,
        t_strip,
        test_size=0.2,
        random_state=42,
        stratify=retained_mask,
    )


    # 3. Scale 
    X_scaler = StandardScaler()
    X_train_scaled = X_scaler.fit_transform(X_train)
    X_test_scaled = X_scaler.transform(X_test)


    print("initialised")

    # 4. Train classifiers for each configured seed.
    mlp_models = []
    for seed in ENSEMBLE_SEEDS:
        model = train_tf_classifier(
            X_train_scaled,
            Y_train,
            hidden_layer_sizes=(64, 32),
            activation="silu",
            batch_size=2048,
            learning_rate=2e-3,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=50,
            max_iter=3000,
            random_state=seed,
            verbose=2, 
            log_every = 25
        )
        mlp_models.append(model)
        print(f"fitted {seed} classifier")
    # 5. Evaluate the model performance
    for seed, model in zip(ENSEMBLE_SEEDS, mlp_models):
        seed_predictions = model.predict(X_test_scaled)
        print(
            f"Seed {seed} accuracy: "
            f"{accuracy_score(Y_test, seed_predictions):.2%}"
        )

    class_probabilities = np.mean(
        [model.predict_proba(X_test_scaled)[:, 1] for model in mlp_models],
        axis=0,
    )
    predictions = (class_probabilities >= 0.5).astype(int)
    print(f"Ensemble accuracy: {accuracy_score(Y_test, predictions):.2%}\n")
    print(classification_report(Y_test, predictions))

    """Graph for classifier
    # 6. 
    p_grid = np.geomspace(1.0, 100.0, 200)
    m_grid = np.linspace(0.5, 2.0, 200)
    PP, MM = np.meshgrid(p_grid, m_grid)

    n_pts = PP.size
    grid_5d = np.column_stack((
        np.log10(PP.ravel()),
        MM.ravel(),
        np.full(n_pts, 10.0),           # fixed M_core
        np.full(n_pts, 0.33),           # fixed rho
        np.full(n_pts, np.log10(0.03)), # fixed initial X
    ))
    grid_scaled = X_scaler.transform(grid_5d)
    probs = np.mean(
        [model.predict_proba(grid_scaled)[:, 1] for model in mlp_models],
        axis=0,
    ).reshape(PP.shape)

    plt.figure(figsize=(7, 5))
    plt.contourf(PP, MM, probs, levels=20, cmap="RdBu", alpha=0.8)
    plt.colorbar(label="P(Retained Envelope)")
    plt.xscale("log")
    plt.xlabel("Orbital Period (days)")
    plt.ylabel("Stellar Mass ($M_\\odot$)")
    plt.title("Photoevaporation Boundary")
    plt.tight_layout()
    #plt.show()
    """

    t2 = time.time()
    print(f"Perceptron time taken: {t2 - t1:.2f} seconds")


    # 1. Load
    # 2. Train/test
    stripped_train_mask = np.isfinite(t_strip_train) & (t_strip_train > const.t_start)
    stripped_test_mask = np.isfinite(t_strip_test) & (t_strip_test > const.t_start)

    late_strip_buffer = stripped_train_mask & (t_strip_train >= BUFFER_T_STRIP_MIN)
    reg_train_mask = (Y_train == 1) | late_strip_buffer
    A_train = X_train[reg_train_mask]
    B_train_log = log_Y_frac_train[reg_train_mask]
    B_train_delta = B_train_log - A_train[:, 4]
    B_train_log_radius = log_Y_radius_train[reg_train_mask]
    B_train_targets = np.column_stack((B_train_delta, B_train_log_radius))

    reg_test_mask = Y_test == 1
    A_test = X_test[reg_test_mask]
    B_test_log = log_Y_frac_test[reg_test_mask]
    B_test_delta = B_test_log - A_test[:, 4]
    B_test_log_radius = log_Y_radius_test[reg_test_mask]
    B_test_radius = 10 ** B_test_log_radius

    # 3. scale
    A_scaler = StandardScaler()
    A_train_scaled = A_scaler.fit_transform(A_train)
    A_test_scaled = A_scaler.transform(A_test)

    # 4. Train regressors for each configured seed.
    mlpr_models = []
    for seed in ENSEMBLE_SEEDS:
        model = train_tf_regressor(
            A_train_scaled,
            B_train_targets,
            hidden_layer_sizes=(128, 128, 128),
            activation="silu",
            output_bounds=("neg_softplus", None),
            batch_size=2048,
            learning_rate=1e-3,
            max_iter=1000,
            tol=1e-6,
            random_state=seed,
            verbose = 2,
            log_every = 25,
            n_iter_no_change =  50
        )
        mlpr_models.append(model)
        print(f"fitted {seed} retained")
    # Train the stripping-time and final-radius regressor only on actual stripping
    # events; low-envelope cases below EVAL_THRESH can still have no t_strip.
    C_train = X_train[stripped_train_mask]
    C_test = X_test[stripped_test_mask]

    C_train_f_strip = t_strip_to_fluence(t_strip_train[stripped_train_mask], C_train[:, 1])
    #C_train_log_f_strip = np.log10(np.maximum(C_train_f_strip, 1e-12))

    C_test_t_strip = t_strip_test[stripped_test_mask]
    C_test_f_strip = t_strip_to_fluence(C_test_t_strip, C_test[:, 1])
    #C_test_log_f_strip = np.log10(np.maximum(C_test_f_strip, 1e-12))

    C_train_log_radius = log_Y_radius_train[stripped_train_mask]
    C_test_log_radius = log_Y_radius_test[stripped_test_mask]
    C_train_targets = np.column_stack((C_train_f_strip, C_train_log_radius))
    C_test_radius = 10 ** C_test_log_radius

    C_scaler = StandardScaler()
    C_train_scaled = C_scaler.fit_transform(C_train)
    C_test_scaled = C_scaler.transform(C_test)

    stripped_mlpr_models = []
    for seed in ENSEMBLE_SEEDS:
        model = train_tf_regressor(
            C_train_scaled,
            C_train_targets,
            hidden_layer_sizes=(128, 128, 128),
            activation="silu",
            output_bounds= ("sigmoid", None),
            batch_size=2048,
            learning_rate=1e-3,
            max_iter=1000,
            tol=1e-6,
            random_state=seed,
            verbose = 2,
            log_every = 25,
            n_iter_no_change = 50
        )
        stripped_mlpr_models.append(model)
        print(f"fitted {seed} stripped")
    # --- Save trained models and scalers to disk ---
    emulator_bundle = {
        "clf_scaler": X_scaler,
        "clf": mlp_models[0],
        "clf_ensemble": mlp_models,
        "reg_scaler": A_scaler,
        "reg": mlpr_models[0],
        "reg_ensemble": mlpr_models,
        "reg_targets": ["delta_log10_X", "log10_final_radius_R_earth"],
        "stripped_reg_scaler": C_scaler,
        "stripped_reg": stripped_mlpr_models[0],
        "stripped_reg_ensemble": stripped_mlpr_models,
        "stripped_reg_targets": [
            "f_strip",
            "log10_final_radius_R_earth",
        ],
        "metadata": {
            "dataset": "NA_training_data_5D.csv",
            "use_aiolos": False,
            "use_Lcore": bool(const.use_Lcore),
            "t_start": float(const.t_start),
            "t_stop": float(const.t_stop),
            "stripping_threshold": X_STRIP_FLOOR,
            "buffer_t_strip_min": float(BUFFER_T_STRIP_MIN),
            "param_bounds": {
                "Period": (float(Period.min()), float(Period.max())),
                "M_star": (float(Mass.min()), float(Mass.max())),
                "M_core": (float(M_core.min()), float(M_core.max())),
                "rho": (float(rho.min()), float(rho.max())),
                "X_int": (float(X_int.min()), float(X_int.max())),
            },
        }
    }
    joblib.dump(emulator_bundle, "evolution_model/FIVE_two_stage_emulator.joblib")
    print("Saved emulator models and scalers to FIVE_two_stage_emulator.joblib")

    # 5. validate
    predictions_r_targets = np.mean(
        [model.predict(A_test_scaled) for model in mlpr_models],
        axis=0,
    )
    predictions_r_delta = predictions_r_targets[:, 0]
    predictions_r_log_radius = predictions_r_targets[:, 1]
    predictions_r_radius = 10 ** predictions_r_log_radius
    predictions_r_log = np.clip(A_test[:, 4] + predictions_r_delta, np.log10(X_STRIP_FLOOR), A_test[:, 4],) # to keep from growing unphysically
    predictions_r = 10 ** predictions_r_log
    B_test = 10**B_test_log
    print("MLPR errors")
    print(
        f"delta_log10_X — R²: "
        f"{r2_score(B_test_delta, predictions_r_delta):.4f}, "
        f"MAE: {mean_absolute_error(B_test_delta, predictions_r_delta):.6f} dex"
    )
    print(
        f"log10 final radius — R²: "
        f"{r2_score(B_test_log_radius, predictions_r_log_radius):.4f}, "
        f"MAE: "
        f"{mean_absolute_error(B_test_log_radius, predictions_r_log_radius):.6f} dex"
    )
    print(
        f"Final envelope fraction — R²: "
        f"{r2_score(B_test, predictions_r):.4f}, "
        f"MAE: {mean_absolute_error(B_test, predictions_r):.6f}"
    )
    print(
        f"Final radius R² Score: "
        f"{r2_score(B_test_radius, predictions_r_radius):.4f}"
    )
    print(
        f"Final radius Mean Absolute Error: "
        f"{mean_absolute_error(B_test_radius, predictions_r_radius):.6f} R_e"
    )

    stripped_predictions_targets = np.mean(
        [model.predict(C_test_scaled) for model in stripped_mlpr_models],
        axis=0,
    )
    raw_predictions_f_strip = stripped_predictions_targets[:, 0]
    out_of_bounds_f_strip = (raw_predictions_f_strip < 0.0) | (raw_predictions_f_strip > 1.0)

    predictions_t_strip = fluence_to_t_strip(
        raw_predictions_f_strip,
        C_test[:, 1],
        clip=True,
    )
    predictions_log_t_strip = np.log10(predictions_t_strip)
    predictions_stripped_radius = 10 ** stripped_predictions_targets[:, 1]

    print("Stripped MLPR errors")
    print(
        f"Raw fluence predictions outside [0, 1]: "
        f"{np.sum(out_of_bounds_f_strip)} / {len(raw_predictions_f_strip)} "
        f"({np.mean(out_of_bounds_f_strip):.2%})"
    )
    print(
        f"Linear fluence f_strip — R²: "
        f"{r2_score(C_test_f_strip, raw_predictions_f_strip):.4f}, "
        f"MAE: {mean_absolute_error(C_test_f_strip, raw_predictions_f_strip):.6f}"
    )
    print(
        f"log10 stripping time — R²: "
        f"{r2_score(np.log10(C_test_t_strip), predictions_log_t_strip):.4f}, "
        f"MAE: {mean_absolute_error(np.log10(C_test_t_strip), predictions_log_t_strip):.6f} dex"
    )
    print(
        f"log10 final radius — R²: "
        f"{r2_score(C_test_log_radius, stripped_predictions_targets[:, 1]):.4f}, "
        f"MAE: {mean_absolute_error(C_test_log_radius, stripped_predictions_targets[:, 1]):.6f} dex"
    )
    print(
        f"Time to stripping — R²: "
        f"{r2_score(C_test_t_strip, predictions_t_strip):.4f}, "
        f"MAE: {mean_absolute_error(C_test_t_strip, predictions_t_strip):.6f} Myr"
    )
    print(
        f"Final radius — R²: "
        f"{r2_score(C_test_radius, predictions_stripped_radius):.4f}, "
        f"MAE: {mean_absolute_error(C_test_radius, predictions_stripped_radius):.6f} R_e"
    )

    rel_err = np.abs(predictions_r - B_test) / B_test
    print(f"Median rel err: {np.median(rel_err):.2%}")
    print(f"95th pct err:   {np.percentile(rel_err, 95):.2%}")
    print(f"99th pct err:   {np.percentile(rel_err, 99):.2%}")

    bulk_mask = B_test > 1e-3
    cliff_mask = ~bulk_mask
    if np.any(bulk_mask):
        print(
            f"Bulk (>1e-3, n={bulk_mask.sum():,}): "
            f"med={np.median(rel_err[bulk_mask]):.2%}, "
            f"p95={np.percentile(rel_err[bulk_mask], 95):.2%}, "
            f"p99={np.percentile(rel_err[bulk_mask], 99):.2%}"
        )
    if np.any(cliff_mask):
        print(
            f"Cliff (<=1e-3, n={cliff_mask.sum():,}): "
            f"med={np.median(rel_err[cliff_mask]):.2%}, "
            f"p95={np.percentile(rel_err[cliff_mask], 95):.2%}, "
            f"p99={np.percentile(rel_err[cliff_mask], 99):.2%}"
        )

    t3 = time.time()
    print(f"Regressor time taken: {t3 - t2:.2f} seconds")


    """ graph for perceptron
    # 6. MLPR plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Predicted vs. True
    preds_plot = np.clip(predictions_r, 1e-4, None)
    ax1.scatter(B_test, preds_plot, color="tab:blue", alpha=0.3, s=10)
    low, high = 1e-3, max(B_test.max(), preds_plot.max()) * 1.1
    ax1.plot([low, high], [low, high], "k--", label="Ideal 1:1 Fit")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(low, high)
    ax1.set_ylim(low, high)
    ax1.set_xlabel("True Final Envelope Fraction (Simulation)")
    ax1.set_ylabel("Predicted Final Envelope Fraction (mlpr)")
    ax1.set_title(f"Stage 2 Test Parity (R² = {r2_score(B_test, predictions_r):.4f})")
    ax1.legend()

    # Panel 2: Full two-stage emulator map (mlp mask + mlpr values) vs. simulations
    grid_classifier_probabilities = np.mean(
        [model.predict_proba(grid_scaled)[:, 1] for model in mlp_models],
        axis=0,
    )
    is_retained = grid_classifier_probabilities >= 0.5

    pred_frac_grid = np.zeros(len(grid_5d))
    if np.any(is_retained):
        predictions_grid_log = np.mean(
            [
                model.predict(A_scaler.transform(grid_5d[is_retained]))
                for model in mlpr_models
            ],
            axis=0,
        )
        pred_frac_grid[is_retained] = 10 ** predictions_grid_log

    pred_frac_grid = pred_frac_grid.reshape(PP.shape)

    cf = ax2.contourf(PP, MM, pred_frac_grid, levels=20, cmap="viridis")
    plt.colorbar(cf, ax=ax2, label="Predicted Final Envelope Fraction")

    ax2.set_xscale("log")
    ax2.set_xlabel("Orbital Period (days)")
    ax2.set_ylabel("Stellar Mass ($M_\\odot$)")
    ax2.set_title("Two-Stage Emulator vs. Simulation Data")

    plt.tight_layout()
    #plt.show()
    """


    #diagnostic
    # --- 6. Stage 2 Tail-Error Diagnostics ---
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    feature_names = [
        "log10_Period",
        "Stellar_Mass",
        "M_core (linear)",
        "rho",
        "log10_X_int",
        "Core_Radius (linear)",
        "log_v_esc",
        "log_T_eq",
        "log_F_XUV",
        "log_Psi",
    ]

    probs_retained = class_probabilities[Y_test == 1]
    delta_true = B_test_log - A_test[:, 4]
    p95_thresh = np.percentile(rel_err, 95)
    worst_mask = rel_err >= p95_thresh

    print("\n================ STAGE 2 DIAGNOSTICS ================")
    print(
        f"Unphysical growth clipped (pred_delta > 0): "
        f"{np.sum(predictions_r_delta > 0)} / {len(predictions_r_delta)} "
        f"({np.mean(predictions_r_delta > 0):.2%})"
    )

    # 1. Error broken down by true final envelope fraction (checks the 1e-3 cliff)
    print("\n[1] Relative error by True Final Envelope Fraction (Y_frac):")
    frac_bins = [(X_STRIP_FLOOR, 1e-4), (1e-4, 3e-3), (3e-3, 1e-2), (1e-2, 5e-2), (5e-2, 2e-1), (2e-1, 1.0)]
    for lo, hi in frac_bins:
        m = (B_test >= lo) & (B_test < hi)
        if np.any(m):
            share_of_worst = np.sum(m & worst_mask) / np.sum(worst_mask)
            print(
                f"  [{lo:6.0e}, {hi:6.0e}) | n={np.sum(m):5d} | "
                f"med={np.median(rel_err[m]):6.2%} | p95={np.percentile(rel_err[m], 95):6.2%} | "
                f"share of worst 5%: {share_of_worst:5.1%}"
            )

    # 2. Error broken down by Stage 1 boundary confidence P(retained)
    print("\n[2] Relative error by Stage 1 P(retained):")
    prob_bins = [(0.0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.0001)]
    for lo, hi in prob_bins:
        m = (probs_retained >= lo) & (probs_retained < hi)
        if np.any(m):
            share_of_worst = np.sum(m & worst_mask) / np.sum(worst_mask)
            print(
                f"  [{lo:4.2f}, {min(hi, 1.0):4.2f}) | n={np.sum(m):5d} | "
                f"med={np.median(rel_err[m]):6.2%} | p95={np.percentile(rel_err[m], 95):6.2%} | "
                f"share of worst 5%: {share_of_worst:5.1%}"
            )

    # 3. Error across the rho = 0 ice/rock core-radius transition
    print("\n[3] Relative error by core composition regime (rho):")
    rho_vals = A_test[:, 3]
    rho_slices = [
        ("Ice-rich (rho < -0.05) ", rho_vals < -0.05),
        ("Kink    (|rho| <= 0.05)", np.abs(rho_vals) <= 0.05),
        ("Rocky   (rho >  0.05)  ", rho_vals > 0.05),
    ]
    for label, m in rho_slices:
        if np.any(m):
            print(
                f"  {label} | n={np.sum(m):5d} | "
                f"med={np.median(rel_err[m]):6.2%} | p95={np.percentile(rel_err[m], 95):6.2%}"
            )

    # 4. Spearman rank correlation of relative error with every input & physics axis
    print("\n[4] Spearman correlation with relative error (sorted by |r|):")
    diag_cols = {
        **{name: A_test[:, i] for i, name in enumerate(feature_names)},
        "Y_frac_true": B_test,
        "delta_log10_X": delta_true,
        "P_retained": probs_retained,
    }
    corrs = [
        (name, float(spearmanr(vals, rel_err).statistic))
        for name, vals in diag_cols.items()
    ]
    corrs.sort(key=lambda item: abs(item[1]), reverse=True)
    for name, r in corrs:
        print(f"  {name:15s}: r = {r:+.3f}")

    # 5. Top 10 worst individual test points
    print("\n[5] Top 10 worst Stage 2 predictions:")
    worst_idx = np.argsort(rel_err)[-10:][::-1]
    worst_df = pd.DataFrame(
        {
            "Period": 10 ** A_test[worst_idx, 0],
            "M_star": A_test[worst_idx, 1],
            "M_core (linear)": A_test[worst_idx, 2],
            "Core_Radius (linear)": A_test[worst_idx, 5],
            "rho": A_test[worst_idx, 3],
            "X_int": 10 ** A_test[worst_idx, 4],
            "Y_true": B_test[worst_idx],
            "Y_pred": predictions_r[worst_idx],
            "rel_err_%": 100.0 * rel_err[worst_idx],
            "P_ret": probs_retained[worst_idx],
        }
    )
    print(worst_df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # 6. 6-panel visual check saved to disk
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=True)
    rel_err_pct = np.clip(100.0 * rel_err, 1e-3, None)

    plot_specs = [
        (B_test, "True Final Envelope Fraction $Y_{\\mathrm{frac}}$", True),
        (-delta_true, "Envelope Lost ($-\\Delta \\log_{10} X$, dex)", False),
        (A_test[:, 2], "$M_{\\mathrm{core}}$ ($M_\\oplus$)", False),
        (A_test[:, 3], "Core Composition ($\\rho$)", False),
        (A_test[:, 9], "$\\log_{10} \\Psi$", False),
        (np.clip(1.0 - probs_retained, 1e-6, 1.0), "$1 - P(\\mathrm{retained})$ (boundary distance)", True),
    ]

    for ax, (x_vals, xlabel, log_x) in zip(axes.ravel(), plot_specs):
        ax.scatter(x_vals[~worst_mask], rel_err_pct[~worst_mask], s=4, alpha=0.2, color="tab:blue")
        ax.scatter(x_vals[worst_mask], rel_err_pct[worst_mask], s=8, alpha=0.6, color="tab:red", label="Worst 5%")
        ax.axhline(100.0 * p95_thresh, color="black", linestyle="--", linewidth=1.0)
        if log_x:
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.grid(True, which="both", alpha=0.2)

    axes[0, 0].set_ylabel("Relative Error (%)")
    axes[1, 0].set_ylabel("Relative Error (%)")
    axes[0, 0].legend(loc="upper right")
    fig.suptitle(
        f"Stage 2 Relative Error Diagnostics (med={np.median(rel_err):.2%}, p95={p95_thresh:.2%})"
    )
    fig.tight_layout()
    fig.savefig("evolution_model/stage2_diagnostics.png", dpi=200)
    plt.close(fig)
    print("\nSaved diagnostic plot to evolution_model/stage2_diagnostics.png")



if __name__ == "__main__":
    train_and_evaluate()
