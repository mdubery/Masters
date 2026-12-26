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
EVAL_THRESH = 1e-3
TRAIN_REG_THRESH = 5.01e-4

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
    data = pd.read_npz('/home/matthew/Documents/Masters/code/Masters/evolution_model/NA_training_data_5D_logwarped_kuma3_linearR_weights.npz')

    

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

    Y_frac = data["Final Envelope Fraction"].to_numpy()
    Y = (Y_frac > EVAL_THRESH).astype(int)
    log_Y_frac = np.log10(Y_frac)
    Y_radius = data["Final Radius (R_earth)"].to_numpy(dtype=np.float64)
    log_Y_radius = np.log10(Y_radius)
    t_strip = data["t_strip (Myr)"].to_numpy(dtype=np.float64)

    retained_mask = Y_frac > EVAL_THRESH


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