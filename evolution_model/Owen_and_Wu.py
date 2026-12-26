import joblib
import mass_fraction_evolver
import matplotlib.pyplot as plt
import numpy as np
import constants as const

# Change these to evolve a different planet.
t_start = const.t_start    # age at the start of the integration, Myr
t_stop = const.t_stop      # age at the end, Myr



initial_KH_timescale = const.tkh  # early cooling time of the envelope, Myr



def run_sim(P, M_s, Z, M_c, rho, X_int):
    t_myr, envelope_fraction, radius_earth = mass_fraction_evolver.RK45_driver(
        t_start=t_start,
        t_stop=t_stop,
        dt_try= 0.001,           # first trial timestep, Myr
        accuracy=1e-5,             # relative tolerance of the adaptive stepper
        initial_X= X_int,           # initial envelope mass fraction
        composition=rho,            # core iron mass fraction (Fortney et al. 2007)
        M_core=M_c,                 # core mass, Earth masses
        period=P,
        M_star=M_s,                 # stellar mass, solar masses
        smet=Z,                  # stellar metallicity; unused with the default luminosity
        initial_KH_timescale=initial_KH_timescale,
        return_history=True,       # return the time series, not only the final state
        use_Lcore=True,            # include the luminosity of the cooling core
        use_aiolos=True,           # mass-loss rates from the Aiolos hydrodynamic grid
    )
    return t_myr, envelope_fraction, radius_earth



P = 50
M_s =1.3
Z = 0
M_c = 7
rho = 0
X_int = np.logspace(-3.5, -0.3, 15)


simulation_final_fracs = []
for X_i in X_int:
    t, X, Y  = run_sim(P, M_s, Z, M_c, rho, X_i)
    simulation_final_fracs.append(X[-1])
    t = np.array(t) * 1e6
    plt.plot(t, X)
    



#check against the MLPR emulator

bundle = joblib.load("evolution_model/FIVE_two_stage_emulator.joblib")
clf_scaler = bundle["clf_scaler"]
clf_ensemble = bundle["clf_ensemble"]
reg_scaler = bundle["reg_scaler"]
reg_ensemble = bundle["reg_ensemble"]
stripped_reg_scaler = bundle.get("stripped_reg_scaler")
stripped_reg_ensemble = bundle.get("stripped_reg_ensemble")


def _five_d_features(period, mass, m_core, rho, x_int):
    period, mass, m_core, rho, x_int = np.broadcast_arrays(
        np.asarray(period, dtype=np.float64),
        np.asarray(mass, dtype=np.float64),
        np.asarray(m_core, dtype=np.float64),
        np.asarray(rho, dtype=np.float64),
        np.asarray(x_int, dtype=np.float64),
    )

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
    equilibrium_temperature = mass**1.125 * semi_major_axis**(-0.5)
    t_sat = 100.0 / mass
    t_1 = np.minimum(t_start, t_sat)
    t_2 = np.maximum(t_start, t_sat)
    t_3 = np.maximum(t_stop, t_sat)
    f_xuv = (
        mass**0.5
        * (
            (t_2 - t_1)
            + (t_sat / 0.3)
            * ((t_2 / t_sat) ** (-0.3) - (t_3 / t_sat) ** (-0.3))
        )
        / semi_major_axis**2
    )
    eta = (10**log_v_esc) ** (-0.42)
    psi = eta * core_radius**3 * f_xuv / (m_core**2 * x_int)

    X_new = np.column_stack(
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
    return x_int, X_new


def MLPR_predict_envelope(period, mass, m_core, rho, x_int):
    x_int, X_new = _five_d_features(period, mass, m_core, rho, x_int)
    X_scaled = clf_scaler.transform(X_new)
    retained_probability = np.mean(
        [model.predict_proba(X_scaled)[:, 1] for model in clf_ensemble],
        axis=0,
    )
    is_retained = retained_probability >= 0.5
    
    pred = np.zeros(len(X_new), dtype=np.float64)
    if np.any(is_retained):
        X_reg_scaled = reg_scaler.transform(X_new[is_retained])
        pred_delta = np.mean(
            [model.predict(X_reg_scaled) for model in reg_ensemble],
            axis=0,
        )
        if pred_delta.ndim == 2:
            pred_delta = pred_delta[:, 0]
        pred[is_retained] = 10 ** (
            np.log10(x_int[is_retained]) + np.minimum(pred_delta, 0.0)
        )
    return pred


def MLPR_predict_stripped(period, mass, m_core, rho, x_int):
    """Predict outputs for inputs already identified as physically stripped."""
    if stripped_reg_scaler is None or not stripped_reg_ensemble:
        raise ValueError("The emulator bundle has no stripped-planet regressor")
    _, X_new = _five_d_features(period, mass, m_core, rho, x_int)
    X_scaled = stripped_reg_scaler.transform(X_new)
    predicted_targets = np.mean(
        [model.predict(X_scaled) for model in stripped_reg_ensemble],
        axis=0,
    )
    predicted_log_t_strip = np.clip(
        predicted_targets[:, 0],
        np.log10(t_start),
        np.log10(t_stop),
    )
    predicted_t_strip = 10 ** predicted_log_t_strip
    predicted_final_radius = 10 ** predicted_targets[:, 1]
    return predicted_t_strip, predicted_final_radius


n = len(X_int)
final_fracs = MLPR_predict_envelope(
    np.full(n, P),
    np.full(n, M_s),
    np.full(n, M_c),
    np.full(n, rho),
    X_int,
)
print("MLPR predictions:", final_fracs)

# Clamp 0.0 (stripped) to the physical floor for the log y-axis.
final_fracs_plot = np.maximum(final_fracs, const.Floor)
simulation_final_fracs_plot = np.maximum(simulation_final_fracs, const.Floor)

# Connect each simulated final value to its emulator prediction.
plt.vlines(
    np.full(n, t_stop * 1e6),
    np.minimum(simulation_final_fracs_plot, final_fracs_plot),
    np.maximum(simulation_final_fracs_plot, final_fracs_plot),
    color="0.45",
    alpha=0.6,
    linewidth=1.2,
    label="Simulation-to-emulator gap",
    zorder=8,
)
for simulation_value, prediction_value in zip(
    simulation_final_fracs_plot, final_fracs_plot
):
    if simulation_value != prediction_value:
        plt.annotate(
            "",
            xy=(t_stop * 1e6, prediction_value),
            xytext=(t_stop * 1e6, simulation_value),
            arrowprops={
                "arrowstyle": "->",
                "color": "0.45",
                "alpha": 0.8,
                "linewidth": 1.2,
                "mutation_scale": 10,
            },
            zorder=8,
        )

plt.scatter(
    np.full(n, t_stop * 1e6),
    simulation_final_fracs_plot,
    marker="o",
    facecolors="white",
    edgecolors="black",
    s=35,
    zorder=9,
    label="Simulation final value",
)

plt.scatter(
    np.full(n, t_stop * 1e6),
    final_fracs_plot,
    marker="x",
    color="red",
    s=40,
    zorder=10,
    label="MLPR emulator",
)

median_log_error = np.median(
    np.abs(np.log10(final_fracs_plot / simulation_final_fracs_plot))
)
plt.text(
    0.02,
    0.03,
    f"Median absolute log error: {median_log_error:.3f} dex",
    transform=plt.gca().transAxes,
    fontsize=9,
    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
)

plt.xscale("log")
plt.yscale("log")
plt.axhline(
    const.Floor,
    color="0.5",
    linestyle="--",
    linewidth=1.0,
    label="Stripped floor",
)
plt.xlabel("Time [yrs]")
plt.ylabel("Envelope Mass Fraction")
plt.xlim(5e6, 8e9)   # Extended past 5e9 so markers aren't clipped
plt.ylim(0.8 * const.Floor, 1)
plt.title("Owen and Wu fig.2")
plt.legend()
plt.show()