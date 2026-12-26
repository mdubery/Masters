import matplotlib.pyplot as plt
import constants as const
import mass_fraction_evolver
import numpy as np
from track_rescaling import rescale_track

X_int = 0.02
P = 20  
M_s = 1
M_c = 5
rho = 0

def t_sat(M_star): 
    """Return the saturation time of the stellar XUV flux, in Myr."""
    return 100 * (M_star**(-1.0))
    

# Fast final-state result.
rk_radius, rk_envelope_fraction, t_strip = mass_fraction_evolver.RK45_driver(
    t_start=const.t_start,
    t_stop=const.t_stop,
    dt_try=0.001,
    accuracy=1e-6,
    initial_X=X_int,
    composition=rho,
    M_core=M_c,
    period=P,
    M_star=M_s,
    smet=0.0,
    initial_KH_timescale=const.tkh,
    return_history=False,
    use_Lcore=True,
    use_aiolos=True,
    return_t_strip=True,
)

# History result for the plotted trajectories. Keep solver settings in sync
# with the fast call so their endpoints can be compared directly.
t_myr, envelope_fraction, radius_earth = mass_fraction_evolver.RK45_driver(
    t_start=const.t_start,
    t_stop=const.t_stop,
    dt_try=0.001,
    accuracy=1e-6,
    initial_X=X_int,
    composition=rho,
    M_core=M_c,
    period=P,
    M_star=M_s,
    smet=0.0,
    initial_KH_timescale=const.tkh,
    return_history=True,
    use_Lcore=True,
    use_aiolos=True,
)

t_myr = np.asarray(t_myr, dtype=np.float64)
envelope_fraction = np.asarray(envelope_fraction, dtype=np.float64)
radius_earth = np.asarray(radius_earth, dtype=np.float64)

t_rescale, T_re, X_re, R_re, t_strip_re = rescale_track(
    t_myr,
    envelope_fraction,
    radius_earth,
    X_int,
    t_strip,
    const.t_start,
    const.Stripping_Threshold,
    mass_fraction_evolver.calculate_R_core(rho, M_c),
)

fig, axes = plt.subplots(2, 2, sharex="col", figsize=(12, 7))
axes[0, 0].plot(t_myr, envelope_fraction, color="0.15", label="RK45 history")
axes[0, 0].scatter(
    const.t_stop,
    rk_envelope_fraction,
    color="tab:red",
    zorder=3,
    label="RK45 final-state result",
)
vline_saturation = t_sat(M_s)
axes[0, 0].set_ylabel("Envelope mass fraction, X")
axes[0, 0].set_title("Original coordinates")
axes[0, 0].set_yscale("log")
axes[0, 0].axhline(
    const.Stripping_Threshold,
    color="tab:red",
    linestyle=":",
    linewidth=1.5,
    label=f"Stripping threshold: {const.Stripping_Threshold:.1e}",
)
axes[1, 0].plot(t_myr, radius_earth, color="0.15", label="RK45 history")
axes[1, 0].scatter(
    const.t_stop,
    rk_radius,
    color="tab:red",
    zorder=3,
    label="RK45 final-state result",
)
axes[1, 0].set_ylabel(r"Transit radius [$R_\oplus$]")
axes[1, 0].set_xlabel("Time [Myr]")

axes[0, 1].plot(T_re, X_re, color="0.15", label="RK45 history")
if np.isfinite(t_strip) and len(T_re) >= 1:
    axes[0, 1].plot(
        [T_re[-1], 1.0],
        [X_re[-1], 0.0],
        color="tab:purple",
        linestyle=":",
        linewidth=1.5,
        label="Extrapolated to stripping threshold",
    )
    axes[0, 1].scatter(
        [T_re[-1]],
        [X_re[-1]],
        color="tab:purple",
        marker="x",
        s=55,
        linewidths=1.5,
        zorder=4,
        label="Extrapolation start",
    )
if not np.isfinite(t_strip):
    axes[0, 1].scatter(
        T_re[-1],
        np.log(rk_envelope_fraction / envelope_fraction[-1])
        / np.log(X_int / envelope_fraction[-1]),
        color="tab:red",
        zorder=3,
        label="RK45 final-state result",
    )
axes[0, 1].set_ylabel("Rescaled envelope fraction")
axes[0, 1].set_title("Rescaled coordinates")

axes[1, 1].plot(T_re, R_re, color="0.15", label="RK45 history")
if np.isfinite(t_strip) and len(T_re) >= 1:
    axes[1, 1].plot(
        [T_re[-1], 1.0],
        [R_re[-1], 0.0],
        color="tab:purple",
        linestyle=":",
        linewidth=1.5,
    )
    axes[1, 1].scatter(
        [T_re[-1]],
        [R_re[-1]],
        color="tab:purple",
        marker="x",
        s=55,
        linewidths=1.5,
        zorder=4,
    )
if not np.isfinite(t_strip):
    axes[1, 1].scatter(
        T_re[-1],
        (rk_radius - radius_earth[-1])
        / (radius_earth[0] - radius_earth[-1]),
        color="tab:red",
        zorder=3,
        label="RK45 final-state result",
    )
axes[1, 1].set_ylabel("Rescaled transit radius")
axes[1, 1].set_xlabel("Log-normalized time, T")
axes[1,1].set_xlim(-0.05, 1.05)
if np.isfinite(t_strip):
    for ax in axes[:, 0]:
        ax.axvline(
            t_strip,
            color="tab:blue",
            linestyle="--",
            label=f"Stripping time: {t_strip:.2f} Myr",
        )
    for ax in axes[:, 1]:
        ax.axvline(
            t_strip_re,
            color="tab:blue",
            linestyle="--",
            label=f"Stripping time: {t_strip_re:.2f}",
        )

for ax in axes[:, 0]:
    ax.axvline(
        vline_saturation,
        color="tab:orange",
        linestyle="--",
        linewidth=1.5,
        label=f"Saturation time: {vline_saturation:.2f} Myr",
    )
    ax.set_xscale("log")

vline_saturation_re = np.log(vline_saturation / const.t_start) / np.log(
    t_rescale[-1] / const.t_start
)
for ax in axes[:, 1]:
    ax.axvline(
        vline_saturation_re,
        color="tab:orange",
        linestyle="--",
        linewidth=1.5,
        label=f"Saturation time: {vline_saturation_re:.2f}",
    )

for ax in axes.flat:
    ax.legend()

fig.tight_layout()
plt.show()


