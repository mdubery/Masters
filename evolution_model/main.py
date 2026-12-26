"""Evolve one planet and plot its transit radius and envelope mass fraction.

Run from this directory:

    python main.py

Time is in megayears. The envelope mass fraction is X = M_envelope / M_core.
The radius is the optical transit radius, in Earth radii.
"""

import matplotlib.pyplot as plt
import constants as const
import mass_fraction_evolver


# Change these to evolve a different planet.
t_start = const.t_start                # age at the start of the integration, Myr
t_stop = const.t_stop                # age at the end, Myr
initial_X = 0.012               # initial envelope mass fraction
composition = 0.738             # core iron mass fraction (Fortney et al. 2007)
M_core = 0.622                  # core mass, Earth masses
period = 58.38                  # orbital period, days
M_star = 0.524                 # stellar mass, solar masses
initial_KH_timescale = const.tkh  # early cooling time of the envelope, Myr

t_myr, envelope_fraction, radius_earth = mass_fraction_evolver.RK45_driver(
    t_start=t_start,
    t_stop=t_stop,
    dt_try=0.001,              # first trial timestep, Myr
    accuracy=1e-5,             # relative tolerance of the adaptive stepper
    initial_X=initial_X,
    composition=composition,
    M_core=M_core,
    period=period,
    M_star=M_star,
    smet=0.0,                  # stellar metallicity; unused with the default luminosity
    initial_KH_timescale=initial_KH_timescale,
    return_history=True,       # return the time series, not only the final state
    use_Lcore=True,            # include the luminosity of the cooling core
    use_aiolos=True,           # mass-loss rates from the Aiolos hydrodynamic grid
)


print(f"envelope_fraction", envelope_fraction)
print(f"time [Myr]", t_myr)

t_sat = 100 * (M_star**(-1.0))

fig, axes = plt.subplots(2, 1, sharex=True, figsize=(6.0, 6.5))
axes[0].plot(t_myr, radius_earth, color="0.15")
axes[0].set_ylabel(r"Transit radius [$R_\oplus$]")
axes[1].plot(t_myr, envelope_fraction, color="0.15")
axes[1].set_ylabel("Envelope mass fraction")
axes[1].set_xlabel("Time [Myr]")
axes[1].set_xscale("log")
axes[1].set_yscale("log")
axes[0].axvline(t_sat * (M_star**(-1.0)), color="0.5", linestyle="--")
axes[1].axvline(t_sat * (M_star**(-1.0)), color="0.5", linestyle="--")
fig.tight_layout()
plt.show()
