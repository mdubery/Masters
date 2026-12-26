from __future__ import annotations

import mass_fraction_evolver
import numpy as np
import planet_structure
from constants import AU, G, M_sun, pi

# Match the exact integration settings you used to build training_data_5D_logwarped.npz
T_START = 10.0          # Myr (adjust to match your generator)
T_STOP = 5000.0         # Myr
DT_TRY = 0.1            # Myr
ACCURACY = 1e-4
SMET = 0.0
INIT_KH = 100.0         # Myr
USE_LCORE = True

# 4 representative severe-cliff planets from kink_root_cause.py
CASES = [
    ("BandA_idx902297", dict(period=8.49,   M_star=1.90,   M_core=4.94,   composition=+0.90,   initial_X=0.1167)),
    ("BandA_idx712125", dict(period=3.3092, M_star=1.5603, M_core=4.8670, composition=+0.7714, initial_X=0.096196)),
    ("Diag_idx340632",  dict(period=1.2682, M_star=1.3754, M_core=8.7934, composition=+0.3144, initial_X=0.19742)),
    ("BandB_idx34300",  dict(period=2.4751, M_star=1.7366, M_core=9.5261, composition=+0.0511, initial_X=0.15277)),
]


def trace_case(name: str, p: dict[str, float], use_aiolos: bool) -> None:
    # Wrap calculate_tX temporarily to count silent R_rcb == 0.0 failures during RK45 substeps
    orig_calc_tX = mass_fraction_evolver.calculate_tX
    stats = {"calls": 0, "zero_tX": 0}

    def wrapped_calc_tX(*args, **kwargs):
        stats["calls"] += 1
        val = orig_calc_tX(*args, **kwargs)
        if val == 0.0:
            stats["zero_tX"] += 1
        return val

    mass_fraction_evolver.calculate_tX = wrapped_calc_tX
    try:
        t_arr, X_arr, R_arr = mass_fraction_evolver.RK45_driver(
            t_start=T_START,
            t_stop=T_STOP,
            dt_try=DT_TRY,
            accuracy=ACCURACY,
            initial_X=p["initial_X"],
            composition=p["composition"],
            M_core=p["M_core"],
            period=p["period"],
            M_star=p["M_star"],
            smet=SMET,
            initial_KH_timescale=INIT_KH,
            return_history=True,
            MIST_interp=False,
            use_Lcore=USE_LCORE,
            use_aiolos=use_aiolos,
        )
    finally:
        mass_fraction_evolver.calculate_tX = orig_calc_tX

    t_arr = np.asarray(t_arr, dtype=np.float64)
    X_arr = np.asarray(X_arr, dtype=np.float64)
    R_arr = np.asarray(R_arr, dtype=np.float64)

    print(f"\n================ {name} | use_aiolos={use_aiolos} ================")
    if t_arr.size < 2:
        print(f"FAILED integration (len={t_arr.size}) | tX calls={stats['calls']}, zero_tX={stats['zero_tX']}")
        return

    logX = np.log10(np.maximum(X_arr, 1e-30))
    dlogX = np.diff(logX)
    worst = int(np.argmin(dlogX))
    print(
        f"Raw steps: {t_arr.size} | t: [{t_arr[0]:.3g}, {t_arr[-1]:.4g}] Myr | "
        f"X_end={X_arr[-1]:.3e} | max single-step drop: {-dlogX[worst]:.3f} dex at raw step {worst}->{worst+1} "
        f"| silent tX==0 substep hits: {stats['zero_tX']}/{stats['calls']}"
    )

    R_core = mass_fraction_evolver.calculate_R_core(p["composition"], p["M_core"])
    a = (((p["period"] * 86400.0) ** 2 * G * p["M_star"] * M_sun / (4 * pi * pi)) ** (1 / 3)) / AU

    lo = max(0, worst - 4)
    hi = min(t_arr.size, worst + 5)
    print(
        f"{'step':>4s} {'t(Myr)':>10s} {'dt(Myr)':>9s} {'log10X':>8s} {'R_tr(Re)':>9s} "
        f"{'R_rcb(Re)':>9s} {'tX_PE':>10s} {'tX_AIO':>10s} {'PE/AIO':>9s}"
    )
    for k in range(lo, hi):
        tk, Xk, Rk = float(t_arr[k]), float(X_arr[k]), float(R_arr[k])
        dtk = float(t_arr[k] - t_arr[k - 1]) if k > 0 else 0.0
        rcb_res = planet_structure.calculate_R_transit(
            tk, p["M_star"], SMET, a, p["M_core"], R_core, Xk,
            INIT_KH, 0.0, False, USE_LCORE, return_extra=True,
        )
        r_rcb_re = rcb_res[0] / mass_fraction_evolver.R_earth if rcb_res[0] > 0 else 0.0
        tX_pe = orig_calc_tX(
            tk, Xk, p["M_core"], p["M_star"], SMET, a, R_core,
            INIT_KH, Rk, False, USE_LCORE, use_aiolos=False,
        )
        tX_aio = (
            orig_calc_tX(
                tk, Xk, p["M_core"], p["M_star"], SMET, a, R_core,
                INIT_KH, Rk, False, USE_LCORE, use_aiolos=True,
            )
            if use_aiolos
            else np.nan
        )
        ratio = (tX_pe / tX_aio) if (use_aiolos and tX_aio > 0 and tX_pe > 0) else np.nan
        mark = " <-- JUMP" if k in (worst, worst + 1) else ""
        print(
            f"{k:4d} {tk:10.4f} {dtk:9.4f} {logX[k]:+8.3f} {Rk:9.3f} "
            f"{r_rcb_re:9.3f} {tX_pe:10.3e} {tX_aio:10.3e} {ratio:9.2e}{mark}"
        )


for name, params_dict in CASES:
    trace_case(name, params_dict, use_aiolos=True)
    trace_case(name, params_dict, use_aiolos=False)