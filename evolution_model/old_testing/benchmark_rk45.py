"""Benchmark legacy mass_fraction_evolver.RK45_driver vs. unified PhotoevapEmulator."""

from __future__ import annotations

from pathlib import Path
import sys
from time import perf_counter

import numpy as np

# Auto-locate evolution_model/ whether saved inside it or one level above
_THIS_DIR = Path(__file__).resolve().parent
EVO_DIR = _THIS_DIR if (_THIS_DIR / "mass_fraction_evolver.py").exists() else _THIS_DIR / "evolution_model"
if str(EVO_DIR) not in sys.path:
    sys.path.insert(0, str(EVO_DIR))

import mass_fraction_evolver  # noqa: E402
from unified_emulator import PhotoevapEmulator  # noqa: E402

# =============================================================================
# SETTINGS
# =============================================================================
NPZ_PATH = EVO_DIR / "NA_training_data_5D_logwarped.npz"
N_PLANETS = 200               # Increase to 500-1000 if fast; keep small first
SEED = 42

t_start = 10.0
t_stop = 5000.0
initial_KH_timescale = 100.0
USE_LCORE = True
USE_AIOLOS = True             # Set False for strict apples-to-apples match to NA_unified_emulator.pt
RETURN_HISTORY = True         # True = full track; False = endpoint only


def main() -> None:
    npz = np.load(NPZ_PATH)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(npz["params"]), size=N_PLANETS, replace=False)
    params = np.asarray(npz["params"][idx], dtype=np.float64)
    is_str_true = np.asarray(npz["is_stripped"][idx], dtype=bool).ravel()

    # 1-planet warm-up so one-time Aiolos grid loading doesn't skew per-planet timing
    p0, ms0, mc0, rho0, x0 = params[0]
    t_warm = perf_counter()
    mass_fraction_evolver.RK45_driver(
        t_start=t_start,
        t_stop=t_stop,
        dt_try=0.001,
        accuracy=1e-5,
        initial_X=float(x0),
        composition=float(rho0),
        M_core=float(mc0),
        period=float(p0),
        M_star=float(ms0),
        smet=0.0,
        initial_KH_timescale=initial_KH_timescale,
        return_history=RETURN_HISTORY,
        use_Lcore=USE_LCORE,
        use_aiolos=USE_AIOLOS,
    )
    print(f"Warm-up call (incl. table/grid load): {perf_counter() - t_warm:.3f} s")

    # Timed RK45 loop
    times_s = np.empty(N_PLANETS, dtype=np.float64)
    n_steps = np.empty(N_PLANETS, dtype=np.int64)

    t_all0 = perf_counter()
    for i in range(N_PLANETS):
        period, m_star, m_core, composition, initial_X = params[i]
        t0 = perf_counter()
        out = mass_fraction_evolver.RK45_driver(
            t_start=t_start,
            t_stop=t_stop,
            dt_try=0.001,
            accuracy=1e-5,
            initial_X=float(initial_X),
            composition=float(composition),
            M_core=float(m_core),
            period=float(period),
            M_star=float(m_star),
            smet=0.0,
            initial_KH_timescale=initial_KH_timescale,
            return_history=RETURN_HISTORY,
            use_Lcore=USE_LCORE,
            use_aiolos=USE_AIOLOS,
        )
        times_s[i] = perf_counter() - t0
        n_steps[i] = len(out[0]) if RETURN_HISTORY else 1
    total_rk45 = perf_counter() - t_all0

    mean_ms = 1e3 * total_rk45 / N_PLANETS
    ret_ms = 1e3 * np.mean(times_s[~is_str_true]) if np.any(~is_str_true) else float("nan")
    str_ms = 1e3 * np.mean(times_s[is_str_true]) if np.any(is_str_true) else float("nan")

    print(
        f"\n=== LEGACY RK45_driver (N={N_PLANETS}, use_aiolos={USE_AIOLOS}, "
        f"return_history={RETURN_HISTORY}) ==="
    )
    print(f"  Total time      : {total_rk45:.3f} s ({N_PLANETS / total_rk45:.2f} planets/s)")
    print(f"  Mean / planet   : {mean_ms:.3f} ms ({1e3 * mean_ms:,.1f} us/planet)")
    print(
        f"  Median / p95    : {1e3 * np.median(times_s):.3f} ms / "
        f"{1e3 * np.percentile(times_s, 95):.3f} ms"
    )
    print(
        f"  Retained vs Str : {ret_ms:.3f} ms (n={int((~is_str_true).sum())}) | "
        f"{str_ms:.3f} ms (n={int(is_str_true.sum())})"
    )
    if RETURN_HISTORY:
        print(f"  Mean RK45 pts   : {np.mean(n_steps):.1f} points/track")

    # Side-by-side comparison against the new unified PyTorch emulator (10k batch amortized)
    emu = PhotoevapEmulator(mode="hybrid")
    idx_10k = rng.choice(len(npz["params"]), size=10_000, replace=False)
    p10 = np.asarray(npz["params"][idx_10k], dtype=np.float64)
    ages_10k = rng.uniform(50.0, 4500.0, size=10_000)
    t_grid = np.geomspace(t_start, t_stop, 128)

    # Warm-up Numba + PyTorch
    emu.predict_at_age(p10[:64, 0], p10[:64, 1], p10[:64, 2], p10[:64, 3], p10[:64, 4], ages_10k[:64])

    t0 = perf_counter()
    emu.predict_tracks(p10[:, 0], p10[:, 1], p10[:, 2], p10[:, 3], p10[:, 4], t_grid)
    emu_trk_us = 1e6 * (perf_counter() - t0) / 10_000.0

    t0 = perf_counter()
    emu.predict_at_age(p10[:, 0], p10[:, 1], p10[:, 2], p10[:, 3], p10[:, 4], ages_10k)
    emu_age_us = 1e6 * (perf_counter() - t0) / 10_000.0

    rk45_us = 1e6 * total_rk45 / N_PLANETS
    print("\n=== SPEEDUP vs. PhotoevapEmulator (mode='hybrid', auto R_init, 10k batch) ===")
    print(f"  Emulator 128-pt track : {emu_trk_us:6.1f} us/planet  ->  {rk45_us / emu_trk_us:,.0f}x faster")
    print(f"  Emulator single age   : {emu_age_us:6.1f} us/planet  ->  {rk45_us / emu_age_us:,.0f}x faster")


if __name__ == "__main__":
    main()