import multiprocessing as mp
import os
from pathlib import Path
from time import time

import constants as const
import filtering
import mass_fraction_evolver
import numpy as np
from pebble import ProcessExpired, ProcessPool
from scipy.stats import qmc
from track_rescaling import rescale_track

# Physics flags — ensure these match your target regime (e.g., OW17 vs. Aiolos+Lcore)
t_start = const.t_start              # Myr
t_stop = const.t_stop                # Myr
initial_KH_timescale = const.tkh     # Myr
use_Lcore = True
use_aiolos = False ###############

# Stripping thresholds (mirrored from mass_fraction_evolver)
ATMOSPHERE_FLOOR = mass_fraction_evolver.ATMOSPHERE_FLOOR
STRIPPED_THRESHOLD = mass_fraction_evolver.STRIPPED_ATMOSPHERE_THRESHOLD

# Normalized log-time grid tau in [0, 1]
N_TAU = 128
TAU_GRID = np.linspace(0.0, 1.0, N_TAU)


def sobol_sample_5d(n_samples: int, start_idx: int = 0, seed: int = 42) -> np.ndarray:
    """Generate 5D Sobol samples: (Period, M_star, M_core, rho, X_int)."""
    sampler = qmc.Sobol(d=5, scramble=True, seed=seed)
    if start_idx > 0:
        sampler.fast_forward(start_idx)
    unit_samples = sampler.random(n=n_samples)

    # [log10(P), M_star, M_core, rho, log10(X_int)]
    lower_bounds = const.lower_bounds
    upper_bounds = const.upper_bounds
    scaled = qmc.scale(unit_samples, lower_bounds, upper_bounds)

    periods = 10.0 ** scaled[:, 0]
    stellar_masses = scaled[:, 1]
    m_cores = scaled[:, 2]
    rhos = scaled[:, 3]
    x_ints = 10.0 ** scaled[:, 4]

    return np.column_stack((periods, stellar_masses, m_cores, rhos, x_ints))


def extract_and_warp_track(
    t_arr: np.ndarray,
    X_arr: np.ndarray,
    Rtr_arr: np.ndarray,
    initial_X: float,
    R_core: float,
) -> tuple[bool, float, np.ndarray, np.ndarray, np.ndarray]:
    """Find the stripping time and resample the normalized track.

    Stripped tracks are normalized to the inferred stripping state
    (t_strip, Stripping_Threshold, R_core). Retained tracks are normalized to
    their final history sample. The normalized track is sampled on TAU_GRID,
    then converted back to physical X and radius values.
    """
    # Case 1: Already at or below the stripping threshold at t_start
    if X_arr[0] <= STRIPPED_THRESHOLD:
        return (
            True,
            float(t_start),
            np.full(N_TAU, t_start, dtype=np.float64),
            np.full(N_TAU, ATMOSPHERE_FLOOR, dtype=np.float64),
            np.full(N_TAU, R_core, dtype=np.float64),
        )

    stripped_indices = np.where(X_arr <= STRIPPED_THRESHOLD)[0]

    # Case 2: Stripped mid-run
    if len(stripped_indices) > 0:
        is_stripped = True
        idx_clamp = int(stripped_indices[0])
        idx_prev = idx_clamp - 1

        t_prev, X_prev = t_arr[idx_prev], X_arr[idx_prev]
        t_clamp = t_arr[idx_clamp]

        # RK45_driver clamps X to ATMOSPHERE_FLOOR at t_clamp.
        # Interpolate in (ln t, ln X) to recover the STRIPPED_THRESHOLD crossing.
        if t_clamp > t_prev and X_prev > STRIPPED_THRESHOLD:
            denom = np.log(ATMOSPHERE_FLOOR) - np.log(X_prev)
            w = (np.log(STRIPPED_THRESHOLD) - np.log(X_prev)) / denom
            w = float(np.clip(w, 0.0, 1.0))
            t_strip = float(np.exp((1.0 - w) * np.log(t_prev) + w * np.log(t_clamp)))
        else:
            t_strip = float(t_prev)

        if t_strip <= t_start:
            return (
                True,
                float(t_start),
                np.full(N_TAU, t_start, dtype=np.float64),
                np.full(N_TAU, ATMOSPHERE_FLOOR, dtype=np.float64),
                np.full(N_TAU, R_core, dtype=np.float64),
            )

    # Case 3: Retained envelope through t_stop
    else:
        is_stripped = False
        t_strip = np.nan

    t_rescale, tau_raw, X_re, R_re, _ = rescale_track(
        t_arr,
        X_arr,
        Rtr_arr,
        initial_X,
        t_strip,
        t_start,
        STRIPPED_THRESHOLD,
        R_core,
    )

    t_end = t_strip if is_stripped else float(t_rescale[-1])
    X_end = STRIPPED_THRESHOLD if is_stripped else float(X_arr[-1])
    R_end = R_core if is_stripped else float(Rtr_arr[-1])

    if is_stripped:
        tau_raw = np.append(tau_raw, 1.0)
        X_re = np.append(X_re, 0.0)
        R_re = np.append(R_re, 0.0)

    X_re_warped = np.interp(TAU_GRID, tau_raw, X_re)
    R_re_warped = np.interp(TAU_GRID, tau_raw, R_re)

    t_warped = t_start * ((t_end / t_start) ** TAU_GRID)
    X_warped = X_end * np.exp(
        X_re_warped * np.log(initial_X / X_end)
    )
    Rtr_warped = R_end + R_re_warped * (Rtr_arr[0] - R_end)

    return is_stripped, t_strip, t_warped, X_warped, Rtr_warped


def run_single(params):
    """Worker function executed across CPU cores."""
    P, M_s, M_c, rho, X_int = params
    try:
        res = mass_fraction_evolver.RK45_driver(
            t_start=const.t_start,
            t_stop=const.t_stop,
            dt_try=const.dt_try,
            accuracy=const.accuracy,
            initial_X=X_int,
            composition=rho,
            M_core=M_c,
            period=P,
            M_star=M_s,
            smet=0.0,  # Required positional arg; ignored when MIST_interp=False
            initial_KH_timescale=const.tkh,
            return_history=True,
            use_Lcore=use_Lcore,
            use_aiolos=use_aiolos,
        )

        # Solver returns 2-tuple (0.0, 0.0) on failure even when return_history=True
        if not isinstance(res, tuple) or len(res) != 3:
            return None

        t_arr = np.asarray(res[0], dtype=np.float64)
        X_arr = np.asarray(res[1], dtype=np.float64)
        Rtr_arr = np.asarray(res[2], dtype=np.float64)

        if len(t_arr) == 0 or Rtr_arr[0] <= 0.0:
            return None

        R_core = float(mass_fraction_evolver.calculate_R_core(rho, M_c))
        is_stripped, t_strip, t_warped, X_warped, Rtr_warped = extract_and_warp_track(
            t_arr, X_arr, Rtr_arr, X_int, R_core
        )

        return (
            np.array([P, M_s, M_c, rho, X_int], dtype=np.float64),
            R_core,
            is_stripped,
            t_strip,
            t_warped,
            X_warped,
            Rtr_warped,
        )
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


if __name__ == "__main__":
    start_time = time()

    N = 2**19  # 1,024 samples for PoC; scale up once basis functions are selected
    start_idx = 2**18
    samples = filtering.generate_filtered_sobol_samples(N, start_idx, seed=42)
    n_samples = len(samples)

    output_file = Path(__file__).parent / "NA_training_data_5D_logwarped.npz"

    n_workers = min(os.cpu_count() or 4, 32)
    batch_size = max(1, n_workers * 40)

    params_list = []
    rcore_list = []
    stripped_list = []
    tstrip_list = []
    twarped_list = []
    Xwarped_list = []
    Rwarped_list = []

    completed = 0
    failed = 0

    with ProcessPool(
        max_workers=n_workers,
        context=mp.get_context("spawn"),
    ) as pool:
        i = 0
        for batch_start in range(0, n_samples, batch_size):
            batch = samples[batch_start:batch_start + batch_size]
            future = pool.map(run_single, batch, timeout=30.0, chunksize=1)
            iterator = future.result()

            while True:
                try:
                    result = next(iterator)
                except StopIteration:
                    break
                except TimeoutError:
                    i += 1
                    failed += 1
                except ProcessExpired as e:
                    i += 1
                    failed += 1
                    print(f"Worker process expired: {e}")
                except Exception as e:  # noqa: BLE001
                    i += 1
                    failed += 1
                    print(f"Worker error: {e}")
                else:
                    i += 1
                    if result is None:
                        failed += 1
                    elif isinstance(result, str):
                        failed += 1
                        print(result)
                    else:
                        p_vec, r_core, is_str, t_str, t_w, X_w, R_w = result
                        params_list.append(p_vec)
                        rcore_list.append(r_core)
                        stripped_list.append(is_str)
                        tstrip_list.append(t_str)
                        twarped_list.append(t_w)
                        Xwarped_list.append(X_w)
                        Rwarped_list.append(R_w)
                        completed += 1

                if i % 256 == 0 or i == n_samples:
                    elapsed = time() - start_time
                    print(
                        f"{100 * i / n_samples:5.1f}% ({i}/{n_samples}) | "
                        f"Saved: {completed} | Failed: {failed} | {elapsed:.1f}s"
                    )

    np.savez_compressed(
        output_file,
        tau=TAU_GRID,
        params=np.asarray(params_list, dtype=np.float64),
        R_core=np.asarray(rcore_list, dtype=np.float64),
        is_stripped=np.asarray(stripped_list, dtype=bool),
        t_strip=np.asarray(tstrip_list, dtype=np.float64),
        t_warped=np.asarray(twarped_list, dtype=np.float64),
        X_warped=np.asarray(Xwarped_list, dtype=np.float64),
        Rtr_warped=np.asarray(Rwarped_list, dtype=np.float64),
    )

    print(f"Saved {completed} warped tracks to {output_file} in {time() - start_time:.2f}s.")