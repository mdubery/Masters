import csv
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

# Physics flags — ensure these match your target regime (e.g., OW17 vs. Aiolos+Lcore)
t_start = const.t_start              # Myr
t_stop = const.t_stop                # Myr
initial_KH_timescale = const.tkh     # Myr
use_Lcore = True
use_aiolos = False #########
TASK_TIMEOUT_SECONDS = 120.0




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



def run_single(params):
    """Worker function executed across CPU cores."""
    P, M_s, M_c, rho, X_int = params
    try:
        # return_history=False calls the compiled fast_evolver extension.
        # Return order is (final_radius_earth, final_X, t_strip).
        radius_earth, envelope_fraction, t_strip = mass_fraction_evolver.RK45_driver(
            t_start=const.t_start,
            t_stop=const.t_stop,
            dt_try=const.dt_try,
            accuracy=const.accuracy,
            initial_X=X_int,
            composition=rho,
            M_core=M_c,
            period=P,
            M_star=M_s,
            smet=0.0,
            initial_KH_timescale=const.tkh,
            return_history=False,
            use_Lcore=use_Lcore,
            use_aiolos=False,
            return_t_strip=True,
            
        )
        # Skip failed integrations (solver returns zero radius on failure).
        if radius_earth <= 0.0:
            return None
        return (
            P, M_s, M_c, rho, X_int,
            envelope_fraction, radius_earth, t_strip,
        )
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


if __name__ == "__main__":
    start_time = time()

    N = 2**20
    start_idx = 0
    #samples = sobol_sample_5d(n_samples=N, start_idx=start_idx)
    samples = filtering.generate_filtered_sobol_samples(N, start_idx, seed=42)
    n_samples = len(samples)

    output_file = Path(__file__).parent / "NA_training_data_5D.csv"
    header = [
        "Period (days)",
        "Stellar Mass (M_sun)",
        "M_core",
        "rho",
        "X_int",
        "Final Envelope Fraction",
        "Final Radius (R_earth)",
        "t_strip (Myr)",
    ]

    def _has_current_schema(path):
        if not path.exists() or path.stat().st_size == 0:
            return False
        with path.open(newline="") as existing_file:
            return next(csv.reader(existing_file), []) == header

    file_exists = output_file.exists() and output_file.stat().st_size > 0
    if file_exists and not _has_current_schema(output_file):
        output_file = Path(__file__).parent / "training_data_5D_with_t_strip.csv"
        file_exists = output_file.exists() and output_file.stat().st_size > 0
        print(
            "Existing training_data_5D.csv uses the legacy schema; "
            f"writing t_strip data to {output_file.name}."
        )
    if file_exists and not _has_current_schema(output_file):
        with output_file.open(newline="") as existing_file:
            existing_header = next(csv.reader(existing_file), [])
        raise ValueError(f"{output_file} has an incompatible CSV header: {existing_header}")

    n_workers = min(os.cpu_count() or 4, 32)
    batch_size = max(1, n_workers * 40)

    completed = 0
    failed = 0

    with output_file.open(mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)

        with ProcessPool(
            max_workers=n_workers,
            context=mp.get_context("spawn"),
        ) as pool:
            i = 0
            for batch_start in range(0, n_samples, batch_size):
                batch = samples[batch_start:batch_start + batch_size]
                future = pool.map(
                    run_single,
                    batch,
                    timeout=TASK_TIMEOUT_SECONDS,
                    chunksize=1,
                )
                iterator = future.result()

                while True:
                    try:
                        result = next(iterator)
                    except StopIteration:
                        break
                    except TimeoutError:
                        i += 1
                        failed += 1
                        print(
                            "Worker task timed out after "
                            f"{TASK_TIMEOUT_SECONDS:g} seconds."
                        )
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
                            writer.writerow(result)
                            completed += 1

                    if i % 16384 == 0 or i == n_samples:
                        f.flush()
                        elapsed = time() - start_time
                        print(
                            f"{100 * i / n_samples:5.1f}% ({i}/{n_samples}) | "
                            f"Saved: {completed} | Failed: {failed} | {elapsed:.1f}s"
                        )

    print(f"Finished in {time() - start_time:.2f}s using {n_workers} workers.")