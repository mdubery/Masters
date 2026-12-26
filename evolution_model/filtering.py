import constants as const
import numpy as np
from scipy.stats import qmc

N = 2**20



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

def calc_params(Period, Mass, M_core, rho, X_int):
        rho_array = np.asarray(rho, dtype=np.float64)
        M_core_array = np.asarray(M_core, dtype=np.float64)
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
        a = np.cbrt((Period / 365.25)**2 * Mass) # semi-major axis in AU
        T_eq = Mass ** 1.125 * a ** (-0.5) # equilibrium T in earth tempuratures  nb. uses M^4.5

        t_sat = 100/Mass
        t_1 = np.minimum(const.t_start, t_sat)
        t_2 = np.maximum(const.t_start, t_sat)
        t_3 = np.maximum(const.t_stop, t_sat)

        F_XUV = (Mass**0.5) * ((t_2 - t_1) + (t_sat / 0.3) * (((t_2 / t_sat)**(-0.3)) - ((t_3 / t_sat)**(-0.3)))) / (a**2)
        # this needs to be rewritten something with hypergeometric functions with new saturation model, but this is good enough for now
        eta = (10**log_v_esc)**(-0.42)

        Psi = eta * Core_Radius**3 * F_XUV / ( M_core**2 * X_int )
        log_T_eq = np.log10(T_eq)
        log_F_XUV = np.log10(F_XUV)
        log_Psi = np.log10(Psi)

        X = np.column_stack((np.log10(Period), Mass, M_core, rho, np.log10(X_int), Core_Radius, log_v_esc, log_T_eq, log_F_XUV, log_Psi))

        return X

# filter out unphysical bounds from a sobol sample


#envelope must be smaller than bondi radius

# lambda core = GM_c m_H/k_b T_eq R_core < 5 
def lambda_param(T_eq, R_core, M_core):
    L = const.G * M_core * const.M_earth * const.m_H / (const.k_B * T_eq * R_core * const.R_earth)
    L = L/5
    return L # valid if lambda > 1.0

# core smaller than roche radius
#envelope smaller than hills sphere
def roche_param(R_core, Period, Mass_c, X_int):
    R = 2* np.cbrt( ((R_core * const.R_earth)**3 * 12 * np.pi**2 )/ (const.G * Mass_c* (1+X_int) * const.M_earth * (Period *const.day)**2) )
    return R # valid if roche < 1.0

def T_eq_param(T_eq):
    T = T_eq / 2500.0
    return T # valid if T < 1.0

def filter_samples(Period, Mass, M_core, rho, X_int, core_radius, log_v_esc, log_T_eq, log_F_XUV, log_Psi):
    lambda_filter = lambda_param(10**log_T_eq * const.T_eq_earth, core_radius, M_core) > 1.0
    roche_filter = roche_param(core_radius, Period, M_core, X_int) < 1.0
    T_eq_filter = T_eq_param(10**log_T_eq* const.T_eq_earth) < 1.0



    combined_filter = lambda_filter & roche_filter & T_eq_filter

    return combined_filter

def generate_filtered_sobol_samples(N_2, N_1, seed):
    sobol_samples = sobol_sample_5d(N_2, N_1, seed)
    Period = sobol_samples[:, 0]
    Stellar_Mass = sobol_samples[:, 1]
    M_core = sobol_samples[:, 2]
    rho = sobol_samples[:, 3]
    X_int = sobol_samples[:, 4]

    calculated_params = calc_params(Period, Stellar_Mass, M_core, rho, X_int)
    core_radius = calculated_params[:, 5]
    log_v_esc = calculated_params[:, 6]
    log_T_eq = calculated_params[:, 7]
    log_F_XUV = calculated_params[:, 8]
    log_Psi = calculated_params[:, 9]

    valid_filter = filter_samples(Period, Stellar_Mass, M_core, rho, X_int, core_radius, log_v_esc, log_T_eq, log_F_XUV, log_Psi)
    
    """
    T_invalid = T_eq_param(10**log_T_eq * const.T_eq_earth) >= 1.0
    print(f"Number of T invalid samples; {np.sum(T_invalid)}")
    Bondi_invalid = lambda_param(10**log_T_eq * const.T_eq_earth, core_radius, M_core) < 1.0
    print(f"Number of Bondi invalid samples; {np.sum(Bondi_invalid)}")
    roche_invalid = roche_param(core_radius, Period, M_core, X_int) >= 1.0
    print(f"Number of Roche invalid samples; {np.sum(roche_invalid)}")
    print(f"Number of valid samples; {np.sum(valid_filter)}")
    print(f"Number of invalid samples; {np.sum(~valid_filter)}")
    """
    sobol_samples = sobol_samples[valid_filter]
    return sobol_samples




#tracks filtering
import numpy as np


def filter_steep_cliff_tracks(
    tau,
    log10_X,
    is_stripped,
    max_ratio=10.0,
    min_drop_dex=0.05,
    check_interior=True,
    verbose=True,
):
    """Temporary mask excluding AIOLOS cliff-then-plateau tracks while preserving normal stripping."""
    dt = np.diff(tau)
    abs_dY = np.abs(np.diff(log10_X, axis=1))   # (N, M-1)
    slopes = abs_dY / dt[None, :]               # (N, M-1)

    # Ratio of consecutive slopes: >> 10 means a sudden cliff followed by a plateau
    # (normal stripping near tau -> 1 accelerates, so ratio < 1 and is never flagged)
    ratios = slopes[:, :-1] / np.maximum(slopes[:, 1:], 1e-12)  # (N, M-2)
    cliff_cells = (ratios > max_ratio) & (abs_dY[:, :-1] >= min_drop_dex)

    left_cliff = cliff_cells[:, 0]
    interior_cliff = np.any(cliff_cells[:, 1:], axis=1) if check_interior else np.zeros(len(log10_X), bool)

    keep_mask = np.all(np.isfinite(log10_X), axis=1) & (~left_cliff) & (~interior_cliff)

    if verbose:
        n_tot = len(log10_X)
        ret, strp = ~is_stripped, is_stripped
        print(f"Kept {keep_mask.sum():,} / {n_tot:,} ({100 * keep_mask.mean():.2f}%)")
        print(f"  Retained : {(keep_mask & ret).sum():,} / {ret.sum():,} ({100 * (keep_mask & ret).sum() / max(ret.sum(), 1):.2f}%)")
        print(f"  Stripped : {(keep_mask & strp).sum():,} / {strp.sum():,} ({100 * (keep_mask & strp).sum() / max(strp.sum(), 1):.2f}%)")
        print(f"  Dropped by left_cliff={left_cliff.sum():,}, interior_cliff={interior_cliff.sum():,}")
        r0 = ratios[keep_mask, 0]
        print(f"  Kept |slope_0/slope_1| median={np.median(r0):.2f}, p95={np.percentile(r0, 95):.2f}, p99={np.percentile(r0, 99):.2f}")

    return keep_mask

