from pathlib import Path

import numpy as np
import planet_structure as ps
import constants as const
import mass_fraction_evolver as ev
from constants import AU, G, M_earth, M_sun, Myr, P_TRANSIT, R_earth, pi

DATA_PATH = Path(__file__).with_name("training_data_5D_logwarped.npz")

# Match the settings used to generate training_data_5D_logwarped.npz.
smet = 0.0
MIST_interp = False
use_Lcore = True
use_aiolos = True
t_start = const.t_start
t_stop = const.t_stop
initial_KH_timescale = const.tkh


def inspect_state(t, X, row):
    P, M_star, M_core, rho, _ = row
    a = (
        ((P * 86400.0) ** 2 * G * M_star * M_sun / (4.0 * pi * pi))
        ** (1.0 / 3.0)
    ) / AU
    R_core = ev.calculate_R_core(rho, M_core)
    R_c_m = R_core * R_earth
    M_c_kg = M_core * M_earth

    T_eq = ps.calculate_T_eq(M_star, smet, a, t, MIST_interp)
    c_s2 = ps.calculate_sound_speed_squared(T_eq)
    KH_s = max(t, initial_KH_timescale) * Myr
    Rbondi = G * M_c_kg * (1.0 + X) / (2.0 * c_s2)

    f_lo = ps.R_rcb_equation(
        R_c_m * 1.0001, T_eq, c_s2, KH_s, M_c_kg, R_c_m, X, use_Lcore
    )
    f_hi = ps.R_rcb_equation(
        500.0 * R_earth, T_eq, c_s2, KH_s, M_c_kg, R_c_m, X, use_Lcore
    )

    R_rcb, _, _, P_rcb, R_tr, _ = ps.calculate_R_transit(
        t,
        M_star,
        smet,
        a,
        M_core,
        R_core,
        X,
        initial_KH_timescale,
        0.0,
        MIST_interp,
        use_Lcore,
        return_extra=True,
    )
    denom = (
        1.0 + 0.5 * R_rcb * np.log(P_TRANSIT / P_rcb) / Rbondi
        if R_rcb > 0.0 and P_rcb > 0.0
        else np.nan
    )
    tX = ev.calculate_tX(
        t,
        X,
        M_core,
        M_star,
        smet,
        a,
        R_core,
        initial_KH_timescale,
        0.0,
        MIST_interp,
        use_Lcore,
        use_aiolos=use_aiolos,
    )
    dlogX_dt = 1.0 / (tX * np.log(10.0)) if tX > 0.0 else 0.0
    return {
        "R_rcb": R_rcb / R_earth,
        "Rbondi": Rbondi / R_earth,
        "R_tr": R_tr / R_earth,
        "R_core": R_core,
        "P_rcb": P_rcb,
        "denom": denom,
        "f_lo": f_lo,
        "f_hi": f_hi,
        "dlogX_dt": dlogX_dt,
    }


def main() -> None:
    with np.load(DATA_PATH) as data:
        tau = data["tau"]
        params = data["params"]
        is_stripped = data["is_stripped"]
        log10_X = np.log10(data["X_warped"])

    if log10_X.ndim != 2 or log10_X.shape[1] != len(tau):
        raise ValueError("Warped envelope tracks and tau grid have inconsistent shapes.")
    if len(params) != len(log10_X) or len(is_stripped) != len(log10_X):
        raise ValueError("Track parameters and stripping labels do not match the data.")
    if len(tau) < 3 or np.any(np.diff(tau) <= 0.0):
        raise ValueError("At least three strictly increasing tau samples are required.")

    dt = np.diff(tau)
    slope_0 = np.abs(log10_X[:, 1] - log10_X[:, 0]) / dt[0]
    slope_1 = np.abs(log10_X[:, 2] - log10_X[:, 1]) / dt[1]
    ratio_L = slope_0 / np.maximum(slope_1, 1e-12)
    bad = ratio_L > 10.0

    print(
        f"Tracks with |slope_0/slope_1| > 10: "
        f"{bad.sum():,} ({100 * bad.mean():.2f}%)"
    )
    print("tau=0,1,2 values (5 worst):")
    worst = np.argsort(ratio_L)[-5:][::-1]
    for i in worst:
        print(
            f"  idx={i}  ratio={ratio_L[i]:.1f}  "
            f"Y[0:4]={np.round(log10_X[i, :4], 3)}  "
            f"Y[-1]={log10_X[i, -1]:.3f}"
        )
        print(f"    params={params[i]}  stripped={is_stripped[i]}")

    M = log10_X.shape[1]
    t_ret = np.logspace(np.log10(t_start), np.log10(t_stop), M)
    dt0, dt1 = t_ret[1] - t_ret[0], t_ret[2] - t_ret[1]
    M_c, X_0 = params[:, 2], params[:, 4]

    def show(label, mask):
        idxs = np.flatnonzero(mask & ~is_stripped)
        if len(idxs) == 0:
            print(f"\n{label}: 0 retained tracks")
            return

        i = idxs[0]
        s0 = inspect_state(t_ret[0], 10**log10_X[i, 0], params[i])
        s1 = inspect_state(t_ret[1], 10**log10_X[i, 1], params[i])
        pred_ratio = (
            s0["dlogX_dt"] / s1["dlogX_dt"]
            if s1["dlogX_dt"] > 0.0
            else np.inf
        )
        print(
            f"\n{label} (idx={i}, n_ret={len(idxs):,}, "
            f"obs_ratio={ratio_L[i]:.1f}, pred_ratio={pred_ratio:.1f})"
        )
        print(
            f"  params={np.round(params[i], 4)}  "
            f"Y[0:4]={np.round(log10_X[i, :4], 4)}"
        )
        print(
            f"  tau=0 (t={t_ret[0]:.3f} Myr): "
            f"R_rcb={s0['R_rcb']:.2f}, Rb={s0['Rbondi']:.2f}, "
            f"R_tr={s0['R_tr']:.2f}, denom={s0['denom']:.3f}, "
            f"P_rcb={s0['P_rcb']:.2e}, f_lo={s0['f_lo']:.2e}, "
            f"f_hi={s0['f_hi']:.2e}"
        )
        print(
            f"  tau=1 (t={t_ret[1]:.3f} Myr): "
            f"R_rcb={s1['R_rcb']:.2f}, Rb={s1['Rbondi']:.2f}, "
            f"R_tr={s1['R_tr']:.2f}, denom={s1['denom']:.3f}, "
            f"P_rcb={s1['P_rcb']:.2e}, f_lo={s1['f_lo']:.2e}, "
            f"f_hi={s1['f_hi']:.2e}"
        )
        print(
            f"  obs ΔY_0={log10_X[i, 0] - log10_X[i, 1]:.4e} "
            f"vs rate0*dt0={s0['dlogX_dt'] * dt0:.4e} | "
            f"obs ΔY_1={log10_X[i, 1] - log10_X[i, 2]:.4e} "
            f"vs rate1*dt1={s1['dlogX_dt'] * dt1:.4e}"
        )

    show("idx=33870", np.arange(len(params)) == 33870)
    show("subEarth_stripe", bad & (M_c < 1.5))
    show(
        "purple_cap_left",
        bad & (M_c > 2.5) & (M_c < 8.5) & (X_0 > 0.08) & (ratio_L < 35),
    )
    show("highMass_lowX", bad & (M_c > 10.0) & (X_0 < 3e-3))
    show(
        "purple_cap_right",
        bad & (M_c > 14.5) & (X_0 > 0.12) & (ratio_L < 35),
    )

    bad_ret = np.flatnonzero(bad & ~is_stripped)
    if len(bad_ret) > 2000:
        bad_ret = np.random.default_rng(0).choice(bad_ret, 2000, replace=False)

    if len(bad_ret) == 0:
        print("\nNo flagged retained tracks to summarize.")
        return

    c_rcb_gt_rb = c_denom_neg = c_denom_flip = 0
    c_zero0 = c_zero1 = c_flo_pos1 = c_fhi_neg0 = 0
    for i in bad_ret:
        s0 = inspect_state(t_ret[0], 10**log10_X[i, 0], params[i])
        s1 = inspect_state(t_ret[1], 10**log10_X[i, 1], params[i])
        c_rcb_gt_rb += s0["R_rcb"] > s0["Rbondi"]
        c_denom_neg += np.isfinite(s0["denom"]) and s0["denom"] <= 0.0
        c_denom_flip += (
            np.isfinite(s0["denom"])
            and np.isfinite(s1["denom"])
            and (s0["denom"] <= 0.0) != (s1["denom"] <= 0.0)
        )
        c_zero0 += s0["R_rcb"] == 0.0
        c_zero1 += s1["R_rcb"] == 0.0
        c_flo_pos1 += s1["f_lo"] > 0.0
        c_fhi_neg0 += s0["f_hi"] < 0.0

    n = len(bad_ret)
    print(f"\nSummary over {n} flagged RETAINED tracks:")
    print(
        f"  R_rcb > Rbondi at tau=0 : {c_rcb_gt_rb:4d} "
        f"({100 * c_rcb_gt_rb / n:.1f}%)"
    )
    print(
        f"  denom <= 0 at tau=0     : {c_denom_neg:4d} "
        f"({100 * c_denom_neg / n:.1f}%)"
    )
    print(
        f"  denom sign flip 0->1    : {c_denom_flip:4d} "
        f"({100 * c_denom_flip / n:.1f}%)"
    )
    print(f"  R_rcb == 0 at tau=0 / 1 : {c_zero0:4d} / {c_zero1:4d}")
    print(
        f"  f_lo > 0 at tau=1       : {c_flo_pos1:4d} "
        f"({100 * c_flo_pos1 / n:.1f}%)"
    )
    print(
        f"  f_hi < 0 at tau=0       : {c_fhi_neg0:4d} "
        f"({100 * c_fhi_neg0 / n:.1f}%)"
    )

    t_strip = np.load(DATA_PATH)["t_strip"]

    # 1. Inspect the stripped highMass_lowX tracks using their OWN t_strip grid
    #    (requires `t_strip` array in Myr for stripped tracks; adjust variable name)
    M = log10_X.shape[1]
    M_c, X_0 = params[:, 2], params[:, 4]
    hm_str = np.where(bad & is_stripped & (M_c > 10.0) & (X_0 < 3e-3))[0]
    print(f"Stripped highMass_lowX count: {len(hm_str):,}")

    for i in hm_str[:4]:
        t_str = np.logspace(np.log10(t_start), np.log10(t_strip[i]), M)
        dt0_s, dt1_s = t_str[1] - t_str[0], t_str[2] - t_str[1]
        s0 = inspect_state(t_str[0], 10**log10_X[i, 0], params[i])
        s1 = inspect_state(t_str[1], 10**log10_X[i, 1], params[i])
        lam0 = 2.0 * s0["Rbondi"] / s0["R_tr"] if s0["R_tr"] > 0 else np.nan
        lam1 = 2.0 * s1["Rbondi"] / s1["R_tr"] if s1["R_tr"] > 0 else np.nan
        print(f"\nidx={i}  t_strip={t_strip[i]:.3f} Myr  obs_ratio={ratio_L[i]:.1f}")
        print(f"  params={np.round(params[i], 4)}  Y[0:4]={np.round(log10_X[i, :4], 4)}")
        print(f"  tau=0: R_tr={s0['R_tr']:.2f}, Rb={s0['Rbondi']:.2f}, lam={lam0:.2f}, f_lo={s0['f_lo']:.2e}, rate0*dt0={s0['dlogX_dt']*dt0_s:.2e}")
        print(f"  tau=1: R_tr={s1['R_tr']:.2f}, Rb={s1['Rbondi']:.2f}, lam={lam1:.2f}, f_lo={s1['f_lo']:.2e}, rate1*dt1={s1['dlogX_dt']*dt1_s:.2e}")

    # 2. Check λ_tr(t_start) separation on retained tracks (all vs flagged)
    ret_idx = np.where(~is_stripped)[0]
    sample = np.random.default_rng(0).choice(ret_idx, min(5000, len(ret_idx)), replace=False)
    lam0_arr = np.empty(len(sample))
    for k, i in enumerate(sample):
        s0 = inspect_state(t_start, 10**log10_X[i, 0], params[i])
        lam0_arr[k] = 2.0 * s0["Rbondi"] / s0["R_tr"] if s0["R_tr"] > 0 else np.nan

    is_bad_s = ratio_L[sample] > 10.0
    for thr in (8, 10, 12, 15, 18):
        keep = lam0_arr >= thr
        print(f"lam0 >= {thr:2d}: keeps {100*keep.mean():5.1f}% of retained | remaining ratio>10: {100*is_bad_s[keep].mean():4.2f}%")



if __name__ == "__main__":
    main()
