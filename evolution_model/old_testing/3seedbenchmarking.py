import time
import constants as const
import joblib
import numpy as np
from evaluate_two_stage_pipeline import compute_stage1_features
from fluence_utils import fluence_to_t_strip

bundle = joblib.load("evolution_model/FIVE_two_stage_emulator.joblib")
npz = np.load("evolution_model/NA_training_data_5D_logwarped.npz")

rng = np.random.default_rng(0)
idx = rng.choice(len(npz["params"]), size=50_000, replace=False)

params = npz["params"][idx]
is_str = npz["is_stripped"][idx].ravel().astype(bool)
t_strip_true = npz["t_strip"][idx].ravel()
x_end_true = npz["X_warped"][idx, -1]
r_end_true = npz["Rtr_warped"][idx, -1]

x_10d, _ = compute_stage1_features(params)
x_floor = float(const.Stripping_Threshold)
log_floor = np.log10(x_floor)

ret_m = ~is_str
str_m = is_str & np.isfinite(t_strip_true) & (t_strip_true > 0.0)

z_clf = bundle["clf_scaler"].transform(x_10d)
z_ret = bundle["reg_scaler"].transform(x_10d[ret_m])
z_str = bundle["stripped_reg_scaler"].transform(x_10d[str_m])

# Individual seed predictions (42, 43, 44)
clf_probs = [m.predict_proba(z_clf)[:, 1] for m in bundle["clf_ensemble"]]
ret_outs = [m.predict(z_ret) for m in bundle["reg_ensemble"]]
str_outs = [m.predict(z_str) for m in bundle["stripped_reg_ensemble"]]

log_x_true = np.log10(np.maximum(x_end_true[ret_m], x_floor))
r_ret_true = r_end_true[ret_m]
log_t_true = np.log10(t_strip_true[str_m])

print("=== ACCURACY: INDIVIDUAL SEEDS vs 3-SEED ENSEMBLE (n=50,000) ===")
for name, p, ro, so in [
    ("seed 42", clf_probs[0], ret_outs[0], str_outs[0]),
    ("seed 43", clf_probs[1], ret_outs[1], str_outs[1]),
    ("seed 44", clf_probs[2], ret_outs[2], str_outs[2]),
    ("3-seed ", np.mean(clf_probs, 0), np.mean(ret_outs, 0), np.mean(str_outs, 0)),
]:
    mis = int(np.sum((p < 0.5) != is_str))
    log_x_p = np.clip(x_10d[ret_m, 4] + ro[:, 0], log_floor, x_10d[ret_m, 4])
    dx = np.abs(log_x_p - log_x_true)
    dr = np.abs(10.0 ** ro[:, 1] - r_ret_true)
    ts_p = fluence_to_t_strip(so[:, 0], x_10d[str_m, 1], clip=True)
    dt = np.abs(np.log10(ts_p) - log_t_true)
    print(
        f"{name} | mis={mis:2d} ({1 - mis / len(is_str):.4%}) | "
        f"ret X={dx.mean():.4f}/{np.percentile(dx, 99):.4f} dex | "
        f"ret R={dr.mean():.4f}/{np.percentile(dr, 99):.4f} Re | "
        f"t_str={dt.mean():.4f}/{np.percentile(dt, 99):.4f} dex"
    )

# Timing on 10,000 planets (1 warm-up call avoids tracing noise)
x_t = x_10d[:10_000]
z_t = z_clf[:10_000]

def bench(clfs, ret_ms, str_ms, n_rep=5):
    def run_once():
        p_ret = np.mean([m.predict_proba(z_t)[:, 1] for m in clfs], axis=0)
        is_ret = p_ret >= 0.5
        if np.any(is_ret):
            zr = bundle["reg_scaler"].transform(x_t[is_ret])
            _ = np.mean([m.predict(zr) for m in ret_ms], axis=0)
        if np.any(~is_ret):
            zs = bundle["stripped_reg_scaler"].transform(x_t[~is_ret])
            _ = np.mean([m.predict(zs) for m in str_ms], axis=0)

    run_once()
    t0 = time.perf_counter()
    for _ in range(n_rep):
        run_once()
    return (time.perf_counter() - t0) / n_rep

print("\n=== STEADY-STATE TIMING (10,000 planets, TF CPU) ===")
t_ens = bench(bundle["clf_ensemble"], bundle["reg_ensemble"], bundle["stripped_reg_ensemble"])
t_hyb = bench(bundle["clf_ensemble"], [bundle["reg"]], [bundle["stripped_reg"]])
t_one = bench([bundle["clf"]], [bundle["reg"]], [bundle["stripped_reg"]])
print(f"3-seed all           : {t_ens:.3f}s (1.00x)")
print(f"3-seed clf + 1-seed  : {t_hyb:.3f}s ({t_ens / t_hyb:.2f}x)")
print(f"1-seed all (seed 42) : {t_one:.3f}s ({t_ens / t_one:.2f}x)")