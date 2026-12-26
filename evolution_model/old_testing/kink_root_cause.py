from pathlib import Path
import numpy as np
import torch
import constants as const

NPZ_PATH = Path("evolution_model/NA_training_data_5D_logwarped.npz")
CKPT_PATH = Path("evolution_model/kuma_curr_stripped_x.pt")

print(
    f"constants.py: use_aiolos={const.use_aiolos}, use_Lcore={const.use_Lcore}, "
    f"tkh={const.tkh}, t_start={const.t_start}, t_stop={const.t_stop}"
)

with np.load(NPZ_PATH) as d:
    print("NPZ keys:", d.files)
    params = np.asarray(d["params"], dtype=np.float64)
    is_str = np.asarray(d["is_stripped"], dtype=bool).ravel()
    t_strip = np.asarray(d["t_strip"], dtype=np.float64).ravel()
    print("\nparams column ranges [min, median, max]:")
    for j in range(params.shape[1]):
        col = params[:, j]
        print(f"  col {j}: [{np.nanmin(col):.4g}, {np.nanmedian(col):.4g}, {np.nanmax(col):.4g}]")
    ts = t_strip[is_str & np.isfinite(t_strip)]
    print(f"t_strip (stripped): [{ts.min():.4g}, {np.median(ts):.4g}, {ts.max():.4g}]")
    if "t_warped" in d.files:
        tw = d["t_warped"]
        print(f"t_warped[:, 0] med={np.nanmedian(tw[:, 0]):.4g} | t_warped[:, -1] med={np.nanmedian(tw[:, -1]):.4g}")

ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
names = list(ckpt["feature_names"])
mean = np.asarray(ckpt["input_mean"], dtype=np.float64)
std = np.asarray(ckpt["input_std"], dtype=np.float64)

# Feature values the visualizer sent for the screenshot planet (P=6.9, M_s=1, M_c=5, rho=0, X=0.02, t_strip=186.1)
vis_vals = {
    "log10_P": np.log10(6.9),
    "M_star": 1.0,
    "M_core": 5.0,
    "rho": 0.0,
    "log10_X_int": np.log10(0.02),
    "tau_sat": np.log(100.0 / const.t_start) / np.log(186.10 / const.t_start),
    "log10_t_strip": np.log10(186.10),
}
print("\nCheckpoint normalization vs visualizer input (flag any |z| > 3):")
for name, mu, sd in zip(names, mean, std):
    v = vis_vals[name]
    z = (v - mu) / sd
    print(f"  {name:<14s} | train mean={mu:8.4f} std={sd:7.4f} | vis={v:8.4f} | z={z:+6.2f}")