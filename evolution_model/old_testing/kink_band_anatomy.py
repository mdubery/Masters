from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA_PATH = Path(__file__).with_name("training_data_5D_logwarped.npz")
OUT_PLOT = Path(__file__).with_name("kink_band_anatomy.png")

with np.load(DATA_PATH) as data:
    tau = np.asarray(data["tau"], dtype=np.float64)
    X_raw = np.asarray(data["X_warped"], dtype=np.float64)
    is_stripped = np.asarray(data["is_stripped"], dtype=bool).ravel()
    params = np.asarray(data["params"], dtype=np.float64)  # Period, M_star, M_core, rho, X_int

# Already verified finite & strictly positive in the previous run
log_x = np.log10(X_raw)
n, t = log_x.shape

# 1. Check the exact stripping-floor relationship
ret_end = log_x[~is_stripped, -1]
str_end = log_x[is_stripped, -1]
print("================ ENDPOINT / FLOOR CHECK ================")
print(f"Retained ending <= -5.80 : {int((ret_end <= -5.80).sum()):,}")
print(f"Retained ending <= -5.00 : {int((ret_end <= -5.00).sum()):,}")
print(f"Retained ending <= -3.00 : {int((ret_end <= -3.00).sum()):,}")
print(f"Stripped ending min/max  : {str_end.min():.5f} / {str_end.max():.5f}")

# 2. Locate exact argmax of interior drop_jump and kink_spike (same masks as before)
CHECK_MIN = -3.5
INIT_SKIP = 1
TAIL_SKIP = 3
DROP_THR = 0.50
KINK_THR = 0.25
CHUNK = 50_000

is_drop = np.zeros(n, dtype=bool)
is_kink = np.zeros(n, dtype=bool)
drop_val = np.zeros(n, dtype=np.float64)
kink_val = np.zeros(n, dtype=np.float64)
drop_idx = np.full(n, -1, dtype=np.int16)  # index k of step tau[k] -> tau[k+1]
kink_idx = np.full(n, -1, dtype=np.int16)  # vertex index m+1 in tau
floor_idx = np.full(n, -1, dtype=np.int16) # first step <= -5.80 (or -1)

for s in range(0, n, CHUNK):
    e = min(s + CHUNK, n)
    lc = log_x[s:e]
    sc = is_stripped[s:e]

    hit_floor = lc <= -5.80
    has_floor = np.any(hit_floor, axis=1)
    floor_idx[s:e] = np.where(has_floor, np.argmax(hit_floor, axis=1), -1).astype(np.int16)

    dlog = np.diff(lc, axis=1)  # (b, t-1)
    above = lc >= CHECK_MIN
    valid_step = above[:, :-1] & above[:, 1:]

    drop_valid = lc[:, :-1] >= CHECK_MIN
    drop_valid[:, :INIT_SKIP] = False
    drop_valid[sc, -TAIL_SKIP:] = False
    dv = np.where(drop_valid, -dlog, -1.0)
    di = np.argmax(dv, axis=1)
    dm = dv[np.arange(e - s), di]
    drop_val[s:e] = np.maximum(dm, 0.0)
    drop_idx[s:e] = di.astype(np.int16)
    is_drop[s:e] = dm > DROP_THR

    kink_valid = valid_step[:, :-1] & valid_step[:, 1:]
    kink_valid[:, :INIT_SKIP] = False
    kink_valid[sc, -TAIL_SKIP:] = False
    kv = np.where(kink_valid, np.abs(np.diff(dlog, axis=1)), -1.0)
    ki = np.argmax(kv, axis=1)
    km = kv[np.arange(e - s), ki]
    kink_val[s:e] = np.maximum(km, 0.0)
    kink_idx[s:e] = (ki + 1).astype(np.int16)
    is_kink[s:e] = km > KINK_THR

print(f"\nCounts match previous run: kink_spike={int(is_kink.sum()):,}, drop_jump={int(is_drop.sum()):,}")

# 3. Classify WHERE along tau the kink / drop occurs
m_core = params[:, 2]
period = params[:, 0]

def summarize_timing(label: str, mask: np.ndarray, idx_arr: np.ndarray) -> None:
    cnt = int(mask.sum())
    if cnt == 0:
        print(f"  {label:<36s}: n=0")
        return
    idx = idx_arr[mask]
    fl = floor_idx[mask]
    early = idx <= 4
    near_floor = (fl >= 0) & (idx >= fl - 3) & (idx <= fl + 1) & ~early
    mid = ~early & ~near_floor
    q_tau = np.quantile(tau[idx], [0.1, 0.5, 0.9])
    print(
        f"  {label:<36s}: n={cnt:>6,} | early(<=4)={100*early.mean():5.1f}% "
        f"| pre_floor={100*near_floor.mean():5.1f}% | true_mid={100*mid.mean():5.1f}% "
        f"| tau[p10,p50,p90]=[{q_tau[0]:.3f},{q_tau[1]:.3f},{q_tau[2]:.3f}]"
    )

print("\n================ WHERE ALONG TAU DO FLAGS HAPPEN? ================")
band_low = (m_core >= 2.5) & (m_core <= 5.0)
band_high = (m_core >= 9.5) & (m_core <= 12.0)
band_high_wideP = band_high & (period >= 20.0)
band_mid_drop = (m_core >= 5.5) & (m_core <= 9.0) & is_drop & (~is_kink)

summarize_timing("kink_spike (all)", is_kink, kink_idx)
summarize_timing("kink_spike | M_core [2.5, 5.0]", is_kink & band_low, kink_idx)
summarize_timing("kink_spike | M_core [9.5, 12.0]", is_kink & band_high, kink_idx)
summarize_timing("kink_spike | M_core [9.5,12] P>=20", is_kink & band_high_wideP, kink_idx)
summarize_timing("drop_jump  (all)", is_drop, drop_idx)
summarize_timing("drop_jump-only | M_core [5.5, 9.0]", band_mid_drop, drop_idx)

# 4. Print local log10 X windows around true_mid vertices for each band
def print_samples(title: str, mask: np.ndarray, idx_arr: np.ndarray, val_arr: np.ndarray, k: int = 3) -> None:
    pool = np.flatnonzero(mask)
    if pool.size == 0:
        return
    # Prefer true_mid examples if available
    fl = floor_idx[pool]
    idx = idx_arr[pool]
    mid = (idx > 4) & ~((fl >= 0) & (idx >= fl - 3) & (idx <= fl + 1))
    use = pool[mid] if mid.any() else pool
    order = np.argsort(val_arr[use])[::-1][:k]
    print(f"\n  [{title}] (showing {len(order)} of {use.size:,} {'mid-track' if mid.any() else 'all'}):")
    for i in use[order]:
        c = int(idx_arr[i])
        lo, hi = max(0, c - 2), min(t, c + 3)
        win = " ".join(f"{log_x[i, j]:+.3f}" for j in range(lo, hi))
        p = params[i]
        print(
            f"    idx={i:<7d} str={int(is_stripped[i])} tau={tau[c]:.3f} (step {c:>3d}) "
            f"val={val_arr[i]:.3f} | P={p[0]:.2f} Ms={p[1]:.2f} Mc={p[2]:.2f} rho={p[3]:+.2f} X0={p[4]:.4g} "
            f"| logX[{lo}:{hi}]=[{win}]"
        )

print_samples("Band A kink (M_core 2.5-5.0)", is_kink & band_low, kink_idx, kink_val)
print_samples("Band B kink (M_core 9.5-12, P>=20)", is_kink & band_high_wideP, kink_idx, kink_val)
print_samples("Mid drop-only (M_core 5.5-9.0)", band_mid_drop, drop_idx, drop_val)

# 5. Plot anatomy figure
rng = np.random.default_rng(0)
fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

# Panel 1: tau distribution of kink vertices across bands
ax = axes[0, 0]
bins = np.linspace(0.0, 1.0, 51)
for lbl, m, col in (
    ("Band A [2.5,5.0]", is_kink & band_low, "tab:blue"),
    ("Band B [9.5,12]", is_kink & band_high, "tab:orange"),
    ("Other kink", is_kink & ~(band_low | band_high), "tab:green"),
):
    if m.any():
        ax.hist(tau[kink_idx[m]], bins=bins, histtype="step", lw=1.6, color=col, label=f"{lbl} (n={int(m.sum()):,})")
ax.set_xlabel("tau at max kink")
ax.set_ylabel("count")
ax.set_title("Where along tau do kink_spike vertices occur?")
ax.legend(fontsize=8)

# Helper to plot sample curves with markers on the flagged step
def plot_band(ax: plt.Axes, mask: np.ndarray, idx_arr: np.ndarray, title: str, n_show: int = 8) -> None:
    pool = np.flatnonzero(mask)
    if pool.size == 0:
        ax.set_title(f"{title} (n=0)")
        return
    fl = floor_idx[pool]
    ix = idx_arr[pool]
    mid = (ix > 4) & ~((fl >= 0) & (ix >= fl - 3) & (ix <= fl + 1))
    use = pool[mid] if mid.any() else pool
    pick = rng.choice(use, size=min(n_show, use.size), replace=False)
    for i in pick:
        c = int(idx_arr[i])
        ax.plot(tau, log_x[i], lw=1.1, alpha=0.75)
        ax.scatter(tau[c], log_x[i, c], s=26, color="k", zorder=5)
    ax.axhline(-3.0, color="0.5", ls="--", lw=0.8)
    ax.set_ylim(-5.95, 0.05)
    ax.set_xlabel("tau")
    ax.set_ylabel("log10 X")
    ax.set_title(f"{title} (showing {len(pick)} of {use.size:,})")

plot_band(axes[0, 1], is_kink & band_low, kink_idx, "Band A kink (M_core 2.5-5.0)")
plot_band(axes[1, 0], is_kink & band_high_wideP, kink_idx, "Band B kink (M_core 9.5-12, P>=20)")
plot_band(axes[1, 1], band_mid_drop, drop_idx, "Drop-only (M_core 5.5-9.0)")

fig.tight_layout()
fig.savefig(OUT_PLOT, dpi=150)
print(f"\nSaved band anatomy plot to {OUT_PLOT}")