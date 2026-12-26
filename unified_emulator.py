"""Complete standalone pure-PyTorch two-stage photoevaporation emulator.

Quick start
-----------
1. Verify 1:1 parity (Stage 1 + automatic R_init + Stage 2) and benchmark speed:
       python unified_emulator.py --verify

2. Re-pack NA_unified_emulator.pt (only needed if you retrain a model):
       python unified_emulator.py --export

3. Use in any script (MCMC, plots, population synthesis — zero TensorFlow):
       from unified_emulator import PhotoevapEmulator

       emu = PhotoevapEmulator(mode="hybrid")
       out = emu.predict_at_age(
           period=22.76, m_star=0.99, m_core=10.58, rho=-0.52, x_int=0.0206,
           age=1200.0,  # Myr — r_init is computed automatically!
       )
       print(out["x_at_age"], out["r_at_age"])
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# AUTO-LOCATE evolution_model/ (works whether this file sits inside it or above it)
# -----------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
EVO_DIR = _THIS_DIR if (_THIS_DIR / "fluence_utils.py").exists() else _THIS_DIR / "evolution_model"
if str(EVO_DIR) not in sys.path:
    sys.path.insert(0, str(EVO_DIR))

import constants as const  # noqa: E402
from fluence_utils import fluence_to_t_strip, xuv_fluence_integral  # noqa: E402

Mode = Literal["seed42", "hybrid", "ensemble"]

# Default file locations inside evolution_model/
DEFAULT_JOBLIB = EVO_DIR / "FIVE_two_stage_emulator.joblib"
DEFAULT_STAGE2 = {
    "retained_x": EVO_DIR / "kuma_curr_retained_x.pt",
    "stripped_x": EVO_DIR / "kuma_curr_stripped_x.pt",
    "retained_r": EVO_DIR / "kuma_curr_retained_r_log.pt",
    "stripped_r": EVO_DIR / "kuma_curr_stripped_r_log_snap.pt",
}
DEFAULT_BUNDLE = EVO_DIR / "NA_unified_emulator.pt"
DEFAULT_NPZ = EVO_DIR / "NA_training_data_5D_logwarped.npz"


# =============================================================================
# STEP 1: ONE-TIME PACKER (.joblib + 4 Stage 2 .pt files -> 1 .pt file)
# =============================================================================


def _unwrap_keras_model(wrapper: Any) -> Any:
    """Pull the underlying Keras model out of your tf_models wrapper."""
    for attr in ("model_", "model", "_model"):
        if hasattr(wrapper, attr):
            return getattr(wrapper, attr)
    if hasattr(wrapper, "layers"):
        return wrapper
    raise AttributeError(f"Could not find Keras model inside {type(wrapper).__name__}")


def _stack_dense_ensemble(wrappers: list[Any]) -> list[dict[str, torch.Tensor]]:
    """Extract raw (weight, bias) arrays from all 3 seeds and stack along axis 0."""
    per_seed_layers: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for wrapper in wrappers:
        keras_model = _unwrap_keras_model(wrapper)
        dense_pairs = [
            layer.get_weights()
            for layer in keras_model.layers
            if len(layer.get_weights()) == 2
        ]
        per_seed_layers.append(dense_pairs)

    stacked: list[dict[str, torch.Tensor]] = []
    for layer_idx in range(len(per_seed_layers[0])):
        ws = np.stack([seed[layer_idx][0] for seed in per_seed_layers], axis=0)
        bs = np.stack([seed[layer_idx][1] for seed in per_seed_layers], axis=0)
        stacked.append(
            {
                "w": torch.from_numpy(ws.astype(np.float32)),          # (S, in, out)
                "b": torch.from_numpy(bs[:, None, :].astype(np.float32)),  # (S, 1, out)
            }
        )
    return stacked


def _pack_scaler(scaler: Any) -> dict[str, torch.Tensor]:
    """Save StandardScaler mean and 1/scale as plain float64 tensors."""
    return {
        "mean": torch.from_numpy(np.asarray(scaler.mean_, dtype=np.float64)),
        "inv_scale": torch.from_numpy(1.0 / np.asarray(scaler.scale_, dtype=np.float64)),
    }


def export_unified_bundle(
    joblib_path: Path = DEFAULT_JOBLIB,
    stage2_ckpts: dict[str, Path] = DEFAULT_STAGE2,
    out_path: Path = DEFAULT_BUNDLE,
) -> None:
    """Combine Stage 1 (.joblib) and all 4 Stage 2 (.pt) files into one .pt file."""
    import joblib  # Imported ONLY here so normal inference never touches TF/joblib

    bundle = joblib.load(joblib_path)

    stage2_payload = {
        key: torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for key, ckpt_path in stage2_ckpts.items()
    }

    payload = {
        "format_version": 1,
        "metadata": bundle.get("metadata", {}),
        "stage1": {
            "clf_scaler": _pack_scaler(bundle["clf_scaler"]),
            "reg_scaler": _pack_scaler(bundle["reg_scaler"]),
            "str_scaler": _pack_scaler(bundle["stripped_reg_scaler"]),
            "clf_layers": _stack_dense_ensemble(bundle["clf_ensemble"]),
            "reg_layers": _stack_dense_ensemble(bundle["reg_ensemble"]),
            "str_layers": _stack_dense_ensemble(bundle["stripped_reg_ensemble"]),
            "reg_targets": list(bundle["reg_targets"]),
            "str_targets": list(bundle["stripped_reg_targets"]),
        },
        "stage2": stage2_payload,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Packed Stage 1 + Stage 2 into {out_path} ({size_mb:.2f} MB)")


# =============================================================================
# STEP 2: AUTOMATIC R_INIT SOLVER (reuses fast_evolver._solve_structure via Numba)
# =============================================================================

_R_INIT_KERNEL: Any = None  # Lazily compiled once on first call


def _default_initial_kh_timescale() -> float:
    """Read initial KH timescale [Myr] from constants.py (defaults to 100.0 Myr)."""
    for attr in ("initial_KH_timescale", "KH_timescale", "initial_kh_timescale", "t_KH_init"):
        if hasattr(const, attr):
            return float(getattr(const, attr))
    return 100.0


def _get_r_init_kernel() -> Any:
    """Build and cache a sequential Numba batch kernel calling fast_evolver._solve_structure."""
    global _R_INIT_KERNEL
    if _R_INIT_KERNEL is not None:
        return _R_INIT_KERNEL

    from numba import njit
    import fast_evolver as _fe

    # Bind plain float constants and njit callables into closure so Numba compiles cleanly
    au_m = float(const.AU)
    g_si = float(const.G)
    m_earth = float(const.M_earth)
    m_sun = float(const.M_sun)
    r_earth = float(const.R_earth)
    k_b = float(const.k_B)
    m_h = float(const.m_H)
    mu_val = float(const.mu)
    four_pi2 = float(4.0 * const.pi * const.pi)
    calc_r_core = _fe.calculate_R_core_numba
    calc_teq = _fe._calculate_T_eq
    solve_struct = _fe._solve_structure

    @njit
    def _batch_r_init(
        period: NDArray[np.float64],
        m_star: NDArray[np.float64],
        m_core: NDArray[np.float64],
        rho: NDArray[np.float64],
        x_int: NDArray[np.float64],
        kh_seconds: float,
        x_strip_floor: float,
        use_lcore: bool,
    ) -> NDArray[np.float64]:
        n = period.shape[0]
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            r_core = calc_r_core(rho[i], m_core[i])
            x0 = x_int[i]
            if (not np.isfinite(x0)) or x0 <= x_strip_floor:
                out[i] = r_core
                continue

            p_sec = period[i] * 86400.0
            a_au = ((p_sec * p_sec * g_si * m_star[i] * m_sun / four_pi2) ** (1.0 / 3.0)) / au_m
            t_eq = calc_teq(m_star[i], a_au)
            c_s_sq = (k_b * t_eq) / (mu_val * m_h)

            _, _, r_tr_m, _ = solve_struct(
                t_eq,
                c_s_sq,
                kh_seconds,
                m_core[i] * m_earth,
                r_core * r_earth,
                x0,
                0.0,
                use_lcore,
            )
            out[i] = (r_tr_m / r_earth) if r_tr_m > 0.0 else r_core
        return out

    _R_INIT_KERNEL = _batch_r_init
    return _R_INIT_KERNEL


# =============================================================================
# STEP 3: STAGE 1 PHYSICS FEATURES & FAST PYTORCH MLP HELPERS
# =============================================================================


def _broadcast_5d_inputs(
    period: Any,
    m_star: Any,
    m_core: Any,
    rho: Any,
    x_int: Any,
) -> NDArray[np.float64]:
    """Accept floats, lists, or arrays (even mixed!) and return shape (N, 5)."""
    p, ms, mc, rh, x0 = np.broadcast_arrays(
        np.atleast_1d(np.asarray(period, dtype=np.float64)),
        np.atleast_1d(np.asarray(m_star, dtype=np.float64)),
        np.atleast_1d(np.asarray(m_core, dtype=np.float64)),
        np.atleast_1d(np.asarray(rho, dtype=np.float64)),
        np.atleast_1d(np.asarray(x_int, dtype=np.float64)),
    )
    return np.column_stack((p.ravel(), ms.ravel(), mc.ravel(), rh.ravel(), x0.ravel()))


def compute_stage1_features(
    params: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Turn raw (N, 5) params into the exact 10D features Stage 1 was trained on."""
    period = params[:, 0]
    mass = params[:, 1]
    m_core = params[:, 2]
    rho = params[:, 3]
    x_int = params[:, 4]

    # Analytic bare-core radius (ice-rich for rho <= 0, rock/iron for rho > 0)
    log_m = np.log10(m_core)
    log_m2 = log_m * log_m
    ice_frac = -rho
    rock_frac = 1.0 - rho
    ice_radius = (
        (0.0912 * ice_frac + 0.1603) * log_m2
        + (0.3330 * ice_frac + 0.7387) * log_m
        + (0.4639 * ice_frac + 1.1193)
    )
    rock_radius = (
        (0.0592 * rock_frac + 0.0975) * log_m2
        + (0.2337 * rock_frac + 0.4938) * log_m
        + (0.3102 * rock_frac + 0.7932)
    )
    core_radius = np.where(rho <= 0.0, ice_radius, rock_radius)

    log_v_esc = np.log10(np.sqrt(m_core / core_radius))
    semi_major_a = np.cbrt((period ** 2) * mass)
    t_eq = (mass ** 1.125) * (semi_major_a ** (-0.5))
    f_xuv = (mass ** 0.5) * np.asarray(xuv_fluence_integral(mass), dtype=np.float64) / (semi_major_a ** 2)
    eta = (10.0 ** log_v_esc) ** (-0.42)
    psi = eta * (core_radius ** 3) * f_xuv / ((m_core ** 2) * x_int)

    x_10d = np.column_stack(
        (
            np.log10(period),
            mass,
            m_core,
            rho,
            np.log10(x_int),
            core_radius,
            log_v_esc,
            np.log10(t_eq),
            np.log10(f_xuv),
            np.log10(psi),
        )
    )
    return x_10d, core_radius


def _run_classifier_mlp(
    x: torch.Tensor,
    layers: list[dict[str, torch.Tensor]],
    seed_slice: slice,
) -> torch.Tensor:
    """Evaluate stacked (10 -> 64 -> 32 -> 1) classifier seeds in one batched matmul."""
    n_seeds = layers[0]["w"][seed_slice].shape[0]
    h = x.unsqueeze(0).expand(n_seeds, -1, -1)
    for layer in layers[:-1]:
        h = F.silu(torch.bmm(h, layer["w"][seed_slice]) + layer["b"][seed_slice])
    last = layers[-1]
    return torch.bmm(h, last["w"][seed_slice]) + last["b"][seed_slice]


def _pack_dual_head_layers(
    layers: list[dict[str, torch.Tensor]],
    device: torch.device,
) -> tuple[list[dict[str, torch.Tensor]], torch.Tensor, torch.Tensor]:
    """Fuse Keras's two parallel (128 -> 1) output heads into one (128 -> 2) head."""
    has_two_parallel_heads = (
        len(layers) >= 2
        and layers[-1]["w"].shape[-1] == 1
        and layers[-2]["w"].shape[-1] == 1
        and layers[-1]["w"].shape[1] == layers[-2]["w"].shape[1]
    )
    if has_two_parallel_heads:
        trunk = [{k: v.to(device) for k, v in layer.items()} for layer in layers[:-2]]
        head_w = torch.cat([layers[-2]["w"], layers[-1]["w"]], dim=-1).to(device)
        head_b = torch.cat([layers[-2]["b"], layers[-1]["b"]], dim=-1).to(device)
    else:
        trunk = [{k: v.to(device) for k, v in layer.items()} for layer in layers[:-1]]
        head_w = layers[-1]["w"].to(device)
        head_b = layers[-1]["b"].to(device)
    return trunk, head_w, head_b


def _run_dual_head_mlp(
    x: torch.Tensor,
    trunk: list[dict[str, torch.Tensor]],
    head_w: torch.Tensor,
    head_b: torch.Tensor,
    seed_slice: slice,
) -> torch.Tensor:
    """Evaluate 3-layer SiLU trunk + fused 2-output linear head across selected seeds."""
    n_seeds = head_w[seed_slice].shape[0]
    h = x.unsqueeze(0).expand(n_seeds, -1, -1)
    for layer in trunk:
        h = F.silu(torch.bmm(h, layer["w"][seed_slice]) + layer["b"][seed_slice])
    return torch.bmm(h, head_w[seed_slice]) + head_b[seed_slice]


# =============================================================================
# STEP 4: STAGE 2 KUMARASWAMY TIME-SHAPE MODELS (matches your training script)
# =============================================================================


class StageHead(nn.Module):
    def __init__(self, trunk_dim: int, head_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(trunk_dim, head_dim),
            nn.SiLU(),
            nn.Linear(head_dim, out_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class GrowingKumaraswamyModel(nn.Module):
    """Evaluates normalized monotonic evolution curves on warped time tau in [0, 1]."""

    def __init__(
        self,
        in_dim: int,
        *,
        trunk_dim: int,
        trunk_layers: int,
        head_dim: int,
        n_stages: int,
        has_snap: bool,
        ab_min: float,
        ab_max: float,
    ) -> None:
        super().__init__()
        self.log_ab_min = math.log(ab_min)
        self.log_ab_max = math.log(ab_max)

        layers: list[nn.Module] = []
        d_prev = in_dim
        for _ in range(trunk_layers):
            layers.extend([nn.Linear(d_prev, trunk_dim), nn.LayerNorm(trunk_dim), nn.SiLU()])
            d_prev = trunk_dim
        self.trunk = nn.Sequential(*layers)

        self.heads = nn.ModuleList(
            [StageHead(trunk_dim, head_dim, 2 if i == 0 else 3) for i in range(n_stages)]
        )
        self.snap_head: StageHead | None = (
            StageHead(trunk_dim, head_dim, 1) if has_snap else None
        )

    def _decode_ab(
        self,
        u_a: torch.Tensor,
        u_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        span = self.log_ab_max - self.log_ab_min
        a = torch.exp(self.log_ab_min + span * torch.sigmoid(u_a))
        b = torch.exp(self.log_ab_min + span * torch.sigmoid(u_b))
        return a, b

    @staticmethod
    def _eval_kuma(log_tau: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a_log_t = a[:, None] * log_tau
        v = (-torch.expm1(a_log_t)).clamp(min=1e-12)
        return torch.exp((b[:, None] * torch.log(v)).clamp(min=-80.0, max=0.0))

    def forward(self, x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        tau_2d = tau[None, :].expand(bsz, -1) if tau.ndim == 1 else tau
        log_tau = torch.log(tau_2d.clamp(min=1e-7, max=1.0 - 1e-7))

        h = self.trunk(x)
        raw0 = self.heads[0](h)
        a0, b0 = self._decode_ab(raw0[:, 0], raw0[:, 1])
        f = self._eval_kuma(log_tau, a0, b0)

        for head in self.heads[1:]:
            raw = head(h)
            alpha = torch.sigmoid(raw[:, 0])[:, None]
            am, bm = self._decode_ab(raw[:, 1], raw[:, 2])
            f = (1.0 - alpha) * f + alpha * self._eval_kuma(log_tau, am, bm)

        if self.snap_head is not None:
            snap_c = 0.99 * torch.sigmoid(self.snap_head(h))
            f = snap_c + (1.0 - snap_c) * f

        return torch.where(
            tau_2d <= 0.0,
            torch.ones_like(f),
            torch.where(tau_2d >= 1.0, torch.zeros_like(f), f),
        )


@dataclass(frozen=True)
class LoadedStage2Model:
    """Holds one Stage 2 Kumaraswamy network plus its input normalization stats."""

    model: GrowingKumaraswamyModel
    input_mean: NDArray[np.float32]
    input_std: NDArray[np.float32]
    feature_names: list[str]
    r_scale: str
    device: torch.device

    def build_features_z(
        self,
        params: NDArray[np.float64],
        *,
        t_start: float,
        t_end: NDArray[np.float64],
        t_strip: NDArray[np.float64],
        x_end: NDArray[np.float64],
    ) -> NDArray[np.float32]:
        t_s = max(t_start, 1e-6)
        t_e = np.maximum(t_end, t_s * (1.0 + 1e-9))
        t_sat = 100.0 / np.maximum(params[:, 1], 1e-6)
        tau_sat = np.clip(np.log(t_sat / t_s) / np.log(t_e / t_s), -1.0, 2.0)
        t_eff = np.where(np.isfinite(t_strip) & (t_strip > 0.0), t_strip, t_e)
        x_init = np.maximum(params[:, 4], 1e-30)

        fmap: dict[str, NDArray[np.float64]] = {
            "log10_P": np.log10(np.maximum(params[:, 0], 1e-12)),
            "M_star": params[:, 1],
            "M_core": params[:, 2],
            "rho": params[:, 3],
            "log10_X_int": np.log10(x_init),
            "tau_sat": tau_sat,
            "log10_t_strip": np.log10(np.maximum(t_eff, 1e-6)),
            "log10_X_ratio": np.log10(np.maximum(x_init / np.maximum(x_end, 1e-30), 1.0)),
        }
        raw = np.column_stack([fmap[name] for name in self.feature_names]).astype(np.float32)
        return (raw - self.input_mean) / self.input_std

    @torch.inference_mode()
    def predict_shapes(
        self,
        params: NDArray[np.float64],
        tau: NDArray[np.float64],
        *,
        t_start: float,
        t_end: NDArray[np.float64],
        t_strip: NDArray[np.float64],
        x_end: NDArray[np.float64],
        batch_size: int = 8192,
    ) -> NDArray[np.float64]:
        n = params.shape[0]
        m = tau.shape[-1]
        if n == 0:
            return np.empty((0, m), dtype=np.float64)

        feats_z = self.build_features_z(
            params, t_start=t_start, t_end=t_end, t_strip=t_strip, x_end=x_end
        )
        out = np.empty((n, m), dtype=np.float64)
        tau_is_1d = tau.ndim == 1
        tau_1d_t = (
            torch.from_numpy(tau.astype(np.float32)).to(self.device) if tau_is_1d else None
        )

        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            xb = torch.from_numpy(feats_z[s:e]).to(self.device)
            tb = (
                tau_1d_t
                if tau_is_1d
                else torch.from_numpy(tau[s:e].astype(np.float32)).to(self.device)
            )
            assert tb is not None
            out[s:e] = self.model(xb, tb).cpu().numpy()
        return out


# =============================================================================
# STEP 5: THE ONE UNIFIED EMULATOR CLASS YOU IMPORT AND CALL
# =============================================================================


class PhotoevapEmulator:
    """Single-file pure-PyTorch wrapper for Stage 1 endpoints + Stage 2 tracks.

    Parameters
    ----------
    bundle_path : Path or str
        Path to NA_unified_emulator.pt (defaults to evolution_model/NA_unified_emulator.pt).
    device : str
        "cpu", "cuda", "mps", or "auto".
    mode : {"seed42", "hybrid", "ensemble"}
        - "seed42"   : 1 seed for everything (~99.96% clf acc)
        - "hybrid"   : 3-seed classifier + 1-seed regressors (recommended default)
        - "ensemble" : all 3 seeds for everything (matches original joblib 1:1)
    initial_kh_timescale : float or None
        Initial Kelvin-Helmholtz cooling timescale [Myr] used to solve R_init at t_start.
        If None, reads from bundle metadata / constants.py (defaults to 100.0 Myr).
    """

    def __init__(
        self,
        bundle_path: str | Path = DEFAULT_BUNDLE,
        *,
        device: str = "cpu",
        mode: Mode = "hybrid",
        retained_prob_threshold: float = 0.50,
        initial_kh_timescale: float | None = None,
    ) -> None:
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.mode: Mode = mode
        self.retained_prob_threshold = float(retained_prob_threshold)

        # Load the single packed .pt file (no TensorFlow or joblib needed)
        payload = torch.load(bundle_path, map_location=self.device, weights_only=False)

        # 1. Read physics metadata
        self.metadata: dict[str, Any] = payload.get("metadata", {})
        self.x_strip_floor = float(self.metadata.get("stripping_threshold", 1.5e-6))
        self.log_x_floor = float(np.log10(self.x_strip_floor))
        self.t_start = float(self.metadata.get("t_start", 10.0))
        self.t_stop = float(self.metadata.get("t_stop", 5000.0))
        self.use_lcore = bool(self.metadata.get("use_Lcore", getattr(const, "use_Lcore", True)))
        self.initial_kh_timescale = float(
            initial_kh_timescale
            if initial_kh_timescale is not None
            else self.metadata.get("initial_KH_timescale", _default_initial_kh_timescale())
        )
        self.param_bounds: dict[str, tuple[float, float]] = self.metadata.get("param_bounds", {})

        # 2. Load Stage 1 scalers and stacked neural-net weights
        s1 = payload["stage1"]
        self._clf_mean = s1["clf_scaler"]["mean"].to(self.device)
        self._clf_inv = s1["clf_scaler"]["inv_scale"].to(self.device)
        self._reg_mean = s1["reg_scaler"]["mean"].to(self.device)
        self._reg_inv = s1["reg_scaler"]["inv_scale"].to(self.device)
        self._str_mean = s1["str_scaler"]["mean"].to(self.device)
        self._str_inv = s1["str_scaler"]["inv_scale"].to(self.device)

        self._clf_layers = [
            {k: v.to(self.device) for k, v in layer.items()} for layer in s1["clf_layers"]
        ]
        self._reg_trunk, self._reg_head_w, self._reg_head_b = _pack_dual_head_layers(
            s1["reg_layers"], self.device
        )
        self._str_trunk, self._str_head_w, self._str_head_b = _pack_dual_head_layers(
            s1["str_layers"], self.device
        )

        # 3. Rebuild all 4 Stage 2 Kumaraswamy models directly from payload["stage2"]
        self._stage2: dict[tuple[str, str], LoadedStage2Model] = self._load_stage2(
            payload["stage2"]
        )

    def _load_stage2(
        self,
        stage2_payload: dict[str, dict[str, Any]],
    ) -> dict[tuple[str, str], LoadedStage2Model]:
        """Instantiate the 4 Kumaraswamy models from the packed checkpoint dicts."""
        key_map = {
            "retained_x": ("retained", "x"),
            "stripped_x": ("stripped", "x"),
            "retained_r": ("retained", "r"),
            "stripped_r": ("stripped", "r"),
        }
        models: dict[tuple[str, str], LoadedStage2Model] = {}
        for packed_key, tuple_key in key_map.items():
            ckpt = stage2_payload[packed_key]
            cfg = ckpt["config"]
            net = GrowingKumaraswamyModel(
                in_dim=int(cfg["in_dim"]),
                trunk_dim=int(cfg["trunk_dim"]),
                trunk_layers=int(cfg["trunk_layers"]),
                head_dim=int(cfg["head_dim"]),
                n_stages=int(cfg["n_stages"]),
                has_snap=bool(cfg["has_snap"]),
                ab_min=float(cfg["ab_min"]),
                ab_max=float(cfg["ab_max"]),
            ).to(self.device)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            models[tuple_key] = LoadedStage2Model(
                model=net,
                input_mean=np.asarray(ckpt["input_mean"], dtype=np.float32),
                input_std=np.asarray(ckpt["input_std"], dtype=np.float32),
                feature_names=list(ckpt["feature_names"]),
                r_scale=str(ckpt.get("r_scale", "log")),
                device=self.device,
            )
        return models

    def _seed_slices(self) -> tuple[slice, slice]:
        if self.mode == "seed42":
            return slice(0, 1), slice(0, 1)
        if self.mode == "hybrid":
            return slice(0, 3), slice(0, 1)
        return slice(0, 3), slice(0, 3)

    def _compute_r_init_from_params(self, params: NDArray[np.float64]) -> NDArray[np.float64]:
        """Solve exact static transit radius at t_start [R_earth] for (N, 5) params."""
        if params.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        kernel = _get_r_init_kernel()
        kh_seconds = max(self.t_start, self.initial_kh_timescale) * float(const.Myr)
        return kernel(
            np.ascontiguousarray(params[:, 0], dtype=np.float64),
            np.ascontiguousarray(params[:, 1], dtype=np.float64),
            np.ascontiguousarray(params[:, 2], dtype=np.float64),
            np.ascontiguousarray(params[:, 3], dtype=np.float64),
            np.ascontiguousarray(params[:, 4], dtype=np.float64),
            kh_seconds,
            self.x_strip_floor,
            self.use_lcore,
        )

    def compute_r_init(
        self,
        period: Any,
        m_star: Any,
        m_core: Any,
        rho: Any,
        x_int: Any,
    ) -> NDArray[np.float64]:
        """Public helper: exact initial transit radius at t_start [R_earth]."""
        params = _broadcast_5d_inputs(period, m_star, m_core, rho, x_int)
        return self._compute_r_init_from_params(params)

    def _unrescale_x(
        self,
        x_re: NDArray[np.float64],
        x_init: NDArray[np.float64],
        x_end: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        x_e = np.clip(x_end, self.x_strip_floor, x_init)
        log_end = np.log10(np.maximum(x_e, 1e-30))[:, None]
        log_init = np.log10(np.maximum(x_init, 1e-30))[:, None]
        return 10.0 ** (log_end + x_re * (log_init - log_end))

    @staticmethod
    def _unrescale_r(
        r_re: NDArray[np.float64],
        r_core: NDArray[np.float64],
        r_init: NDArray[np.float64],
        r_end: NDArray[np.float64],
        r_scale: str,
    ) -> NDArray[np.float64]:
        r_e = np.clip(r_end, r_core, np.maximum(r_init, r_core))
        if r_scale == "log":
            log_end = np.log(np.maximum(r_e, 1e-12))[:, None]
            log_init = np.log(np.maximum(r_init, 1e-12))[:, None]
            return np.exp(log_end + r_re * (log_init - log_end))
        return r_e[:, None] + r_re * (r_init - r_e)[:, None]

    # -------------------------------------------------------------------------
    # METHOD A: Stage 1 only — 5 Gyr endpoints (fastest, does NOT need r_init)
    # -------------------------------------------------------------------------
    @torch.inference_mode()
    def predict_endpoints(
        self,
        period: Any,
        m_star: Any,
        m_core: Any,
        rho: Any,
        x_int: Any,
    ) -> dict[str, NDArray[Any]]:
        """Predict final 5 Gyr outcomes for N planets (Stage 1 only)."""
        params = _broadcast_5d_inputs(period, m_star, m_core, rho, x_int)
        return self._predict_endpoints_from_params(params)

    @torch.inference_mode()
    def _predict_endpoints_from_params(
        self,
        params: NDArray[np.float64],
    ) -> dict[str, NDArray[Any]]:
        x_10d_np, core_radius_np = compute_stage1_features(params)
        x_10d = torch.from_numpy(x_10d_np).to(device=self.device, dtype=torch.float64)
        n = x_10d.shape[0]
        clf_sl, reg_sl = self._seed_slices()

        # 1. Classifier: probability the envelope survives to t_stop
        z_clf = ((x_10d - self._clf_mean) * self._clf_inv).to(torch.float32)
        logits = _run_classifier_mlp(z_clf, self._clf_layers, clf_sl)
        p_ret = torch.sigmoid(logits).mean(dim=0).squeeze(-1)
        is_ret = p_ret >= self.retained_prob_threshold

        # Pre-fill with stripped defaults (X = floor, R = exact analytic core radius)
        log_x_end = torch.full((n,), self.log_x_floor, device=self.device, dtype=torch.float32)
        r_end = torch.from_numpy(core_radius_np.astype(np.float32)).to(self.device)
        f_strip = torch.full((n,), float("nan"), device=self.device, dtype=torch.float32)

        # 2. Retained regressor (only on retained planets)
        if bool(is_ret.any()):
            zr = ((x_10d[is_ret] - self._reg_mean) * self._reg_inv).to(torch.float32)
            raw_r = _run_dual_head_mlp(
                zr, self._reg_trunk, self._reg_head_w, self._reg_head_b, reg_sl
            )
            delta = -F.softplus(raw_r[..., 0]).mean(dim=0)
            log_r = raw_r[..., 1].mean(dim=0)
            log_x0 = x_10d[is_ret, 4].to(torch.float32)
            log_x_end[is_ret] = torch.minimum(
                torch.clamp(log_x0 + delta, min=self.log_x_floor),
                log_x0,
            )
            r_end[is_ret] = torch.pow(10.0, log_r)

        # 3. Stripped regressor (only on stripped planets)
        if bool((~is_ret).any()):
            zs = ((x_10d[~is_ret] - self._str_mean) * self._str_inv).to(torch.float32)
            raw_s = _run_dual_head_mlp(
                zs, self._str_trunk, self._str_head_w, self._str_head_b, reg_sl
            )
            f_strip[~is_ret] = torch.sigmoid(raw_s[..., 0]).mean(dim=0)

        # 4. Convert fluence fraction f_strip -> physical stripping time [Myr]
        is_ret_np = is_ret.cpu().numpy()
        f_strip_np = f_strip.cpu().numpy().astype(np.float64)
        t_strip_np = np.full(n, np.nan, dtype=np.float64)
        if np.any(~is_ret_np):
            t_strip_np[~is_ret_np] = fluence_to_t_strip(
                f_strip_np[~is_ret_np],
                x_10d_np[~is_ret_np, 1],
                clip=True,
            )

        return {
            "is_stripped": ~is_ret_np,
            "p_retained": p_ret.cpu().numpy().astype(np.float64),
            "x_end": 10.0 ** log_x_end.cpu().numpy().astype(np.float64),
            "r_end": r_end.cpu().numpy().astype(np.float64),
            "t_strip": t_strip_np,
            "f_strip": f_strip_np,
            "core_radius": core_radius_np,
        }

    # -------------------------------------------------------------------------
    # METHOD B: Standalone MCMC workhorse — evaluate each planet at ONE age [Myr]
    # -------------------------------------------------------------------------
    @torch.inference_mode()
    def predict_at_age(
        self,
        period: Any,
        m_star: Any,
        m_core: Any,
        rho: Any,
        x_int: Any,
        age: Any,
        *,
        r_init: Any | None = None,
        return_radius: bool = True,
        batch_size: int = 8192,
    ) -> dict[str, Any]:
        """Predict (X, R) for each planet at its own single observed age [Myr].

        100% standalone: when `r_init` is None and `return_radius=True`, solves
        exact `r_init` automatically ONLY for planets that haven't already stripped
        or reached `t_stop`. Set `return_radius=False` to skip radius completely.
        """
        params = _broadcast_5d_inputs(period, m_star, m_core, rho, x_int)
        n = params.shape[0]
        age_arr = np.broadcast_to(np.asarray(age, dtype=np.float64), (n,)).copy()

        # Stage 1 endpoints
        ep = self._predict_endpoints_from_params(params)
        is_str = ep["is_stripped"]
        x_init = np.maximum(params[:, 4], self.x_strip_floor)

        # Start with the exact end-state values (handles already-stripped & age >= t_stop)
        x_out = ep["x_end"].copy()
        r_out = ep["r_end"].copy() if return_radius else None

        t_end = np.where(is_str, ep["t_strip"], self.t_stop)
        t_end = np.maximum(t_end, self.t_start * (1.0 + 1e-6))

        early_mask = age_arr <= self.t_start
        active_mask = (age_arr > self.t_start) & (age_arr < t_end)

        # Resolve r_init only if radius is requested AND at least one planet needs it
        r_init_arr: NDArray[np.float64] | None = None
        if return_radius:
            if r_init is not None:
                r_init_arr = np.broadcast_to(np.asarray(r_init, dtype=np.float64), (n,)).copy()
            else:
                need_r0 = early_mask | active_mask
                if np.any(need_r0):
                    r_init_arr = np.empty(n, dtype=np.float64)
                    r_init_arr[need_r0] = self._compute_r_init_from_params(params[need_r0])

        if np.any(early_mask):
            x_out[early_mask] = x_init[early_mask]
            if r_out is not None and r_init_arr is not None:
                r_out[early_mask] = r_init_arr[early_mask]

        if np.any(active_mask):
            tau_col = np.clip(
                np.log(np.maximum(age_arr, self.t_start) / self.t_start)
                / np.log(t_end / self.t_start),
                0.0,
                1.0,
            )[:, None]

            for branch, b_mask in (("stripped", is_str), ("retained", ~is_str)):
                idx = np.flatnonzero(active_mask & b_mask)
                if idx.size == 0:
                    continue
                x_e_safe = np.clip(ep["x_end"][idx], self.x_strip_floor, x_init[idx])

                mx = self._stage2[(branch, "x")]
                x_re = mx.predict_shapes(
                    params[idx],
                    tau_col[idx],
                    t_start=self.t_start,
                    t_end=t_end[idx],
                    t_strip=ep["t_strip"][idx],
                    x_end=x_e_safe,
                    batch_size=batch_size,
                )
                x_out[idx] = self._unrescale_x(x_re, x_init[idx], ep["x_end"][idx])[:, 0]

                if r_out is not None and r_init_arr is not None:
                    mr = self._stage2[(branch, "r")]
                    r_re = mr.predict_shapes(
                        params[idx],
                        tau_col[idx],
                        t_start=self.t_start,
                        t_end=t_end[idx],
                        t_strip=ep["t_strip"][idx],
                        x_end=x_e_safe,
                        batch_size=batch_size,
                    )
                    r_out[idx] = self._unrescale_r(
                        r_re, ep["core_radius"][idx], r_init_arr[idx], ep["r_end"][idx], mr.r_scale
                    )[:, 0]

        return {
            "x_at_age": x_out,
            "r_at_age": r_out,
            "endpoints": ep,
        }

    # -------------------------------------------------------------------------
    # METHOD C: Full time tracks X(t), R(t) on a shared 1D time grid t_eval [Myr]
    # -------------------------------------------------------------------------
    @torch.inference_mode()
    def predict_tracks(
        self,
        period: Any,
        m_star: Any,
        m_core: Any,
        rho: Any,
        x_int: Any,
        t_eval: Any,
        *,
        r_init: Any | None = None,
        return_radius: bool = True,
        batch_size: int = 8192,
    ) -> dict[str, Any]:
        """Predict full evolution tracks (N, M) on a shared 1D time grid t_eval [Myr]."""
        params = _broadcast_5d_inputs(period, m_star, m_core, rho, x_int)
        t_grid = np.atleast_1d(np.asarray(t_eval, dtype=np.float64)).ravel()
        n, m = params.shape[0], t_grid.shape[0]

        r_init_arr: NDArray[np.float64] | None = None
        if return_radius:
            if r_init is not None:
                r_init_arr = np.broadcast_to(np.asarray(r_init, dtype=np.float64), (n,)).copy()
            else:
                r_init_arr = self._compute_r_init_from_params(params)

        ep = self._predict_endpoints_from_params(params)
        is_str = ep["is_stripped"]
        x_init = np.maximum(params[:, 4], self.x_strip_floor)

        t_end = np.where(is_str, ep["t_strip"], self.t_stop)
        t_end = np.maximum(t_end, self.t_start * (1.0 + 1e-6))

        log_t_rel = np.log(np.maximum(t_grid, self.t_start) / self.t_start)
        tau_2d = np.clip(log_t_rel[None, :] / np.log(t_end / self.t_start)[:, None], 0.0, 1.0)

        x_pred = np.empty((n, m), dtype=np.float64)
        r_pred = np.empty((n, m), dtype=np.float64) if return_radius else None

        for branch, mask in (("stripped", is_str), ("retained", ~is_str)):
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                continue
            x_e_safe = np.clip(ep["x_end"][idx], self.x_strip_floor, x_init[idx])

            mx = self._stage2[(branch, "x")]
            x_re = mx.predict_shapes(
                params[idx],
                tau_2d[idx],
                t_start=self.t_start,
                t_end=t_end[idx],
                t_strip=ep["t_strip"][idx],
                x_end=x_e_safe,
                batch_size=batch_size,
            )
            x_pred[idx] = self._unrescale_x(x_re, x_init[idx], ep["x_end"][idx])

            if r_pred is not None and r_init_arr is not None:
                mr = self._stage2[(branch, "r")]
                r_re = mr.predict_shapes(
                    params[idx],
                    tau_2d[idx],
                    t_start=self.t_start,
                    t_end=t_end[idx],
                    t_strip=ep["t_strip"][idx],
                    x_end=x_e_safe,
                    batch_size=batch_size,
                )
                r_pred[idx] = self._unrescale_r(
                    r_re, ep["core_radius"][idx], r_init_arr[idx], ep["r_end"][idx], mr.r_scale
                )

        return {
            "t_eval": t_grid,
            "x_tracks": x_pred,
            "r_tracks": r_pred,
            "r_init": r_init_arr,
            "endpoints": ep,
        }


# =============================================================================
# STEP 6: BUILT-IN SMOKE TEST & PARITY / SPEED VERIFIER
# =============================================================================


def _smoke_test(bundle_path: Path) -> None:
    """Fast 3-planet standalone check (zero TensorFlow, automatic R_init)."""
    emu = PhotoevapEmulator(bundle_path, mode="ensemble")
    t_grid = np.geomspace(emu.t_start, emu.t_stop, 64)
    out = emu.predict_tracks(
        period=[22.76, 7.28, 1.63],
        m_star=[0.99, 1.52, 0.64],
        m_core=[10.58, 5.82, 17.39],
        rho=[-0.52, 0.28, -0.18],
        x_int=[0.0206, 0.0011, 0.0038],
        t_eval=t_grid,
    )
    ep = out["endpoints"]
    print(
        f"[OK] Loaded {bundle_path} | x_floor={emu.x_strip_floor} | "
        f"t=[{emu.t_start}, {emu.t_stop}] Myr | KH0={emu.initial_kh_timescale} Myr"
    )
    for i in range(3):
        print(
            f"  Planet {i}: stripped={str(ep['is_stripped'][i]):5s} | "
            f"R_init={out['r_init'][i]:.3f} Re -> R_end={ep['r_end'][i]:.3f} Re | "
            f"X_end={ep['x_end'][i]:.3e} | t_strip={ep['t_strip'][i]:.2f} Myr"
        )


def _verify_parity_and_speed(bundle_path: Path, joblib_path: Path, npz_path: Path) -> None:
    """Verify automatic R_init + Stage 1 parity and benchmark standalone MCMC speed."""
    import joblib  # Only imported during --verify

    print("Loading NPZ sample for parity + speed check...")
    npz = np.load(npz_path)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(npz["params"]), size=10_000, replace=False)
    params = np.asarray(npz["params"][idx], dtype=np.float64)
    r_init_truth = np.asarray(npz["Rtr_warped"][idx, 0], dtype=np.float64)

    p_sub = params[:2000]
    r_sub = r_init_truth[:2000]
    emu_ens = PhotoevapEmulator(bundle_path, mode="ensemble")

    # --- 1. Automatic R_init parity against NPZ ground truth (Rtr_warped[:, 0]) ---
    r_init_calc = emu_ens.compute_r_init(p_sub[:, 0], p_sub[:, 1], p_sub[:, 2], p_sub[:, 3], p_sub[:, 4])
    r0_diff = np.abs(r_init_calc - r_sub)
    print(f"\n=== AUTOMATIC R_INIT CHECK (KH0={emu_ens.initial_kh_timescale} Myr, use_Lcore={emu_ens.use_lcore}) ===")
    print(f"  max |R_init calc - NPZ| : {np.max(r0_diff):.2e} Re (median={np.median(r0_diff):.2e} Re)")

    # --- 2. Stage 1 parity vs old TF joblib ---
    ep_pt = emu_ens.predict_endpoints(p_sub[:, 0], p_sub[:, 1], p_sub[:, 2], p_sub[:, 3], p_sub[:, 4])
    jb = joblib.load(joblib_path)
    x_10d, core_r = compute_stage1_features(p_sub)
    z_clf = jb["clf_scaler"].transform(x_10d)
    p_ret_tf = np.mean([m.predict_proba(z_clf)[:, 1] for m in jb["clf_ensemble"]], axis=0)
    is_str_tf = p_ret_tf < 0.5

    x_end_tf = np.full(len(p_sub), emu_ens.x_strip_floor)
    r_end_tf = core_r.copy()
    t_str_tf = np.full(len(p_sub), np.nan)

    ret_m = ~is_str_tf
    if np.any(ret_m):
        zr = jb["reg_scaler"].transform(x_10d[ret_m])
        ro = np.mean([m.predict(zr) for m in jb["reg_ensemble"]], axis=0)
        log_x = np.clip(x_10d[ret_m, 4] + np.minimum(ro[:, 0], 0.0), emu_ens.log_x_floor, x_10d[ret_m, 4])
        x_end_tf[ret_m] = 10.0 ** log_x
        r_end_tf[ret_m] = 10.0 ** ro[:, 1]
    if np.any(is_str_tf):
        zs = jb["stripped_reg_scaler"].transform(x_10d[is_str_tf])
        so = np.mean([m.predict(zs) for m in jb["stripped_reg_ensemble"]], axis=0)
        t_str_tf[is_str_tf] = fluence_to_t_strip(so[:, 0], x_10d[is_str_tf, 1], clip=True)

    flips = int(np.sum(ep_pt["is_stripped"] != is_str_tf))
    both_ret = (~ep_pt["is_stripped"]) & ret_m
    both_str = ep_pt["is_stripped"] & is_str_tf

    print("\n=== PARITY CHECK: PyTorch (ensemble) vs Old TF joblib (n=2,000) ===")
    print(f"  max |P_ret diff|        : {np.max(np.abs(ep_pt['p_retained'] - p_ret_tf)):.2e}")
    print(f"  branch flips            : {flips} / {len(p_sub)}")
    print(f"  max |log10 X_end diff|  : {np.max(np.abs(np.log10(ep_pt['x_end'][both_ret]) - np.log10(x_end_tf[both_ret]))):.2e} dex")
    print(f"  max |R_end diff| (ret)  : {np.max(np.abs(ep_pt['r_end'][both_ret] - r_end_tf[both_ret])):.2e} Re")
    print(f"  max |t_strip diff|      : {np.max(np.abs(ep_pt['t_strip'][both_str] - t_str_tf[both_str])):.2e} Myr")

    # Verify standalone predict_at_age (r_init=None) matches explicit r_init
    ages_sub = rng.uniform(50.0, 4500.0, size=len(p_sub))
    res_auto = emu_ens.predict_at_age(p_sub[:, 0], p_sub[:, 1], p_sub[:, 2], p_sub[:, 3], p_sub[:, 4], ages_sub)
    res_expl = emu_ens.predict_at_age(p_sub[:, 0], p_sub[:, 1], p_sub[:, 2], p_sub[:, 3], p_sub[:, 4], ages_sub, r_init=r_sub)
    print(f"  max |auto vs NPZ R(age)|: {np.max(np.abs(res_auto['r_at_age'] - res_expl['r_at_age'])):.2e} Re")

    # --- 3. Speed benchmark (standalone r_init=None vs precomputed r_init) ---
    print("\n=== SPEED BENCHMARK (CPU, pure PyTorch + Numba R_init) ===")
    p64 = params[:64]
    ages_64 = rng.uniform(50.0, 4500.0, size=64)
    ages_10k = rng.uniform(50.0, 4500.0, size=10_000)
    t_grid = np.geomspace(emu_ens.t_start, emu_ens.t_stop, 128)

    for mode in ("ensemble", "hybrid", "seed42"):
        emu = PhotoevapEmulator(bundle_path, mode=mode)  # type: ignore[arg-type]
        # Warm-up (includes Numba JIT compile on first iteration)
        emu.predict_at_age(p64[:, 0], p64[:, 1], p64[:, 2], p64[:, 3], p64[:, 4], ages_64)

        # (a) Standalone N=64 MCMC step (with automatic R_init)
        t0 = perf_counter()
        for _ in range(100):
            emu.predict_at_age(p64[:, 0], p64[:, 1], p64[:, 2], p64[:, 3], p64[:, 4], ages_64)
        ms_64_auto = 1e3 * (perf_counter() - t0) / 100.0

        # (b) Standalone 10k @ 1 observed age (with automatic R_init)
        t0 = perf_counter()
        emu.predict_at_age(params[:, 0], params[:, 1], params[:, 2], params[:, 3], params[:, 4], ages_10k)
        s_10k_auto = perf_counter() - t0

        # (c) Standalone 10k x 128-pt tracks (with automatic R_init)
        t0 = perf_counter()
        emu.predict_tracks(params[:, 0], params[:, 1], params[:, 2], params[:, 3], params[:, 4], t_grid)
        s_10k_trk = perf_counter() - t0

        print(
            f"  mode={mode:8s} | N=64 MCMC (auto R0): {ms_64_auto:5.2f} ms | "
            f"10k @ 1 age (auto R0): {s_10k_auto:.3f} s ({10_000 / s_10k_auto:,.0f}/s) | "
            f"10k x 128-pt: {s_10k_trk:.3f} s"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pack, test, or verify the unified emulator.")
    parser.add_argument("--export", action="store_true", help="Re-pack joblib + Stage 2 .pt -> NA_unified_emulator.pt")
    parser.add_argument("--verify", action="store_true", help="Run 1:1 parity check (R_init + joblib) + speed benchmark")
    args = parser.parse_args()

    if args.export or not DEFAULT_BUNDLE.exists():
        export_unified_bundle()

    if args.verify:
        _verify_parity_and_speed(DEFAULT_BUNDLE, DEFAULT_JOBLIB, DEFAULT_NPZ)
    else:
        _smoke_test(DEFAULT_BUNDLE)
        