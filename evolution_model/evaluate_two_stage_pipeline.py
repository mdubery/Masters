from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any
import constants as const

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Ensure local modules (fluence_utils, tf_models, constants) are importable for joblib unpickling
_BASE_DIR = Path(__file__).resolve().parent
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

import joblib
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn

from fluence_utils import fluence_to_t_strip, t_strip_to_fluence, xuv_fluence_integral

# =============================================================================
# FREE PARAMETERS (edit here, then run the file directly)
# =============================================================================

# --- Paths ---
BASE_DIR = _BASE_DIR
INPUT_PATH = BASE_DIR / "NA_training_data_5D_logwarped.npz"
STAGE1_JOBLIB_PATH = BASE_DIR / "FIVE_two_stage_emulator.joblib"
STAGE2_DIR = BASE_DIR
STAGE2_FILES: dict[tuple[str, str], str] = {
    ("retained", "x"): "kuma_curr_retained_x.pt",
    ("stripped", "x"): "kuma_curr_stripped_x.pt",
    ("retained", "r"): "kuma_curr_retained_r_log.pt",
    ("stripped", "r"): "kuma_curr_stripped_r_log_snap.pt",
}
OUTPUT_DIR = BASE_DIR / "pipeline_diagnostics"

# --- Stage 1 (joblib) settings ---
RETAINED_PROB_THRESHOLD = 0.50         # Matches predictions = (class_probabilities >= 0.5)
STAGE1_EVAL_THRESH = const.Stripping_Threshold             # EVAL_THRESH used when training clf in joblib
USE_ANALYTIC_RCORE_FOR_STRIPPED = True # True: exact analytic Core_Radius; False: stripped_reg R_end

# --- Must match the split constants used in train_kuma_curriculum.py ---
SEED = 42
TEST_FRAC = 0.10
MIN_TRACK_SPAN = 1e-4

# --- Evaluation & plotting ---
EVAL_BATCH_SIZE = 8192
PHYS_TIME_POINTS = 128                 # Common log-spaced time grid [t_start, t_stop]
BENCHMARK_N = 10_000                   # Planets for end-to-end speed benchmark
SAVE_PLOTS = True
SHOW_PLOTS = True
TORCH_DEVICE = "auto"                  # "auto", "cuda", "mps", or "cpu"


# =============================================================================
# UTILITIES
# =============================================================================


def _resolve_device(choice: str) -> torch.device:
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _roc_auc(y_true: NDArray[np.bool_], scores: NDArray[np.float64]) -> float:
    """Exact tie-aware ROC-AUC without requiring scikit-learn."""
    pos = np.asarray(y_true, dtype=bool)
    n_pos = int(pos.sum())
    n_neg = int(pos.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(pos.size, dtype=np.float64)
    ranks[order] = np.arange(1, pos.size + 1, dtype=np.float64)
    s_sorted = scores[order]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    ends = np.r_[starts[1:], pos.size]
    for a, b in zip(starts, ends):
        if b - a > 1:
            ranks[order[a:b]] = 0.5 * (a + 1 + b)
    return float((ranks[pos].sum() - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def _interp_uniform_tau(
    y_grid: NDArray[np.float64],
    tau_query: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized linear interpolation of rows y_grid (N, T) on uniform tau in [0, 1]."""
    n, t_len = y_grid.shape
    pos = np.clip(tau_query, 0.0, 1.0) * (t_len - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, t_len - 1)
    frac = pos - lo
    rows = np.arange(n)[:, None]
    return (1.0 - frac) * y_grid[rows, lo] + frac * y_grid[rows, hi]


def _err_stats(arr: NDArray[np.float64]) -> dict[str, float]:
    flat = arr[np.isfinite(arr)]
    if flat.size == 0:
        return {"mae": float("nan"), "p50": float("nan"), "p95": float("nan"), "p99": float("nan")}
    return {
        "mae": float(np.mean(flat)),
        "p50": float(np.quantile(flat, 0.50)),
        "p95": float(np.quantile(flat, 0.95)),
        "p99": float(np.quantile(flat, 0.99)),
    }


def compute_stage1_features(
    params: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reproduce the exact 10D physics features used by FIVE_two_stage_emulator.joblib."""
    period = np.asarray(params[:, 0], dtype=np.float64)
    mass = np.asarray(params[:, 1], dtype=np.float64)
    m_core = np.asarray(params[:, 2], dtype=np.float64)
    rho = np.asarray(params[:, 3], dtype=np.float64)
    x_int = np.asarray(params[:, 4], dtype=np.float64)

    log_m = np.log10(m_core)
    log_m2 = log_m * log_m
    ice_fraction = -rho
    rock_fraction = 1.0 - rho
    ice_radius = (
        (0.0912 * ice_fraction + 0.1603) * log_m2
        + (0.3330 * ice_fraction + 0.7387) * log_m
        + (0.4639 * ice_fraction + 1.1193)
    )
    rock_radius = (
        (0.0592 * rock_fraction + 0.0975) * log_m2
        + (0.2337 * rock_fraction + 0.4938) * log_m
        + (0.3102 * rock_fraction + 0.7932)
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


# =============================================================================
# STAGE 1: WRAPPER AROUND EXISTING FIVE_two_stage_emulator.joblib
# =============================================================================


@dataclass(frozen=True)
class EndpointBundle:
    """Physical boundary predictions (or oracle values) for a batch of N planets."""

    p_retained: NDArray[np.float64]     # (N,) P(retained) from clf_ensemble
    p_strip: NDArray[np.float64]        # (N,) 1 - P(retained)
    is_stripped: NDArray[np.bool_]      # (N,) hard branch decision
    f_strip: NDArray[np.float64]        # (N,) raw fluence fraction (NaN if retained)
    t_strip: NDArray[np.float64]        # (N,) Myr (NaN if retained)
    X_end: NDArray[np.float64]          # (N,) final X (X_strip if stripped else retained X_end)
    R_core: NDArray[np.float64]         # (N,) analytic core radius [Re]
    R_init: NDArray[np.float64]         # (N,) initial transit radius at t_start [Re]
    R_end: NDArray[np.float64]          # (N,) final radius used for un-rescaling [Re]
    R_end_str_ml: NDArray[np.float64]   # (N,) stripped_reg predicted final radius [Re] (NaN if retained)


class JoblibStage1Emulator:
    """Adapter around FIVE_two_stage_emulator.joblib."""

    def __init__(
        self,
        joblib_path: Path,
        *,
        t_start: float,
        t_stop: float,
        x_strip_thresh: float,
        retained_prob_threshold: float = RETAINED_PROB_THRESHOLD,
        use_analytic_rcore: bool = USE_ANALYTIC_RCORE_FOR_STRIPPED,
    ) -> None:
        if not joblib_path.exists():
            raise FileNotFoundError(
                f"Stage 1 joblib not found: {joblib_path}\n"
                "Update STAGE1_JOBLIB_PATH at the top of this script."
            )
        bundle: dict[str, Any] = joblib.load(joblib_path)
        self.clf_scaler = bundle["clf_scaler"]
        self.clf_ensemble = list(bundle.get("clf_ensemble") or [bundle["clf"]])

        self.reg_scaler = bundle["reg_scaler"]
        self.reg_ensemble = list(bundle.get("reg_ensemble") or [bundle["reg"]])

        self.stripped_reg_scaler = bundle["stripped_reg_scaler"]
        self.stripped_reg_ensemble = list(
            bundle.get("stripped_reg_ensemble") or [bundle["stripped_reg"]]
        )

        self.t_start = float(t_start)
        self.t_stop = float(t_stop)
        self.x_strip_thresh = float(x_strip_thresh)
        self.retained_prob_threshold = float(retained_prob_threshold)
        self.use_analytic_rcore = bool(use_analytic_rcore)

        print(
            f"[OK] Loaded Stage 1 joblib <- {joblib_path.name} "
            f"(clf={len(self.clf_ensemble)}, ret_reg={len(self.reg_ensemble)}, "
            f"str_reg={len(self.stripped_reg_ensemble)} seeds)"
        )

    def predict(
        self,
        params: NDArray[np.float64],
        *,
        r_init: NDArray[np.float64],
        force_branch: NDArray[np.bool_] | None = None,
    ) -> EndpointBundle:
        """Run Stage 1 classifier + branch regressors on raw 5D params."""
        x_10d, core_radius = compute_stage1_features(params)
        n = params.shape[0]
        r_init_arr = np.asarray(r_init, dtype=np.float64)

        # 1. Stripping classifier (note: class 1 = retained in FIVE_two_stage_emulator)
        x_clf_scaled = self.clf_scaler.transform(x_10d)
        p_retained = np.mean(
            [m.predict_proba(x_clf_scaled)[:, 1] for m in self.clf_ensemble],
            axis=0,
        ).astype(np.float64)
        p_strip = 1.0 - p_retained

        is_stripped = (
            np.asarray(force_branch, dtype=bool)
            if force_branch is not None
            else (p_retained < self.retained_prob_threshold)
        )

        f_strip = np.full(n, np.nan, dtype=np.float64)
        t_strip = np.full(n, np.nan, dtype=np.float64)
        x_end = np.full(n, self.x_strip_thresh, dtype=np.float64)
        r_end = np.empty(n, dtype=np.float64)
        r_end_str_ml = np.full(n, np.nan, dtype=np.float64)

        # 2. Retained branch regressor
        ret_idx = np.flatnonzero(~is_stripped)
        if ret_idx.size > 0:
            x_ret_scaled = self.reg_scaler.transform(x_10d[ret_idx])
            ret_out = np.mean(
                [m.predict(x_ret_scaled) for m in self.reg_ensemble],
                axis=0,
            )
            pred_delta = np.minimum(ret_out[:, 0], 0.0)
            pred_log_x = x_10d[ret_idx, 4] + pred_delta
            x_end[ret_idx] = 10.0 ** pred_log_x
            r_end[ret_idx] = 10.0 ** ret_out[:, 1]

        # 3. Stripped branch regressor
        str_idx = np.flatnonzero(is_stripped)
        if str_idx.size > 0:
            x_str_scaled = self.stripped_reg_scaler.transform(x_10d[str_idx])
            str_out = np.mean(
                [m.predict(x_str_scaled) for m in self.stripped_reg_ensemble],
                axis=0,
            )
            raw_f = np.asarray(str_out[:, 0], dtype=np.float64)
            f_strip[str_idx] = raw_f
            t_strip[str_idx] = np.asarray(
                fluence_to_t_strip(raw_f, x_10d[str_idx, 1], clip=True),
                dtype=np.float64,
            )
            r_end_str_ml[str_idx] = 10.0 ** str_out[:, 1]
            r_end[str_idx] = (
                core_radius[str_idx] if self.use_analytic_rcore else r_end_str_ml[str_idx]
            )

        return EndpointBundle(
            p_retained=p_retained,
            p_strip=p_strip,
            is_stripped=is_stripped,
            f_strip=f_strip,
            t_strip=t_strip,
            X_end=x_end,
            R_core=core_radius,
            R_init=r_init_arr,
            R_end=r_end,
            R_end_str_ml=r_end_str_ml,
        )


# =============================================================================
# STAGE 2: CURRICULUM KUMARASWAMY SHAPE EMULATORS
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
    """Inference mirror of train_kuma_curriculum.py supporting 1D or 2D per-planet tau."""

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
            layers.extend(
                [nn.Linear(d_prev, trunk_dim), nn.LayerNorm(trunk_dim), nn.SiLU()]
            )
            d_prev = trunk_dim
        self.trunk = nn.Sequential(*layers)

        self.heads = nn.ModuleList(
            [StageHead(trunk_dim, head_dim, 2 if i == 0 else 3) for i in range(n_stages)]
        )
        self.snap_head: StageHead | None = (
            StageHead(trunk_dim, head_dim, 1) if has_snap else None
        )

    @property
    def n_stages(self) -> int:
        return len(self.heads)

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
        """Evaluate shape curve on 1D tau (M,) or per-planet 2D tau (B, M) in [0, 1]."""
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
            km = self._eval_kuma(log_tau, am, bm)
            f = (1.0 - alpha) * f + alpha * km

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
    model: GrowingKumaraswamyModel
    input_mean: NDArray[np.float32]
    input_std: NDArray[np.float32]
    feature_names: list[str]
    branch: str
    target: str
    r_scale: str
    n_stages: int
    has_snap: bool
    stage_history: list[dict[str, Any]]
    test_metrics: dict[str, float]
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

    @torch.no_grad()
    def predict_shapes(
        self,
        params: NDArray[np.float64],
        tau: NDArray[np.float64],
        *,
        t_start: float,
        t_end: NDArray[np.float64],
        t_strip: NDArray[np.float64],
        x_end: NDArray[np.float64],
        batch_size: int = EVAL_BATCH_SIZE,
    ) -> NDArray[np.float64]:
        n = params.shape[0]
        if n == 0:
            return np.empty((0, tau.shape[-1]), dtype=np.float64)

        feats_z = self.build_features_z(
            params, t_start=t_start, t_end=t_end, t_strip=t_strip, x_end=x_end
        )
        m = tau.shape[-1]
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


def load_stage2_models(
    model_dir: Path,
    device: torch.device,
) -> dict[tuple[str, str], LoadedStage2Model]:
    models: dict[tuple[str, str], LoadedStage2Model] = {}
    for key, fname in STAGE2_FILES.items():
        path = model_dir / fname
        if not path.exists():
            raise FileNotFoundError(
                f"Missing Stage 2 checkpoint for {key}: {path}\n"
                "Update STAGE2_DIR / STAGE2_FILES at the top of this script."
            )
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        model = GrowingKumaraswamyModel(
            in_dim=int(cfg["in_dim"]),
            trunk_dim=int(cfg["trunk_dim"]),
            trunk_layers=int(cfg["trunk_layers"]),
            head_dim=int(cfg["head_dim"]),
            n_stages=int(cfg["n_stages"]),
            has_snap=bool(cfg["has_snap"]),
            ab_min=float(cfg["ab_min"]),
            ab_max=float(cfg["ab_max"]),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        models[key] = LoadedStage2Model(
            model=model,
            input_mean=np.asarray(ckpt["input_mean"], dtype=np.float32),
            input_std=np.asarray(ckpt["input_std"], dtype=np.float32),
            feature_names=list(ckpt["feature_names"]),
            branch=str(ckpt["branch"]),
            target=str(ckpt["target"]),
            r_scale=str(ckpt.get("r_scale", "log")),
            n_stages=int(cfg["n_stages"]),
            has_snap=bool(cfg["has_snap"]),
            stage_history=list(ckpt.get("stage_history", [])),
            test_metrics=dict(ckpt.get("test_metrics", {})),
            device=device,
        )
    return models


# =============================================================================
# UNIFIED TWO-STAGE EMULATOR
# =============================================================================


class TwoStageEmulator:
    """Combines existing Stage 1 joblib endpoints with Stage 2 Kumaraswamy shape models."""

    def __init__(
        self,
        stage1: JoblibStage1Emulator,
        stage2: dict[tuple[str, str], LoadedStage2Model],
    ) -> None:
        self.stage1 = stage1
        self.stage2 = stage2
        self.t_start = stage1.t_start
        self.t_stop = stage1.t_stop
        self.x_strip_thresh = stage1.x_strip_thresh

    def _safe_x_end(self, x_init: NDArray[np.float64], x_end: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.clip(x_end, self.x_strip_thresh, x_init)

    @staticmethod
    def _safe_r_end(
        r_core: NDArray[np.float64],
        r_init: NDArray[np.float64],
        r_end: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        return np.clip(r_end, r_core, np.maximum(r_init, r_core))

    def _unrescale_x(
        self,
        x_re: NDArray[np.float64],
        x_init: NDArray[np.float64],
        x_end: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        x_e = self._safe_x_end(x_init, x_end)
        log_end = np.log10(np.maximum(x_e, 1e-30))[:, None]
        log_init = np.log10(np.maximum(x_init, 1e-30))[:, None]
        return 10.0 ** (log_end + x_re * (log_init - log_end))

    def _unrescale_r(
        self,
        r_re: NDArray[np.float64],
        r_core: NDArray[np.float64],
        r_init: NDArray[np.float64],
        r_end: NDArray[np.float64],
        r_scale: str,
    ) -> NDArray[np.float64]:
        r_e = self._safe_r_end(r_core, r_init, r_end)
        if r_scale == "log":
            log_end = np.log(np.maximum(r_e, 1e-12))[:, None]
            log_init = np.log(np.maximum(r_init, 1e-12))[:, None]
            return np.exp(log_end + r_re * (log_init - log_end))
        return r_e[:, None] + r_re * (r_init - r_e)[:, None]

    def predict_warped(
        self,
        params: NDArray[np.float64],
        tau: NDArray[np.float64],
        *,
        r_init: NDArray[np.float64] | None = None,
        endpoints: EndpointBundle | None = None,
        batch_size: int = EVAL_BATCH_SIZE,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], EndpointBundle]:
        """Predict warped tracks (t_warped, X_warped, Rtr_warped) on tau in [0, 1]."""
        if endpoints is None:
            if r_init is None:
                raise ValueError("Provide either `endpoints` or `r_init`.")
            ep = self.stage1.predict(params, r_init=r_init)
        else:
            ep = endpoints

        n, m = params.shape[0], tau.shape[0]
        x_init = np.maximum(params[:, 4], self.x_strip_thresh)

        t_end = np.where(ep.is_stripped, ep.t_strip, self.t_stop)
        t_end = np.maximum(t_end, self.t_start * (1.0 + 1e-6))
        t_warped = self.t_start * ((t_end[:, None] / self.t_start) ** tau[None, :])

        x_pred = np.empty((n, m), dtype=np.float64)
        r_pred = np.empty((n, m), dtype=np.float64)

        for branch, mask in (("stripped", ep.is_stripped), ("retained", ~ep.is_stripped)):
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                continue
            mx = self.stage2[(branch, "x")]
            mr = self.stage2[(branch, "r")]
            x_e_safe = self._safe_x_end(x_init[idx], ep.X_end[idx])

            x_re = mx.predict_shapes(
                params[idx],
                tau,
                t_start=self.t_start,
                t_end=t_end[idx],
                t_strip=ep.t_strip[idx],
                x_end=x_e_safe,
                batch_size=batch_size,
            )
            r_re = mr.predict_shapes(
                params[idx],
                tau,
                t_start=self.t_start,
                t_end=t_end[idx],
                t_strip=ep.t_strip[idx],
                x_end=x_e_safe,
                batch_size=batch_size,
            )
            x_pred[idx] = self._unrescale_x(x_re, x_init[idx], ep.X_end[idx])
            r_pred[idx] = self._unrescale_r(
                r_re, ep.R_core[idx], ep.R_init[idx], ep.R_end[idx], mr.r_scale
            )

        return t_warped, x_pred, r_pred, ep

    def predict_at_times(
        self,
        params: NDArray[np.float64],
        t_eval: NDArray[np.float64],
        *,
        r_init: NDArray[np.float64] | None = None,
        endpoints: EndpointBundle | None = None,
        batch_size: int = EVAL_BATCH_SIZE,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], EndpointBundle]:
        """Predict physical (X(t), R_tr(t)) at arbitrary physical times t_eval [Myr]."""
        if endpoints is None:
            if r_init is None:
                raise ValueError("Provide either `endpoints` or `r_init`.")
            ep = self.stage1.predict(params, r_init=r_init)
        else:
            ep = endpoints

        n, m = params.shape[0], t_eval.shape[0]
        x_init = np.maximum(params[:, 4], self.x_strip_thresh)

        t_end = np.where(ep.is_stripped, ep.t_strip, self.t_stop)
        t_end = np.maximum(t_end, self.t_start * (1.0 + 1e-6))

        log_t_rel = np.log(np.maximum(t_eval, self.t_start) / self.t_start)
        tau_2d = np.clip(log_t_rel[None, :] / np.log(t_end / self.t_start)[:, None], 0.0, 1.0)

        x_pred = np.empty((n, m), dtype=np.float64)
        r_pred = np.empty((n, m), dtype=np.float64)

        for branch, mask in (("stripped", ep.is_stripped), ("retained", ~ep.is_stripped)):
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                continue
            mx = self.stage2[(branch, "x")]
            mr = self.stage2[(branch, "r")]
            x_e_safe = self._safe_x_end(x_init[idx], ep.X_end[idx])

            x_re = mx.predict_shapes(
                params[idx],
                tau_2d[idx],
                t_start=self.t_start,
                t_end=t_end[idx],
                t_strip=ep.t_strip[idx],
                x_end=x_e_safe,
                batch_size=batch_size,
            )
            r_re = mr.predict_shapes(
                params[idx],
                tau_2d[idx],
                t_start=self.t_start,
                t_end=t_end[idx],
                t_strip=ep.t_strip[idx],
                x_end=x_e_safe,
                batch_size=batch_size,
            )
            x_pred[idx] = self._unrescale_x(x_re, x_init[idx], ep.X_end[idx])
            r_pred[idx] = self._unrescale_r(
                r_re, ep.R_core[idx], ep.R_init[idx], ep.R_end[idx], mr.r_scale
            )

        return x_pred, r_pred, ep


# =============================================================================
# SPLIT RECONSTRUCTION & ORACLE HELPERS
# =============================================================================


def reconstruct_stage2_test_indices(
    dataset: dict[str, NDArray[Any]],
    stage2: dict[tuple[str, str], LoadedStage2Model],
) -> dict[tuple[str, str], NDArray[np.int64]]:
    """Reproduce the exact global row indices held out as test sets in Stage 2."""
    is_str = dataset["is_stripped"]
    x_w = dataset["X_warped"]
    r_w = dataset["Rtr_warped"]

    out: dict[tuple[str, str], NDArray[np.int64]] = {}
    for (branch, target), m in stage2.items():
        branch_mask = is_str if branch == "stripped" else ~is_str
        if target == "x":
            valid = np.all(np.isfinite(x_w) & (x_w > 0.0), axis=1)
            log10_x = np.full_like(x_w, np.nan)
            log10_x[valid] = np.log10(x_w[valid])
            dx = log10_x[:, 0] - log10_x[:, -1]
            idx = np.flatnonzero(branch_mask & valid & (dx > MIN_TRACK_SPAN))
        else:
            valid = np.all(np.isfinite(r_w) & (r_w > 0.0), axis=1)
            if m.r_scale == "log":
                log_r = np.full_like(r_w, np.nan)
                log_r[valid] = np.log(r_w[valid])
                dr = log_r[:, 0] - log_r[:, -1]
                idx = np.flatnonzero(branch_mask & valid & (dr > MIN_TRACK_SPAN))
            else:
                dr = r_w[:, 0] - r_w[:, -1]
                idx = np.flatnonzero(branch_mask & valid & (np.abs(dr) > MIN_TRACK_SPAN))

        rng = np.random.default_rng(SEED)
        perm = rng.permutation(len(idx))
        n_test = max(1, int(TEST_FRAC * len(idx)))
        out[(branch, target)] = np.sort(idx[perm[:n_test]])
    return out


def oracle_endpoints_from_dataset(
    dataset: dict[str, NDArray[Any]],
    idx: NDArray[np.int64],
) -> EndpointBundle:
    is_str = dataset["is_stripped"][idx]
    t_strip = dataset["t_strip"][idx]
    r_core = dataset["R_core"][idx]
    x_w = dataset["X_warped"][idx]
    r_w = dataset["Rtr_warped"][idx]
    m_star = dataset["params"][idx, 1]

    f_strip = np.full(idx.size, np.nan, dtype=np.float64)
    valid_ts = is_str & np.isfinite(t_strip) & (t_strip > 0.0)
    if np.any(valid_ts):
        f_strip[valid_ts] = np.asarray(
            t_strip_to_fluence(t_strip[valid_ts], m_star[valid_ts]), dtype=np.float64
        )

    return EndpointBundle(
        p_retained=(~is_str).astype(np.float64),
        p_strip=is_str.astype(np.float64),
        is_stripped=is_str,
        f_strip=f_strip,
        t_strip=np.where(is_str, t_strip, np.nan),
        X_end=x_w[:, -1].copy(),
        R_core=r_core.copy(),
        R_init=r_w[:, 0].copy(),
        R_end=np.where(is_str, r_core, r_w[:, -1]),
        R_end_str_ml=np.where(is_str, r_core, np.nan),
    )


def eval_true_tracks_at_times(
    dataset: dict[str, NDArray[Any]],
    idx: NDArray[np.int64],
    t_eval: NDArray[np.float64],
    t_start: float,
    t_stop: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Interpolate ground-truth warped tracks onto common physical times t_eval [Myr]."""
    is_str = dataset["is_stripped"][idx]
    t_strip = dataset["t_strip"][idx]
    x_w = dataset["X_warped"][idx]
    r_w = dataset["Rtr_warped"][idx]

    t_end = np.where(is_str & np.isfinite(t_strip), t_strip, t_stop)
    t_end = np.maximum(t_end, t_start * (1.0 + 1e-6))

    log_t_rel = np.log(np.maximum(t_eval, t_start) / t_start)
    tau_2d = np.clip(log_t_rel[None, :] / np.log(t_end / t_start)[:, None], 0.0, 1.0)

    log10_x = _interp_uniform_tau(np.log10(np.maximum(x_w, 1e-30)), tau_2d)
    log_r = _interp_uniform_tau(np.log(np.maximum(r_w, 1e-12)), tau_2d)
    return 10.0 ** log10_x, np.exp(log_r)


def eval_stage1_with_oracle_shapes(
    dataset: dict[str, NDArray[Any]],
    idx: NDArray[np.int64],
    pred_ep: EndpointBundle,
    t_eval: NDArray[np.float64],
    t_start: float,
    t_stop: float,
    x_strip_thresh: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Combine predicted Stage 1 endpoints with true normalized shapes (isolates Stage 1 error)."""
    x_w = dataset["X_warped"][idx]
    r_w = dataset["Rtr_warped"][idx]
    x_init = np.maximum(dataset["params"][idx, 4], x_strip_thresh)

    log10_x_w = np.log10(np.maximum(x_w, 1e-30))
    dx_true = log10_x_w[:, 0:1] - log10_x_w[:, -1:]
    x_re_true = np.where(
        dx_true > 1e-9,
        np.clip((log10_x_w - log10_x_w[:, -1:]) / np.maximum(dx_true, 1e-9), 0.0, 1.0),
        1.0,
    )

    log_r_w = np.log(np.maximum(r_w, 1e-12))
    dr_true = log_r_w[:, 0:1] - log_r_w[:, -1:]
    r_re_true = np.where(
        np.abs(dr_true) > 1e-9,
        np.clip((log_r_w - log_r_w[:, -1:]) / np.where(np.abs(dr_true) > 1e-9, dr_true, 1.0), 0.0, 1.0),
        1.0,
    )

    t_end_pred = np.where(pred_ep.is_stripped, pred_ep.t_strip, t_stop)
    t_end_pred = np.maximum(t_end_pred, t_start * (1.0 + 1e-6))
    tau_2d = np.clip(
        np.log(np.maximum(t_eval, t_start) / t_start)[None, :]
        / np.log(t_end_pred / t_start)[:, None],
        0.0,
        1.0,
    )

    x_re_t = _interp_uniform_tau(x_re_true, tau_2d)
    r_re_t = _interp_uniform_tau(r_re_true, tau_2d)

    x_end_safe = np.clip(pred_ep.X_end, x_strip_thresh, x_init)
    log10_x_end_p = np.log10(np.maximum(x_end_safe, 1e-30))[:, None]
    log10_x_init = np.log10(x_init)[:, None]
    x_out = 10.0 ** (log10_x_end_p + x_re_t * (log10_x_init - log10_x_end_p))

    r_end_safe = np.clip(pred_ep.R_end, pred_ep.R_core, np.maximum(pred_ep.R_init, pred_ep.R_core))
    log_r_end_p = np.log(np.maximum(r_end_safe, 1e-12))[:, None]
    log_r_init_p = np.log(np.maximum(pred_ep.R_init, 1e-12))[:, None]
    r_out = np.exp(log_r_end_p + r_re_t * (log_r_init_p - log_r_end_p))
    return x_out, r_out


# =============================================================================
# DIAGNOSTIC REPORTING & PLOTTING
# =============================================================================


def print_stage2_curriculum_history(stage2: dict[tuple[str, str], LoadedStage2Model]) -> None:
    print("\n" + "=" * 78)
    print("STAGE 2 CURRICULUM HISTORY (from saved checkpoints)")
    print("=" * 78)
    for (branch, target), m in stage2.items():
        unit = "dex" if target == "x" else "Re"
        print(f"\n  {branch}/{target} (final K={m.n_stages}, r_scale={m.r_scale}, snap={m.has_snap}):")
        for row in m.stage_history:
            rel = f" | rel p99={100.0 * row['rel_p99']:.2f}%" if "rel_p99" in row else ""
            print(
                f"    K={row['k']} | val_loss={row['loss']:.6e} | re_MAE={row['mae_re']:.4f} | "
                f"phys MAE={row['phys_mae']:.4f} p99={row['phys_p99']:.4f} {unit}{rel}"
            )


def plot_stage2_curriculum(
    stage2: dict[tuple[str, str], LoadedStage2Model],
    out_dir: Path,
) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8))
    fig.suptitle("Stage 2 Curriculum Convergence (K=1..N)", fontsize=13)

    order = [
        ("retained", "x", axes[0, 0], "dex"),
        ("stripped", "x", axes[0, 1], "dex"),
        ("retained", "r", axes[1, 0], "Re"),
        ("stripped", "r", axes[1, 1], "Re"),
    ]
    for branch, target, ax, unit in order:
        m = stage2[(branch, target)]
        ks = [r["k"] for r in m.stage_history]
        losses = [r["loss"] for r in m.stage_history]
        p99s = [r["phys_p99"] for r in m.stage_history]

        ax.plot(ks, losses, "o-", color="tab:blue")
        ax.set_yscale("log")
        ax.set_xlabel("Kumaraswamy components, K")
        ax.set_ylabel("Validation loss", color="tab:blue")
        ax.tick_params(axis="y", labelcolor="tab:blue")
        ax.set_xticks(ks)
        ax.set_title(f"{branch}/{target} (final K={m.n_stages})")
        ax.grid(alpha=0.25)

        ax2 = ax.twinx()
        ax2.plot(ks, p99s, "s--", color="tab:red")
        ax2.set_ylabel(f"Phys p99 [{unit}]", color="tab:red")
        ax2.tick_params(axis="y", labelcolor="tab:red")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if SAVE_PLOTS:
        fig.savefig(out_dir / "fig1_stage2_curriculum.png", dpi=160)
    return fig


def plot_stage1_diagnostics(
    oracle_ep: EndpointBundle,
    pred_ep_true_branch: EndpointBundle,
    out_dir: Path,
) -> plt.Figure:
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.2))
    fig.suptitle("Stage 1 Diagnostics: FIVE_two_stage_emulator.joblib", fontsize=13)
    rng = np.random.default_rng(SEED)

    def _scatter_parity(
        ax: plt.Axes,
        true_v: NDArray[np.float64],
        pred_v: NDArray[np.float64],
        title: str,
        xlabel: str,
        log_axes: bool = False,
        max_pts: int = 8000,
    ) -> None:
        mask = np.isfinite(true_v) & np.isfinite(pred_v)
        if log_axes:
            mask &= (true_v > 0.0) & (pred_v > 0.0)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            ax.set_title(f"{title} (no valid pts)")
            return
        if idx.size > max_pts:
            idx = rng.choice(idx, size=max_pts, replace=False)
        ax.scatter(true_v[idx], pred_v[idx], s=3, alpha=0.25, color="tab:blue", rasterized=True)
        lo = min(float(true_v[idx].min()), float(pred_v[idx].min()))
        hi = max(float(true_v[idx].max()), float(pred_v[idx].max()))
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.2)
        if log_axes:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel(f"True {xlabel}")
        ax.set_ylabel(f"Pred {xlabel}")
        ax.grid(alpha=0.25)

    str_m = oracle_ep.is_stripped
    ret_m = ~str_m

    # 1. Stripping classifier separation
    ax0 = axes[0, 0]
    ax0.hist(pred_ep_true_branch.p_strip[ret_m], bins=40, alpha=0.65, label="True retained", color="tab:blue")
    ax0.hist(pred_ep_true_branch.p_strip[str_m], bins=40, alpha=0.65, label="True stripped", color="tab:orange")
    ax0.axvline(1.0 - RETAINED_PROB_THRESHOLD, color="k", linestyle="--", linewidth=1.2)
    ax0.set_yscale("log")
    ax0.set_title("Classifier Separation: P(stripped)")
    ax0.set_xlabel("Predicted P(stripped) = 1 - P(retained)")
    ax0.set_ylabel("Count (log)")
    ax0.legend(fontsize=8)
    ax0.grid(alpha=0.25)

    # 2. Stripped fluence parity
    _scatter_parity(
        axes[0, 1],
        oracle_ep.f_strip[str_m],
        pred_ep_true_branch.f_strip[str_m],
        "Stripped: Fluence f_strip",
        "f_strip",
        log_axes=False,
    )

    # 3. Stripped time parity
    _scatter_parity(
        axes[0, 2],
        oracle_ep.t_strip[str_m],
        pred_ep_true_branch.t_strip[str_m],
        "Stripped: t_strip [Myr]",
        "t_strip [Myr]",
        log_axes=True,
    )

    # 4. Retained X_end parity
    _scatter_parity(
        axes[1, 0],
        oracle_ep.X_end[ret_m],
        pred_ep_true_branch.X_end[ret_m],
        "Retained: Final X_end",
        "X_end",
        log_axes=True,
    )

    # 5. Retained R_end parity
    _scatter_parity(
        axes[1, 1],
        oracle_ep.R_end[ret_m],
        pred_ep_true_branch.R_end[ret_m],
        "Retained: Final Radius R_end [Re]",
        "R_end [Re]",
        log_axes=True,
    )

    # 6. Stripped R_end ML vs True R_core
    _scatter_parity(
        axes[1, 2],
        oracle_ep.R_core[str_m],
        pred_ep_true_branch.R_end_str_ml[str_m],
        "Stripped: ML R_end vs True R_core [Re]",
        "R_core [Re]",
        log_axes=False,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if SAVE_PLOTS:
        fig.savefig(out_dir / "fig2_stage1_endpoints.png", dpi=160)
    return fig


def plot_error_decomposition(
    err_dict: dict[str, dict[str, NDArray[np.float64]]],
    out_dir: Path,
) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))
    fig.suptitle("Error Attribution on Physical Time Grid [10, 5000] Myr (Per-Track MAE)", fontsize=13)

    panels = [
        ("retained", "x", axes[0, 0], "Retained: |d log10 X| track MAE [dex]"),
        ("stripped", "x", axes[0, 1], "Stripped: |d log10 X| track MAE [dex]"),
        ("retained", "r", axes[1, 0], "Retained: |d R_tr| track MAE [Re]"),
        ("stripped", "r", axes[1, 1], "Stripped: |d R_tr| track MAE [Re]"),
    ]
    styles = [
        ("stage2_only", "Stage 2 only (oracle endpoints)", "tab:green", "--"),
        ("stage1_only", "Stage 1 joblib only (true shapes)", "tab:orange", ":"),
        ("full_2stage", "Full 2-Stage pipeline", "magenta", "-"),
    ]

    for branch, target, ax, title in panels:
        bucket = err_dict[f"{branch}_{target}"]
        for key, label, color, ls in styles:
            vals = np.sort(bucket[key])
            ccdf = 1.0 - np.arange(1, vals.size + 1) / vals.size
            p99 = float(np.quantile(vals, 0.99))
            ax.plot(
                np.maximum(vals, 1e-6),
                ccdf,
                color=color,
                linestyle=ls,
                linewidth=1.8,
                label=f"{label} (p99={p99:.4f})",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1.0)
        ax.set_title(title)
        ax.set_xlabel("Track MAE")
        ax.set_ylabel("Fraction of planets exceeding error")
        ax.legend(fontsize=7.8)
        ax.grid(alpha=0.25, which="both")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if SAVE_PLOTS:
        fig.savefig(out_dir / "fig3_two_stage_error_cdf.png", dpi=160)
    return fig


def plot_sample_tracks(
    t_eval: NDArray[np.float64],
    params: NDArray[np.float64],
    x_true: NDArray[np.float64],
    r_true: NDArray[np.float64],
    x_s2: NDArray[np.float64],
    r_s2: NDArray[np.float64],
    x_full: NDArray[np.float64],
    r_full: NDArray[np.float64],
    is_str_true: NDArray[np.bool_],
    is_str_pred: NDArray[np.bool_],
    out_dir: Path,
) -> plt.Figure:
    fig, axes = plt.subplots(4, 4, figsize=(16.5, 12.0), sharex=True)
    fig.suptitle(
        "Physical Time Track Comparison: RK45 True vs Stage 2 (Oracle EP) vs Full 2-Stage (Joblib + Kuma)",
        fontsize=13,
    )

    x_track_mae = np.mean(
        np.abs(np.log10(np.maximum(x_full, 1e-30)) - np.log10(np.maximum(x_true, 1e-30))),
        axis=1,
    )
    r_track_mae = np.mean(np.abs(r_full - r_true), axis=1)

    row_specs = [
        ("Retained X", ~is_str_true, x_track_mae, x_true, x_s2, x_full, "X", True),
        ("Stripped X", is_str_true, x_track_mae, x_true, x_s2, x_full, "X", True),
        ("Retained R", ~is_str_true, r_track_mae, r_true, r_s2, r_full, "R_tr [Re]", False),
        ("Stripped R", is_str_true, r_track_mae, r_true, r_s2, r_full, "R_tr [Re]", False),
    ]
    quantiles = [("p50 (median)", 0.50), ("p95", 0.95), ("p99", 0.99), ("p99.9", 0.999)]

    for row_i, (rname, mask, metric, y_t, y_2, y_f, ylabel, is_log_y) in enumerate(row_specs):
        sub = np.flatnonzero(mask)
        if sub.size == 0:
            continue
        order = sub[np.argsort(metric[sub])]
        for col_i, (qlabel, q) in enumerate(quantiles):
            ax = axes[row_i, col_i]
            pick = int(order[min(int(q * (order.size - 1)), order.size - 1)])
            p = params[pick]
            ax.plot(t_eval, y_t[pick], color="0.15", linewidth=1.8, label="RK45 True")
            ax.plot(t_eval, y_2[pick], color="tab:green", linestyle="--", linewidth=1.4, label="Stage 2 (Oracle EP)")
            ax.plot(t_eval, y_f[pick], color="magenta", linestyle="-.", linewidth=1.6, label="Full 2-Stage")
            ax.set_xscale("log")
            if is_log_y:
                ax.set_yscale("log")
            mis_flag = " [MISCLF]" if (is_str_true[pick] != is_str_pred[pick]) else ""
            unit = "dex" if is_log_y else "Re"
            ax.set_title(
                f"{rname} {qlabel}: {metric[pick]:.3f} {unit}{mis_flag}\n"
                f"P={p[0]:.1f}d M*={p[1]:.2f} Mc={p[2]:.1f} X0={p[4]:.3f}",
                fontsize=7.8,
            )
            if col_i == 0:
                ax.set_ylabel(ylabel, fontsize=8.5)
            if row_i == 3:
                ax.set_xlabel("Time [Myr]", fontsize=8.5)
            if row_i == 0 and col_i == 0:
                ax.legend(fontsize=7.2)
            ax.grid(alpha=0.2)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if SAVE_PLOTS:
        fig.savefig(out_dir / "fig4_worst_and_median_tracks.png", dpi=160)
    return fig


# =============================================================================
# MAIN EVALUATION
# =============================================================================


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}\nUpdate INPUT_PATH at the top of this script."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(TORCH_DEVICE)
    print(f"PyTorch device: {device} | Dataset: {INPUT_PATH.name}")

    # 1. Load dataset
    with np.load(INPUT_PATH) as d:
        dataset: dict[str, NDArray[Any]] = {
            "tau": np.asarray(d["tau"], dtype=np.float64),
            "params": np.asarray(d["params"], dtype=np.float64),
            "R_core": np.asarray(d["R_core"], dtype=np.float64).ravel(),
            "is_stripped": np.asarray(d["is_stripped"], dtype=bool).ravel(),
            "t_strip": np.asarray(d["t_strip"], dtype=np.float64).ravel(),
            "t_warped": np.asarray(d["t_warped"], dtype=np.float64),
            "X_warped": np.asarray(d["X_warped"], dtype=np.float64),
            "Rtr_warped": np.asarray(d["Rtr_warped"], dtype=np.float64),
        }

    tau = dataset["tau"]
    is_str = dataset["is_stripped"]
    t_start = float(np.nanmedian(dataset["t_warped"][:, 0]))
    t_stop = float(np.nanmedian(dataset["t_warped"][~is_str, -1]))
    x_strip_thresh = float(np.nanmedian(dataset["X_warped"][is_str, -1]))
    print(
        f"Loaded N={len(is_str):,} tracks ({int(is_str.sum()):,} stripped, "
        f"{int((~is_str).sum()):,} retained) | t=[{t_start:g}, {t_stop:g}] Myr | "
        f"X_strip={x_strip_thresh:.2e}"
    )

    # 2. Load Stage 1 (existing joblib) and Stage 2 (trained Kumaraswamy checkpoints)
    stage1 = JoblibStage1Emulator(
        STAGE1_JOBLIB_PATH,
        t_start=t_start,
        t_stop=t_stop,
        x_strip_thresh=x_strip_thresh,
        retained_prob_threshold=RETAINED_PROB_THRESHOLD,
        use_analytic_rcore=USE_ANALYTIC_RCORE_FOR_STRIPPED,
    )
    stage2 = load_stage2_models(STAGE2_DIR, device)
    print_stage2_curriculum_history(stage2)

    # 3. Reconstruct exact Stage 2 held-out test split (intersection of X and R test sets per branch)
    s2_test_map = reconstruct_stage2_test_indices(dataset, stage2)
    ret_eval_idx = np.intersect1d(s2_test_map[("retained", "x")], s2_test_map[("retained", "r")])
    str_eval_idx = np.intersect1d(s2_test_map[("stripped", "x")], s2_test_map[("stripped", "r")])
    eval_idx = np.concatenate([ret_eval_idx, str_eval_idx])
    print(
        f"\nEvaluating on Stage 2 held-out test intersection: "
        f"n_ret={len(ret_eval_idx):,}, n_str={len(str_eval_idx):,}, total={len(eval_idx):,}"
    )
    print(
        "  Note: R_init uses exact static t_start radius (Rtr_warped[:, 0]); "
        f"stripped R_end uses {'analytic Core_Radius' if USE_ANALYTIC_RCORE_FOR_STRIPPED else 'joblib ML R_end'}."
    )

    emulator = TwoStageEmulator(stage1, stage2)

    # =========================================================================
    # 4. STAGE 1 (JOBLIB) STANDALONE EVALUATION
    # =========================================================================
    print("\n" + "=" * 78)
    print(f"STAGE 1 STANDALONE EVALUATION: {STAGE1_JOBLIB_PATH.name} (n={len(eval_idx):,})")
    print("=" * 78)

    e_params = dataset["params"][eval_idx]
    oracle_ep = oracle_endpoints_from_dataset(dataset, eval_idx)
    pred_ep = stage1.predict(e_params, r_init=oracle_ep.R_init)
    pred_ep_true_branch = stage1.predict(
        e_params, r_init=oracle_ep.R_init, force_branch=oracle_ep.is_stripped
    )

    # Check classifier against both NPZ `is_stripped` and joblib's `EVAL_THRESH = 1e-3`
    for cls_label, y_true_str in (
        (f"vs NPZ is_stripped (X <= {x_strip_thresh:.1e})", oracle_ep.is_stripped),
        (f"vs joblib EVAL_THRESH (X_end <= {STAGE1_EVAL_THRESH:.1e})", oracle_ep.X_end <= STAGE1_EVAL_THRESH),
    ):
        y_pred_str = pred_ep.is_stripped
        tp = int(np.sum(y_true_str & y_pred_str))
        tn = int(np.sum((~y_true_str) & (~y_pred_str)))
        fp = int(np.sum((~y_true_str) & y_pred_str))
        fn = int(np.sum(y_true_str & (~y_pred_str)))
        acc = (tp + tn) / len(y_true_str)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        auc = _roc_auc(y_true_str, pred_ep.p_strip)
        print(
            f"  Classifier {cls_label}:\n"
            f"    Acc={100 * acc:.3f}% | ROC-AUC={auc:.5f} | Prec={100 * prec:.2f}% | "
            f"Rec={100 * rec:.2f}% | TP={tp:,} TN={tn:,} FP={fp:,} FN={fn:,}"
        )

    str_m = oracle_ep.is_stripped
    ret_m = ~str_m

    # Count retained planets sitting in the (x_strip_thresh, EVAL_THRESH] gap
    gap_count = int(np.sum(ret_m & (oracle_ep.X_end <= STAGE1_EVAL_THRESH)))
    if gap_count > 0:
        print(
            f"  Note: {gap_count:,} retained test planets have X_end in "
            f"({x_strip_thresh:.1e}, {STAGE1_EVAL_THRESH:.1e}] (labeled 0/stripped during joblib clf training)."
        )

    f_abs = np.abs(pred_ep_true_branch.f_strip[str_m] - oracle_ep.f_strip[str_m])
    ts_dex = np.abs(
        np.log10(np.maximum(pred_ep_true_branch.t_strip[str_m], 1e-6))
        - np.log10(np.maximum(oracle_ep.t_strip[str_m], 1e-6))
    )
    ts_rel = np.abs(pred_ep_true_branch.t_strip[str_m] - oracle_ep.t_strip[str_m]) / oracle_ep.t_strip[str_m]
    xe_dex = np.abs(
        np.log10(np.maximum(pred_ep_true_branch.X_end[ret_m], 1e-30))
        - np.log10(np.maximum(oracle_ep.X_end[ret_m], 1e-30))
    )
    re_ret_abs = np.abs(pred_ep_true_branch.R_end[ret_m] - oracle_ep.R_end[ret_m])
    re_ret_rel = re_ret_abs / oracle_ep.R_end[ret_m]
    re_str_ml_abs = np.abs(pred_ep_true_branch.R_end_str_ml[str_m] - oracle_ep.R_core[str_m])
    rc_analytic_abs = np.abs(pred_ep_true_branch.R_core - oracle_ep.R_core)

    print("\n  Endpoint Regressor Accuracy (evaluated on true branch):")
    for label, s_abs, unit, s_rel in (
        ("Stripped f_strip", _err_stats(f_abs), "flu", None),
        ("Stripped t_strip", _err_stats(ts_dex), "dex", _err_stats(100.0 * ts_rel)),
        ("Retained X_end", _err_stats(xe_dex), "dex", None),
        ("Retained R_end", _err_stats(re_ret_abs), "Re", _err_stats(100.0 * re_ret_rel)),
        ("Stripped R_end (ML)", _err_stats(re_str_ml_abs), "Re", None),
        ("Analytic R_core", _err_stats(rc_analytic_abs), "Re", None),
    ):
        rel_txt = f" | rel MAE={s_rel['mae']:.2f}% p99={s_rel['p99']:.2f}%" if s_rel else ""
        print(
            f"    {label:<20s} | MAE={s_abs['mae']:.4f} | p50={s_abs['p50']:.4f} | "
            f"p95={s_abs['p95']:.4f} | p99={s_abs['p99']:.4f} {unit}{rel_txt}"
        )

    # =========================================================================
    # 5. TWO-STAGE ERROR DECOMPOSITION (PHYSICAL TIME & WARPED TAU)
    # =========================================================================
    print("\n" + "=" * 78)
    print(
        f"TWO-STAGE ERROR DECOMPOSITION ON PHYSICAL TIME GRID "
        f"(n_ret={len(ret_eval_idx):,}, n_str={len(str_eval_idx):,})"
    )
    print("=" * 78)

    t_eval = np.geomspace(t_start, t_stop, PHYS_TIME_POINTS)
    x_true_t, r_true_t = eval_true_tracks_at_times(dataset, eval_idx, t_eval, t_start, t_stop)
    x_s2_t, r_s2_t, _ = emulator.predict_at_times(e_params, t_eval, endpoints=oracle_ep)
    x_s1_t, r_s1_t = eval_stage1_with_oracle_shapes(
        dataset, eval_idx, pred_ep, t_eval, t_start, t_stop, x_strip_thresh
    )
    x_full_t, r_full_t, _ = emulator.predict_at_times(e_params, t_eval, endpoints=pred_ep)

    def _x_err_mat(pred: NDArray[np.float64], true: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.abs(np.log10(np.maximum(pred, 1e-30)) - np.log10(np.maximum(true, 1e-30)))

    def _r_err_mat(pred: NDArray[np.float64], true: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.abs(pred - true)

    j_is_str = oracle_ep.is_stripped
    j_correct_cls = j_is_str == pred_ep.is_stripped
    cdf_data: dict[str, dict[str, NDArray[np.float64]]] = {}

    for branch, bmask in (("retained", ~j_is_str), ("stripped", j_is_str)):
        print(
            f"\n  --- Branch: {branch.upper()} "
            f"(n={int(bmask.sum()):,}, clf acc vs NPZ={100 * np.mean(j_correct_cls[bmask]):.3f}%) ---"
        )
        for target, err_fn, true_arr, s2_arr, s1_arr, full_arr, unit in (
            ("x", _x_err_mat, x_true_t, x_s2_t, x_s1_t, x_full_t, "dex"),
            ("r", _r_err_mat, r_true_t, r_s2_t, r_s1_t, r_full_t, "Re"),
        ):
            e_s2 = err_fn(s2_arr[bmask], true_arr[bmask])
            e_s1 = err_fn(s1_arr[bmask], true_arr[bmask])
            e_full = err_fn(full_arr[bmask], true_arr[bmask])
            e_full_ok = err_fn(full_arr[bmask & j_correct_cls], true_arr[bmask & j_correct_cls])

            cdf_data[f"{branch}_{target}"] = {
                "stage2_only": np.mean(e_s2, axis=1),
                "stage1_only": np.mean(e_s1, axis=1),
                "full_2stage": np.mean(e_full, axis=1),
            }

            print(f"    Target {target.upper()} [{unit}] (pointwise over {PHYS_TIME_POINTS} physical times):")
            for mlabel, mat, ref_true in (
                ("Stage 2 only (oracle EP)", e_s2, true_arr[bmask]),
                ("Stage 1 joblib (true shp)", e_s1, true_arr[bmask]),
                ("Full 2-Stage (all tracks)", e_full, true_arr[bmask]),
                ("Full 2-Stage (clf ok)", e_full_ok, true_arr[bmask & j_correct_cls]),
            ):
                st = _err_stats(mat)
                rel_str = ""
                if target == "r":
                    rel_st = _err_stats(100.0 * mat / np.maximum(ref_true, 1e-12))
                    rel_str = f" | rel MAE={rel_st['mae']:.2f}% p99={rel_st['p99']:.2f}%"
                print(
                    f"      {mlabel:<26s} | MAE={st['mae']:.4f} | p95={st['p95']:.4f} | "
                    f"p99={st['p99']:.4f} {unit}{rel_str}"
                )

    # Warped-tau apples-to-apples check on correctly classified tracks
    print("\n" + "=" * 78)
    print("WARPED-TAU COMPARISON (correctly classified tracks, direct vs X_warped / Rtr_warped)")
    print("=" * 78)
    _, x_w_s2, r_w_s2, _ = emulator.predict_warped(e_params, tau, endpoints=oracle_ep)
    _, x_w_full, r_w_full, _ = emulator.predict_warped(e_params, tau, endpoints=pred_ep)
    x_w_true = dataset["X_warped"][eval_idx]
    r_w_true = dataset["Rtr_warped"][eval_idx]

    for branch, bmask in (("retained", (~j_is_str) & j_correct_cls), ("stripped", j_is_str & j_correct_cls)):
        ex2 = _err_stats(_x_err_mat(x_w_s2[bmask], x_w_true[bmask]))
        exf = _err_stats(_x_err_mat(x_w_full[bmask], x_w_true[bmask]))
        er2 = _err_stats(_r_err_mat(r_w_s2[bmask], r_w_true[bmask]))
        erf = _err_stats(_r_err_mat(r_w_full[bmask], r_w_true[bmask]))
        rr2 = _err_stats(100.0 * _r_err_mat(r_w_s2[bmask], r_w_true[bmask]) / r_w_true[bmask])
        rrf = _err_stats(100.0 * _r_err_mat(r_w_full[bmask], r_w_true[bmask]) / r_w_true[bmask])
        print(
            f"  {branch:<8s} X | Stage2 MAE={ex2['mae']:.4f} p99={ex2['p99']:.4f} dex "
            f"-> Full MAE={exf['mae']:.4f} p99={exf['p99']:.4f} dex"
        )
        print(
            f"  {branch:<8s} R | Stage2 MAE={er2['mae']:.4f} p99={er2['p99']:.4f} Re ({rr2['p99']:.2f}%) "
            f"-> Full MAE={erf['mae']:.4f} p99={erf['p99']:.4f} Re ({rrf['p99']:.2f}%)"
        )

    # =========================================================================
    # 6. THROUGHPUT BENCHMARK (Stage 1 joblib + Stage 2 PyTorch)
    # =========================================================================
    bench_n = min(BENCHMARK_N, len(e_params))
    b_params = e_params[:bench_n]
    b_r_init = oracle_ep.R_init[:bench_n]

    _ = emulator.predict_at_times(b_params[:256], t_eval, r_init=b_r_init[:256])  # warmup
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    b_ep = stage1.predict(b_params, r_init=b_r_init)
    t1 = perf_counter()
    _ = emulator.predict_at_times(b_params, t_eval, endpoints=b_ep)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t2 = perf_counter()

    dt_s1 = t1 - t0
    dt_s2 = t2 - t1
    dt_tot = t2 - t0
    print("\n" + "=" * 78)
    print(
        f"INFERENCE BENCHMARK ({bench_n:,} full 128-pt tracks, PyTorch={device}):\n"
        f"  Stage 1 (joblib TF): {dt_s1:.3f}s ({bench_n / max(dt_s1, 1e-9):,.0f} planets/s)\n"
        f"  Stage 2 (Kuma PyT):  {dt_s2:.3f}s ({bench_n / max(dt_s2, 1e-9):,.0f} planets/s)\n"
        f"  Total End-to-End:    {dt_tot:.3f}s ({bench_n / max(dt_tot, 1e-9):,.0f} planets/s | "
        f"{1e6 * dt_tot / bench_n:.1f} us/planet)"
    )
    print("=" * 78)

    # =========================================================================
    # 7. DIAGNOSTIC FIGURES
    # =========================================================================
    plot_stage2_curriculum(stage2, OUTPUT_DIR)
    plot_stage1_diagnostics(oracle_ep, pred_ep_true_branch, OUTPUT_DIR)
    plot_error_decomposition(cdf_data, OUTPUT_DIR)
    plot_sample_tracks(
        t_eval,
        e_params,
        x_true_t,
        r_true_t,
        x_s2_t,
        r_s2_t,
        x_full_t,
        r_full_t,
        j_is_str,
        pred_ep.is_stripped,
        OUTPUT_DIR,
    )
    if SAVE_PLOTS:
        print(f"Saved diagnostic figures to {OUTPUT_DIR}")
    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()