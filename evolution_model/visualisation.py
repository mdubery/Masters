from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import constants as const
import filtering
import mass_fraction_evolver
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider
from scipy.optimize import least_squares
import torch
import torch.nn as nn
from track_rescaling import rescale_track

# =============================================================================
# CONFIGURATION
# =============================================================================

# Directory containing the trained curriculum checkpoints (.pt files)
MODEL_DIR: Path = Path(__file__).parent
MODEL_FILES: dict[tuple[str, str], str] = {
    ("retained", "x"): "kuma_curr_retained_x.pt",
    ("stripped", "x"): "kuma_curr_stripped_x.pt",
    ("retained", "r"): "kuma_curr_retained_r_log.pt",
    ("stripped", "r"): "kuma_curr_stripped_r_log_snap.pt",
}
NN_DEVICE: str = "cpu"            # "cpu" is fastest for single-track slider inference
SHOW_ORACLE_3K_FIT: bool = True   # Set False to skip per-drag scipy 3K fitting

INITIAL_PARAMS: dict[str, float] = {
    "X_int": 0.02,
    "P": 20.0,
    "M_s": 1.0,
    "M_c": 5.0,
    "rho": 0.0,
}

# Adjust min/max bounds and display formats here to match your solver's valid domain.
SLIDER_SPECS: list[tuple[str, str, float, float, str]] = [
    ("X_int", r"$\log_{10}(X_{\mathrm{int}})$", -3, -0.7, "%.2f"),
    ("P", r"$P$ [days]", 1.0, 100.0, "%.1f"),
    ("M_s", r"$M_\star$ [$M_\odot$]", 0.5, 2.0, "%.2f"),
    ("M_c", r"$M_c$ [$M_\oplus$]", 0.6, 20.0, "%.2f"),
    ("rho", r"$\rho$ (comp.)", -1.0, 1.0, "%.2f"),
]

FIT_TAU_GRID: np.ndarray = np.linspace(0.0, 1.0, 128, dtype=np.float64)
_KUMA_AB_MIN = 0.01
_KUMA_AB_MAX = 150.0


# =============================================================================
# CURRICULUM KUMARASWAMY MODEL LOADER
# =============================================================================


class StageHead(nn.Module):
    """Lightweight nonlinear head mapping trunk embedding -> one Kumaraswamy stage."""

    def __init__(
        self,
        trunk_dim: int,
        head_dim: int,
        out_dim: int,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(trunk_dim, head_dim),
            nn.SiLU(),
            nn.Linear(head_dim, out_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class GrowingKumaraswamyModel(nn.Module):
    """Inference mirror of the curriculum-trained Kumaraswamy architecture."""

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

        self.heads = nn.ModuleList()
        for stage_idx in range(n_stages):
            out_dim = 2 if stage_idx == 0 else 3
            self.heads.append(StageHead(trunk_dim, head_dim, out_dim))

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
    def _eval_kuma_interior(
        log_tau_int: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        a_log_t = a[:, None] * log_tau_int[None, :]
        v = (-torch.expm1(a_log_t)).clamp(min=1e-12)
        return torch.exp((b[:, None] * torch.log(v)).clamp(min=-80.0, max=0.0))

    def forward_interior(
        self,
        x: torch.Tensor,
        log_tau_int: torch.Tensor,
    ) -> torch.Tensor:
        h = self.trunk(x)
        raw0 = self.heads[0](h)
        a0, b0 = self._decode_ab(raw0[:, 0], raw0[:, 1])
        f = self._eval_kuma_interior(log_tau_int, a0, b0)

        for head in self.heads[1:]:
            raw = head(h)
            alpha = torch.sigmoid(raw[:, 0])[:, None]
            am, bm = self._decode_ab(raw[:, 1], raw[:, 2])
            km = self._eval_kuma_interior(log_tau_int, am, bm)
            f = (1.0 - alpha) * f + alpha * km

        if self.snap_head is not None:
            snap_c = 0.99 * torch.sigmoid(self.snap_head(h))
            f = snap_c + (1.0 - snap_c) * f
        return f

    def forward(self, x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((x.shape[0], tau.shape[0]), device=x.device, dtype=x.dtype)
        out[:, tau <= 0.0] = 1.0
        interior = (tau > 0.0) & (tau < 1.0)
        if torch.any(interior):
            out[:, interior] = self.forward_interior(x, torch.log(tau[interior]))
        return out

    @torch.no_grad()
    def predict_snap_c(self, x: torch.Tensor) -> float | None:
        if self.snap_head is None:
            return None
        h = self.trunk(x)
        return float((0.99 * torch.sigmoid(self.snap_head(h))).item())


@dataclass(frozen=True)
class LoadedKumaModel:
    model: GrowingKumaraswamyModel
    input_mean: np.ndarray
    input_std: np.ndarray
    feature_names: list[str]
    branch: str
    target: str
    r_scale: str
    n_stages: int
    has_snap: bool
    device: torch.device

    def _build_standardized_input(
        self,
        *,
        P: float,
        M_s: float,
        M_c: float,
        rho: float,
        X_int: float,
        t_start: float,
        t_end: float,
        t_strip_val: float,
        x_end: float,
    ) -> torch.Tensor:
        t_sat_val = t_sat(M_s)
        tau_sat = float(
            np.clip(
                np.log(t_sat_val / max(t_start, 1e-6))
                / np.log(max(t_end, t_start * (1.0 + 1e-9)) / max(t_start, 1e-6)),
                -1.0,
                2.0,
            )
        )
        t_eff = (
            t_strip_val
            if (np.isfinite(t_strip_val) and t_strip_val > 0.0)
            else t_end
        )
        feat_map: dict[str, float] = {
            "log10_P": float(np.log10(max(P, 1e-12))),
            "M_star": float(M_s),
            "M_core": float(M_c),
            "rho": float(rho),
            "log10_X_int": float(np.log10(max(X_int, 1e-30))),
            "tau_sat": tau_sat,
            "log10_t_strip": float(np.log10(max(t_eff, 1e-6))),
            "log10_X_ratio": float(np.log10(max(X_int / max(x_end, 1e-30), 1.0))),
        }
        raw = np.array([feat_map[name] for name in self.feature_names], dtype=np.float32)
        z = (raw - self.input_mean) / self.input_std
        return torch.from_numpy(z[None, :]).to(self.device)

    @torch.no_grad()
    def predict(
        self,
        tau: np.ndarray,
        **feature_kwargs: float,
    ) -> tuple[np.ndarray, float | None]:
        x_z = self._build_standardized_input(**feature_kwargs)
        tau_t = torch.from_numpy(np.asarray(tau, dtype=np.float32)).to(self.device)
        y = self.model(x_z, tau_t).squeeze(0).cpu().numpy().astype(np.float64)
        snap_c = self.model.predict_snap_c(x_z)
        return y, snap_c


def load_all_kuma_models(
    model_dir: Path,
    device_name: str = "cpu",
) -> dict[tuple[str, str], LoadedKumaModel]:
    """Load available trained curriculum checkpoints from model_dir."""
    device = torch.device(device_name)
    loaded: dict[tuple[str, str], LoadedKumaModel] = {}

    for key, filename in MODEL_FILES.items():
        path = model_dir / filename
        if not path.exists():
            print(f"[WARN] Checkpoint not found for {key}: {path}")
            continue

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

        loaded[key] = LoadedKumaModel(
            model=model,
            input_mean=np.asarray(ckpt["input_mean"], dtype=np.float32),
            input_std=np.asarray(ckpt["input_std"], dtype=np.float32),
            feature_names=list(ckpt["feature_names"]),
            branch=str(ckpt["branch"]),
            target=str(ckpt["target"]),
            r_scale=str(ckpt.get("r_scale", "log")),
            n_stages=int(cfg["n_stages"]),
            has_snap=bool(cfg["has_snap"]),
            device=device,
        )
        print(
            f"[OK] Loaded {key[0]}/{key[1]} (K={cfg['n_stages']}, "
            f"r_scale={ckpt.get('r_scale', 'n/a')}, snap={cfg['has_snap']}) <- {path.name}"
        )
    return loaded


# =============================================================================
# RESULT DATACLASSES & ORACLE 3K FITTER
# =============================================================================


@dataclass(frozen=True)
class Kumaraswamy3KFit:
    """Per-track oracle 3-component Kumaraswamy fit."""

    weights: np.ndarray
    a: np.ndarray
    b: np.ndarray
    tau_grid: np.ndarray
    y_grid: np.ndarray
    mae_rescaled: float
    max_err_rescaled: float


@dataclass(frozen=True)
class NNPrediction:
    """Trained curriculum Kumaraswamy neural emulator prediction."""

    branch: str
    n_stages: int
    r_scale: str
    snap_c: float | None
    tau_grid: np.ndarray
    y_re_plot: np.ndarray     # Matches the rescaled panel coordinates (log X, linear R)
    y_orig: np.ndarray        # Physical X or R_tr [Re]
    mae_rescaled: float
    mae_phys: float
    rel_mae_pct: float


@dataclass(frozen=True)
class EvolutionResult:
    t_myr: np.ndarray
    envelope_fraction: np.ndarray
    radius_earth: np.ndarray
    rk_envelope_fraction: float
    rk_radius: float
    t_strip: float
    T_re: np.ndarray
    X_re: np.ndarray
    R_re: np.ndarray
    X_re_final: float
    R_re_final: float
    vline_saturation: float
    vline_saturation_re: float
    t_strip_re: float
    fit_x: Kumaraswamy3KFit | None
    fit_r: Kumaraswamy3KFit | None
    fit_t_orig: np.ndarray
    fit_x_orig: np.ndarray
    fit_r_orig: np.ndarray
    fit_x_mae_dex: float
    fit_r_mae_re: float
    nn_x: NNPrediction | None
    nn_r: NNPrediction | None


def t_sat(M_star: float) -> float:
    """Return the saturation time of the stellar XUV flux, in Myr."""
    return 100.0 * (M_star ** (-1.0))


def _unpack_kuma3(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map unconstrained 8-vector [z0, z1, log_a(3), log_b(3)] -> (weights, a, b)."""
    logits = np.array([theta[0], theta[1], 0.0], dtype=np.float64)
    logits -= np.max(logits)
    exp_z = np.exp(logits)
    weights = exp_z / np.sum(exp_z)
    a = np.exp(theta[2:5])
    b = np.exp(theta[5:8])
    return weights, a, b


def eval_kuma3(
    tau: np.ndarray,
    weights: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Evaluate the 3-component Kumaraswamy mixture y(tau) on tau in [0, 1]."""
    tau = np.asarray(tau, dtype=np.float64)
    y = np.zeros_like(tau, dtype=np.float64)
    y[tau <= 0.0] = 1.0
    y[tau >= 1.0] = 0.0

    interior = (tau > 0.0) & (tau < 1.0)
    if np.any(interior):
        log_t = np.log(tau[interior])[:, None]
        a_log_t = a[None, :] * log_t
        v = np.maximum(-np.expm1(a_log_t), 1e-300)
        k = np.exp(np.clip(b[None, :] * np.log(v), -700.0, 0.0))
        y[interior] = k @ weights
    return y


def _kuma3_residual_and_jac(
    theta: np.ndarray,
    tau: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute residual y(tau) - target and exact (N, 8) Jacobian."""
    weights, a, b = _unpack_kuma3(theta)
    n = tau.size
    y = np.zeros(n, dtype=np.float64)
    jac = np.zeros((n, 8), dtype=np.float64)

    y[tau <= 0.0] = 1.0
    y[tau >= 1.0] = 0.0

    interior = (tau > 0.0) & (tau < 1.0)
    if np.any(interior):
        log_t = np.log(tau[interior])[:, None]
        a_log_t = a[None, :] * log_t
        u = np.exp(a_log_t)
        v = np.maximum(-np.expm1(a_log_t), 1e-300)
        log_v = np.log(v)

        b_log_v = b[None, :] * log_v
        k = np.exp(np.clip(b_log_v, -700.0, 0.0))
        y_int = k @ weights
        y[interior] = y_int

        jac[interior, 0] = weights[0] * (k[:, 0] - y_int)
        jac[interior, 1] = weights[1] * (k[:, 1] - y_int)

        expo = (b[None, :] - 1.0) * log_v
        v_pow = np.where(expo > -700.0, np.exp(np.clip(expo, -700.0, 700.0)), 0.0)
        jac[interior, 2:5] = -weights[None, :] * a[None, :] * b[None, :] * v_pow * u * log_t
        jac[interior, 5:8] = weights[None, :] * b[None, :] * k * log_v

    return y - target, jac


def fit_kumaraswamy_3k(
    tau_raw: np.ndarray,
    y_raw: np.ndarray,
    *,
    is_stripped: bool,
    tau_grid: np.ndarray = FIT_TAU_GRID,
) -> Kumaraswamy3KFit | None:
    """Fit a 3-component Kumaraswamy mixture to a rescaled [0, 1] track."""
    finite = np.isfinite(tau_raw) & np.isfinite(y_raw)
    if np.count_nonzero(finite) < 2:
        return None

    t_pts = np.asarray(tau_raw[finite], dtype=np.float64)
    y_pts = np.clip(np.asarray(y_raw[finite], dtype=np.float64), 0.0, 1.0)

    if is_stripped and t_pts[-1] < 1.0 - 1e-12:
        t_pts = np.append(t_pts, 1.0)
        y_pts = np.append(y_pts, 0.0)

    order = np.argsort(t_pts, kind="mergesort")
    t_pts = t_pts[order]
    y_pts = y_pts[order]
    t_pts, uniq_idx = np.unique(t_pts, return_index=True)
    y_pts = y_pts[uniq_idx]
    if t_pts.size < 2 or (t_pts[-1] - t_pts[0]) <= 1e-12:
        return None

    y_target = np.interp(tau_grid, t_pts, y_pts)
    y_target[0] = 1.0
    y_target[-1] = 0.0

    x0 = np.array(
        [
            0.0,
            0.0,
            np.log(0.35),
            np.log(1.50),
            np.log(6.00),
            np.log(3.00),
            np.log(1.50),
            np.log(0.60),
        ],
        dtype=np.float64,
    )
    lo_ab = np.log(_KUMA_AB_MIN)
    hi_ab = np.log(_KUMA_AB_MAX)
    lb = np.array([-12.0, -12.0, lo_ab, lo_ab, lo_ab, lo_ab, lo_ab, lo_ab])
    ub = np.array([12.0, 12.0, hi_ab, hi_ab, hi_ab, hi_ab, hi_ab, hi_ab])

    cache: dict[str, Any] = {"theta": None, "res": None, "jac": None}

    def _eval_cached(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if cache["theta"] is None or not np.array_equal(theta, cache["theta"]):
            r, j = _kuma3_residual_and_jac(theta, tau_grid, y_target)
            cache["theta"] = theta.copy()
            cache["res"] = r
            cache["jac"] = j
        return cache["res"], cache["jac"]

    opt = least_squares(
        fun=lambda th: _eval_cached(th)[0],
        x0=x0,
        jac=lambda th: _eval_cached(th)[1],
        bounds=(lb, ub),
        method="trf",
        ftol=1e-7,
        xtol=1e-7,
        gtol=1e-7,
        max_nfev=150,
    )

    weights, a, b = _unpack_kuma3(opt.x)
    sort_idx = np.argsort(a)
    weights = weights[sort_idx]
    a = a[sort_idx]
    b = b[sort_idx]

    y_grid = eval_kuma3(tau_grid, weights, a, b)
    err = np.abs(y_grid - y_target)

    return Kumaraswamy3KFit(
        weights=weights,
        a=a,
        b=b,
        tau_grid=tau_grid,
        y_grid=y_grid,
        mae_rescaled=float(np.mean(err)),
        max_err_rescaled=float(np.max(err)),
    )


def _format_nn_line(label: str, pred: NNPrediction | None, unit: str) -> str:
    if pred is None:
        return f"{label}: N/A"
    snap_str = f", snap_c={pred.snap_c:.3f}" if pred.snap_c is not None else ""
    rel_str = f" ({pred.rel_mae_pct:.2f}%)" if np.isfinite(pred.rel_mae_pct) else ""
    return (
        f"{label} [{pred.branch}, K={pred.n_stages}{snap_str}]: "
        f"re_MAE={pred.mae_rescaled:.4f} | phys_MAE={pred.mae_phys:.4f} {unit}{rel_str}"
    )


def _format_kuma3_line(label: str, fit: Kumaraswamy3KFit | None) -> str:
    if fit is None:
        return f"{label}: N/A"
    parts = [
        f"({fit.weights[i]:.2f}, a={fit.a[i]:.2g}, b={fit.b[i]:.2g})"
        for i in range(3)
    ]
    return f"{label}: " + " + ".join(parts) + f" | MAE={fit.mae_rescaled:.4f}"


def _filtering_bound_warnings(
    X_int: float,
    P: float,
    M_s: float,
    M_c: float,
    rho: float,
) -> list[str]:
    calculated = filtering.calc_params(P, M_s, M_c, rho, X_int)[0]
    core_radius = calculated[5]
    T_eq = 10 ** calculated[7] * const.T_eq_earth

    warnings: list[str] = []
    lambda_value = filtering.lambda_param(T_eq, core_radius, M_c)
    if not lambda_value > 1.0:
        warnings.append(
            f"Lambda/Bondi bound: requires lambda > 1 (got {lambda_value:.2f})"
        )

    roche_value = filtering.roche_param(core_radius, P, M_c, X_int)
    if not roche_value < 1.0:
        warnings.append(
            f"Roche bound: requires Roche ratio < 1 (got {roche_value:.2f})"
        )

    temperature_ratio = filtering.T_eq_param(T_eq)
    if not temperature_ratio < 1.0:
        warnings.append(
            "Equilibrium-temperature bound: requires T_eq / 2500 K < 1 "
            f"(got {temperature_ratio:.2f})"
        )

    return warnings


def compute_evolution(
    X_int: float,
    P: float,
    M_s: float,
    M_c: float,
    rho: float,
    kuma_models: dict[tuple[str, str], LoadedKumaModel],
) -> EvolutionResult:
    """Run RK45 integrations, rescale, evaluate trained NN Kuma models, and optionally fit 3K."""
    common_kwargs: dict[str, Any] = {
        "t_start": const.t_start,
        "t_stop": const.t_stop,
        "dt_try": 0.001,
        "accuracy": 1e-8,
        "initial_X": X_int,
        "composition": rho,
        "M_core": M_c,
        "period": P,
        "M_star": M_s,
        "smet": 0.0,
        "initial_KH_timescale": const.tkh,
        "use_Lcore": const.use_Lcore,
        "use_aiolos": const.use_aiolos,
    }

    rk_radius, rk_envelope_fraction, t_strip = mass_fraction_evolver.RK45_driver(
        **common_kwargs,
        return_history=False,
        return_t_strip=True,
    )

    t_myr, envelope_fraction, radius_earth = mass_fraction_evolver.RK45_driver(
        **common_kwargs,
        return_history=True,
    )

    t_myr = np.asarray(t_myr, dtype=np.float64)
    envelope_fraction = np.asarray(envelope_fraction, dtype=np.float64)
    radius_earth = np.asarray(radius_earth, dtype=np.float64)

    r_core = float(mass_fraction_evolver.calculate_R_core(rho, M_c))

    # Compute t_strip from the history track instead of the fast path
    stripped_idx = np.flatnonzero(envelope_fraction <= const.Stripping_Threshold)
    t_strip_hist = float(t_myr[stripped_idx[0]]) if stripped_idx.size else np.nan
    is_stripped_hist = bool(np.isfinite(t_strip_hist))
    branch = "stripped" if is_stripped_hist else "retained"

    t_rescale, T_re, X_re, R_re, t_strip_re = rescale_track(
        t_myr,
        envelope_fraction,
        radius_earth,
        X_int,
        t_strip_hist,
        const.t_start,
        const.Stripping_Threshold,
        r_core,
    )

    # Optional per-track oracle 3K fits
    fit_x = (
        fit_kumaraswamy_3k(T_re, X_re, is_stripped=is_stripped_hist)
        if SHOW_ORACLE_3K_FIT
        else None
    )
    fit_r = (
        fit_kumaraswamy_3k(T_re, R_re, is_stripped=is_stripped_hist)
        if SHOW_ORACLE_3K_FIT
        else None
    )

    # Shared track endpoints
    t_start = float(const.t_start)
    t_end = t_strip_hist if is_stripped_hist else float(t_rescale[-1])
    x_end = float(const.Stripping_Threshold) if is_stripped_hist else float(envelope_fraction[-1])
    r_init = float(radius_earth[0]) if radius_earth.size >= 1 else np.nan
    r_end = r_core if is_stripped_hist else (float(radius_earth[-1]) if radius_earth.size >= 1 else np.nan)

    fit_t_orig = np.empty(0, dtype=np.float64)
    fit_x_orig = np.empty(0, dtype=np.float64)
    fit_r_orig = np.empty(0, dtype=np.float64)
    fit_x_mae_dex = np.nan
    fit_r_mae_re = np.nan
    nn_x: NNPrediction | None = None
    nn_r: NNPrediction | None = None

    if np.isfinite(t_end) and t_end > t_start:
        fit_t_orig = t_start * ((t_end / t_start) ** FIT_TAU_GRID)
        valid_t_x = np.isfinite(T_re) & (T_re >= 0.0) & (T_re <= 1.0) & np.isfinite(X_re)
        valid_t_r = np.isfinite(T_re) & (T_re >= 0.0) & (T_re <= 1.0) & np.isfinite(R_re)

        # --- Oracle 3K physical reconstruction ---
        if fit_x is not None and X_int > x_end > 0.0:
            log_ratio = np.log(X_int / x_end)
            fit_x_orig = x_end * np.exp(fit_x.y_grid * log_ratio)
            if np.any(valid_t_x):
                x_pred_h = x_end * np.exp(
                    eval_kuma3(T_re[valid_t_x], fit_x.weights, fit_x.a, fit_x.b) * log_ratio
                )
                x_true_h = x_end * np.exp(X_re[valid_t_x] * log_ratio)
                pos = (x_pred_h > 0.0) & (x_true_h > 0.0)
                if np.any(pos):
                    fit_x_mae_dex = float(
                        np.mean(np.abs(np.log10(x_pred_h[pos]) - np.log10(x_true_h[pos])))
                    )

        if fit_r is not None and np.isfinite(r_init) and np.isfinite(r_end):
            r_span = r_init - r_end
            fit_r_orig = r_end + fit_r.y_grid * r_span
            if np.any(valid_t_r):
                r_pred_h = r_end + eval_kuma3(
                    T_re[valid_t_r], fit_r.weights, fit_r.a, fit_r.b
                ) * r_span
                r_true_h = r_end + R_re[valid_t_r] * r_span
                fit_r_mae_re = float(np.mean(np.abs(r_pred_h - r_true_h)))

        # --- Trained curriculum Kumaraswamy NN predictions ---
        nn_feat_kwargs = {
            "P": P,
            "M_s": M_s,
            "M_c": M_c,
            "rho": rho,
            "X_int": X_int,
            "t_start": t_start,
            "t_end": t_end,
            "t_strip_val": t_strip_hist,
            "x_end": x_end,
        }

        model_x = kuma_models.get((branch, "x"))
        if model_x is not None and X_int > x_end > 0.0:
            y_grid_x, snap_c_x = model_x.predict(FIT_TAU_GRID, **nn_feat_kwargs)
            log_ratio = np.log(X_int / x_end)
            x_orig_nn = x_end * np.exp(y_grid_x * log_ratio)

            mae_re_x = np.nan
            mae_dex_x = np.nan
            if np.any(valid_t_x):
                y_h_x, _ = model_x.predict(T_re[valid_t_x], **nn_feat_kwargs)
                mae_re_x = float(np.mean(np.abs(y_h_x - X_re[valid_t_x])))
                x_pred_h = x_end * np.exp(y_h_x * log_ratio)
                x_true_h = x_end * np.exp(X_re[valid_t_x] * log_ratio)
                pos = (x_pred_h > 0.0) & (x_true_h > 0.0)
                if np.any(pos):
                    mae_dex_x = float(
                        np.mean(np.abs(np.log10(x_pred_h[pos]) - np.log10(x_true_h[pos])))
                    )

            nn_x = NNPrediction(
                branch=branch,
                n_stages=model_x.n_stages,
                r_scale="log",
                snap_c=snap_c_x,
                tau_grid=FIT_TAU_GRID,
                y_re_plot=y_grid_x,
                y_orig=x_orig_nn,
                mae_rescaled=mae_re_x,
                mae_phys=mae_dex_x,
                rel_mae_pct=np.nan,
            )

        model_r = kuma_models.get((branch, "r"))
        if (
            model_r is not None
            and np.isfinite(r_init)
            and np.isfinite(r_end)
            and r_init > 0.0
            and r_end > 0.0
            and abs(r_init - r_end) > 1e-12
        ):
            y_grid_r, snap_c_r = model_r.predict(FIT_TAU_GRID, **nn_feat_kwargs)
            r_span = r_init - r_end

            if model_r.r_scale == "log":
                log_r_end = np.log(r_end)
                dlog_r = np.log(r_init) - log_r_end
                r_orig_nn = np.exp(log_r_end + y_grid_r * dlog_r)
                # Map log-rescaled prediction onto the linear R_re plot coordinate
                y_re_plot_r = (r_orig_nn - r_end) / r_span
            else:
                r_orig_nn = r_end + y_grid_r * r_span
                y_re_plot_r = y_grid_r

            mae_re_r = np.nan
            mae_phys_r = np.nan
            rel_mae_r = np.nan
            if np.any(valid_t_r):
                y_h_r, _ = model_r.predict(T_re[valid_t_r], **nn_feat_kwargs)
                if model_r.r_scale == "log":
                    r_pred_h = np.exp(np.log(r_end) + y_h_r * (np.log(r_init) - np.log(r_end)))
                    y_h_plot_r = (r_pred_h - r_end) / r_span
                else:
                    r_pred_h = r_end + y_h_r * r_span
                    y_h_plot_r = y_h_r

                r_true_h = r_end + R_re[valid_t_r] * r_span
                mae_re_r = float(np.mean(np.abs(y_h_plot_r - R_re[valid_t_r])))
                abs_err_r = np.abs(r_pred_h - r_true_h)
                mae_phys_r = float(np.mean(abs_err_r))
                pos_r = r_true_h > 0.0
                if np.any(pos_r):
                    rel_mae_r = float(100.0 * np.mean(abs_err_r[pos_r] / r_true_h[pos_r]))

            nn_r = NNPrediction(
                branch=branch,
                n_stages=model_r.n_stages,
                r_scale=model_r.r_scale,
                snap_c=snap_c_r,
                tau_grid=FIT_TAU_GRID,
                y_re_plot=y_re_plot_r,
                y_orig=r_orig_nn,
                mae_rescaled=mae_re_r,
                mae_phys=mae_phys_r,
                rel_mae_pct=rel_mae_r,
            )

    vline_saturation = t_sat(M_s)

    with np.errstate(divide="ignore", invalid="ignore"):
        if np.isfinite(t_strip):
            X_re_final = np.nan
            R_re_final = np.nan
        else:
            x_denom = np.log(X_int / envelope_fraction[-1])
            if np.isfinite(x_denom) and not np.isclose(x_denom, 0.0):
                X_re_final = float(
                    np.log(rk_envelope_fraction / envelope_fraction[-1]) / x_denom
                )
            else:
                X_re_final = np.nan

            r_denom = radius_earth[0] - radius_earth[-1]
            if np.isfinite(r_denom) and not np.isclose(r_denom, 0.0):
                R_re_final = float((rk_radius - radius_earth[-1]) / r_denom)
            else:
                R_re_final = np.nan

        t_denom = np.log(t_rescale[-1] / const.t_start)
        if np.isfinite(t_denom) and not np.isclose(t_denom, 0.0):
            vline_saturation_re = float(
                np.log(vline_saturation / const.t_start) / t_denom
            )
        else:
            vline_saturation_re = np.nan

    return EvolutionResult(
        t_myr=t_myr,
        envelope_fraction=envelope_fraction,
        radius_earth=radius_earth,
        rk_envelope_fraction=float(rk_envelope_fraction),
        rk_radius=float(rk_radius),
        t_strip=float(t_strip),
        T_re=T_re,
        X_re=X_re,
        R_re=R_re,
        X_re_final=X_re_final,
        R_re_final=R_re_final,
        vline_saturation=vline_saturation,
        vline_saturation_re=vline_saturation_re,
        t_strip_re=t_strip_re,
        fit_x=fit_x,
        fit_r=fit_r,
        fit_t_orig=fit_t_orig,
        fit_x_orig=fit_x_orig,
        fit_r_orig=fit_r_orig,
        fit_x_mae_dex=fit_x_mae_dex,
        fit_r_mae_re=fit_r_mae_re,
        nn_x=nn_x,
        nn_r=nn_r,
    )


def main() -> None:
    kuma_models = load_all_kuma_models(MODEL_DIR, device_name=NN_DEVICE)
    initial = compute_evolution(**INITIAL_PARAMS, kuma_models=kuma_models)

    fig, axes = plt.subplots(2, 2, sharex="col", figsize=(13.0, 10.2))
    fig.subplots_adjust(
        left=0.08,
        right=0.97,
        top=0.84 if SHOW_ORACLE_3K_FIT else 0.88,
        bottom=0.28,
        hspace=0.14,
        wspace=0.24,
    )

    fit_readout = fig.text(
        0.08,
        0.985,
        "",
        va="top",
        ha="left",
        family="monospace",
        fontsize=8.0,
        color="0.15",
    )

    # Original coordinates — X
    (line_x_orig,) = axes[0, 0].plot(
        initial.t_myr,
        initial.envelope_fraction,
        color="0.15",
        linewidth=1.8,
        label="RK45 history path",
    )
    (line_x_orig_nn,) = axes[0, 0].plot(
        [],
        [],
        color="magenta",
        linestyle="-.",
        linewidth=2.0,
        zorder=4.5,
        label="NN Kuma",
    )
    (line_x_orig_fit,) = axes[0, 0].plot(
        [],
        [],
        color="tab:green",
        linestyle="--",
        linewidth=1.5,
        zorder=4,
        label="3K oracle fit",
    )
    scat_x_orig = axes[0, 0].scatter(
        [const.t_stop],
        [initial.rk_envelope_fraction],
        color="tab:red",
        zorder=5,
        label="RK45 final-state result",
    )
    axes[0, 0].axhline(
        const.Stripping_Threshold,
        color="tab:red",
        linestyle=":",
        linewidth=1.5,
        label=f"Stripping threshold: {const.Stripping_Threshold:.1e}",
    )
    axes[0, 0].set_ylabel("Envelope mass fraction, X")
    axes[0, 0].set_title("Original coordinates")
    axes[0, 0].set_yscale("log")

    # Original coordinates — R
    (line_r_orig,) = axes[1, 0].plot(
        initial.t_myr,
        initial.radius_earth,
        color="0.15",
        linewidth=1.8,
        label="RK45 history path",
    )
    (line_r_orig_nn,) = axes[1, 0].plot(
        [],
        [],
        color="magenta",
        linestyle="-.",
        linewidth=2.0,
        zorder=4.5,
        label="NN Kuma",
    )
    (line_r_orig_fit,) = axes[1, 0].plot(
        [],
        [],
        color="tab:green",
        linestyle="--",
        linewidth=1.5,
        zorder=4,
        label="3K oracle fit",
    )
    scat_r_orig = axes[1, 0].scatter(
        [const.t_stop],
        [initial.rk_radius],
        color="tab:red",
        zorder=5,
        label="RK45 fast-path final state",
    )
    axes[1, 0].set_ylabel(r"Transit radius [$R_\oplus$]")
    axes[1, 0].set_xlabel("Time [Myr]")

    # Rescaled coordinates — X_re
    (line_x_re,) = axes[0, 1].plot(
        initial.T_re,
        initial.X_re,
        color="0.15",
        linewidth=1.8,
        label="RK45 history path",
    )
    (line_x_re_nn,) = axes[0, 1].plot(
        [],
        [],
        color="magenta",
        linestyle="-.",
        linewidth=2.0,
        zorder=4.5,
        label="NN Kuma",
    )
    (line_x_re_fit,) = axes[0, 1].plot(
        [],
        [],
        color="tab:green",
        linestyle="--",
        linewidth=1.5,
        zorder=4,
        label="3K oracle fit",
    )
    (line_x_extrapolation,) = axes[0, 1].plot(
        [],
        [],
        color="tab:purple",
        linestyle=":",
        linewidth=1.5,
        label="Extrapolated to stripping threshold",
    )
    mark_x_extrapolation = axes[0, 1].scatter(
        [],
        [],
        color="tab:purple",
        marker="x",
        s=55,
        linewidths=1.5,
        zorder=5,
        label="Extrapolation start",
    )
    scat_x_re = axes[0, 1].scatter(
        [initial.T_re[-1]],
        [initial.X_re_final],
        color="tab:red",
        zorder=5,
        label="RK45 fast-path final state",
    )
    axes[0, 1].set_ylabel("Rescaled envelope fraction")
    axes[0, 1].set_title("Rescaled coordinates")
    axes[0, 1].set_ylim(-0.05, 1.05)

    # Rescaled coordinates — R_re
    (line_r_re,) = axes[1, 1].plot(
        initial.T_re,
        initial.R_re,
        color="0.15",
        linewidth=1.8,
        label="RK45 history path",
    )
    (line_r_re_nn,) = axes[1, 1].plot(
        [],
        [],
        color="magenta",
        linestyle="-.",
        linewidth=2.0,
        zorder=4.5,
        label="NN Kuma",
    )
    (line_r_re_fit,) = axes[1, 1].plot(
        [],
        [],
        color="tab:green",
        linestyle="--",
        linewidth=1.5,
        zorder=4,
        label="3K oracle fit",
    )
    (line_r_extrapolation,) = axes[1, 1].plot(
        [],
        [],
        color="tab:purple",
        linestyle=":",
        linewidth=1.5,
    )
    mark_r_extrapolation = axes[1, 1].scatter(
        [],
        [],
        color="tab:purple",
        marker="x",
        s=55,
        linewidths=1.5,
        zorder=5,
    )
    scat_r_re = axes[1, 1].scatter(
        [initial.T_re[-1]],
        [initial.R_re_final],
        color="tab:red",
        zorder=5,
        label="RK45 fast-path final state",
    )
    axes[1, 1].set_ylabel("Rescaled transit radius")
    axes[1, 1].set_xlabel("Log-normalized time, T")
    axes[1, 1].set_xlim(-0.05, 1.05)

    # Persistent vertical marker lines
    strip_x0 = initial.t_strip if np.isfinite(initial.t_strip) else const.t_start
    strip_x1 = initial.t_strip_re if np.isfinite(initial.t_strip_re) else 0.0

    strip_lines_orig = [
        ax.axvline(strip_x0, color="tab:blue", linestyle="--") for ax in axes[:, 0]
    ]
    strip_lines_re = [
        ax.axvline(strip_x1, color="tab:blue", linestyle="--") for ax in axes[:, 1]
    ]
    sat_lines_orig = [
        ax.axvline(
            initial.vline_saturation,
            color="tab:orange",
            linestyle="--",
            linewidth=1.5,
        )
        for ax in axes[:, 0]
    ]
    sat_lines_re = [
        ax.axvline(
            initial.vline_saturation_re,
            color="tab:orange",
            linestyle="--",
            linewidth=1.5,
        )
        for ax in axes[:, 1]
    ]

    for ax in axes[:, 0]:
        ax.set_xscale("log")

    def apply_result(res: EvolutionResult) -> None:
        line_x_orig.set_data(res.t_myr, res.envelope_fraction)
        scat_x_orig.set_offsets(np.array([[const.t_stop, res.rk_envelope_fraction]]))

        line_r_orig.set_data(res.t_myr, res.radius_earth)
        scat_r_orig.set_offsets(np.array([[const.t_stop, res.rk_radius]]))

        # --- Trained NN Kuma curves ---
        has_nn_x = res.nn_x is not None and res.fit_t_orig.size == res.nn_x.y_orig.size
        line_x_orig_nn.set_visible(has_nn_x)
        line_x_re_nn.set_visible(has_nn_x)
        if has_nn_x and res.nn_x is not None:
            line_x_orig_nn.set_data(res.fit_t_orig, res.nn_x.y_orig)
            mae_str = (
                f" (MAE={res.nn_x.mae_phys:.4f} dex)"
                if np.isfinite(res.nn_x.mae_phys)
                else ""
            )
            line_x_orig_nn.set_label(f"NN Kuma K={res.nn_x.n_stages}{mae_str}")

            line_x_re_nn.set_data(res.nn_x.tau_grid, res.nn_x.y_re_plot)
            re_str = (
                f" (MAE={res.nn_x.mae_rescaled:.4f})"
                if np.isfinite(res.nn_x.mae_rescaled)
                else ""
            )
            line_x_re_nn.set_label(f"NN Kuma K={res.nn_x.n_stages}{re_str}")
        else:
            line_x_orig_nn.set_label("_nolegend_")
            line_x_re_nn.set_label("_nolegend_")

        has_nn_r = res.nn_r is not None and res.fit_t_orig.size == res.nn_r.y_orig.size
        line_r_orig_nn.set_visible(has_nn_r)
        line_r_re_nn.set_visible(has_nn_r)
        if has_nn_r and res.nn_r is not None:
            line_r_orig_nn.set_data(res.fit_t_orig, res.nn_r.y_orig)
            mae_str = (
                f" (MAE={res.nn_r.mae_phys:.4f} Re, {res.nn_r.rel_mae_pct:.2f}%)"
                if np.isfinite(res.nn_r.mae_phys)
                else ""
            )
            line_r_orig_nn.set_label(f"NN Kuma K={res.nn_r.n_stages}{mae_str}")

            line_r_re_nn.set_data(res.nn_r.tau_grid, res.nn_r.y_re_plot)
            re_str = (
                f" (MAE={res.nn_r.mae_rescaled:.4f})"
                if np.isfinite(res.nn_r.mae_rescaled)
                else ""
            )
            line_r_re_nn.set_label(f"NN Kuma K={res.nn_r.n_stages}{re_str}")
        else:
            line_r_orig_nn.set_label("_nolegend_")
            line_r_re_nn.set_label("_nolegend_")

        # --- Oracle 3K fits ---
        has_x_orig_fit = (
            SHOW_ORACLE_3K_FIT
            and res.fit_t_orig.size > 0
            and res.fit_x_orig.size == res.fit_t_orig.size
        )
        line_x_orig_fit.set_visible(has_x_orig_fit)
        if has_x_orig_fit:
            line_x_orig_fit.set_data(res.fit_t_orig, res.fit_x_orig)
            mae_str = (
                f" (MAE={res.fit_x_mae_dex:.4f} dex)"
                if np.isfinite(res.fit_x_mae_dex)
                else ""
            )
            line_x_orig_fit.set_label(f"3K oracle{mae_str}")
        else:
            line_x_orig_fit.set_label("_nolegend_")

        has_r_orig_fit = (
            SHOW_ORACLE_3K_FIT
            and res.fit_t_orig.size > 0
            and res.fit_r_orig.size == res.fit_t_orig.size
        )
        line_r_orig_fit.set_visible(has_r_orig_fit)
        if has_r_orig_fit:
            line_r_orig_fit.set_data(res.fit_t_orig, res.fit_r_orig)
            mae_str = (
                f" (MAE={res.fit_r_mae_re:.4f} Re)"
                if np.isfinite(res.fit_r_mae_re)
                else ""
            )
            line_r_orig_fit.set_label(f"3K oracle{mae_str}")
        else:
            line_r_orig_fit.set_label("_nolegend_")

        # Rescaled RK45 curves and oracle 3K fits
        line_x_re.set_data(res.T_re, res.X_re)
        has_x_re_fit = SHOW_ORACLE_3K_FIT and res.fit_x is not None
        line_x_re_fit.set_visible(has_x_re_fit)
        if has_x_re_fit and res.fit_x is not None:
            line_x_re_fit.set_data(res.fit_x.tau_grid, res.fit_x.y_grid)
            line_x_re_fit.set_label(
                f"3K oracle (MAE={res.fit_x.mae_rescaled:.4f})"
            )
        else:
            line_x_re_fit.set_label("_nolegend_")

        line_r_re.set_data(res.T_re, res.R_re)
        has_r_re_fit = SHOW_ORACLE_3K_FIT and res.fit_r is not None
        line_r_re_fit.set_visible(has_r_re_fit)
        if has_r_re_fit and res.fit_r is not None:
            line_r_re_fit.set_data(res.fit_r.tau_grid, res.fit_r.y_grid)
            line_r_re_fit.set_label(
                f"3K oracle (MAE={res.fit_r.mae_rescaled:.4f})"
            )
        else:
            line_r_re_fit.set_label("_nolegend_")

        has_final_rescaled = (
            len(res.T_re) >= 1
            and np.isfinite(res.T_re[-1])
            and np.isfinite(res.X_re_final)
            and np.isfinite(res.R_re_final)
        )
        scat_x_re.set_visible(has_final_rescaled)
        scat_x_re.set_label(
            "RK45 fast-path final state" if has_final_rescaled else "_nolegend_"
        )
        if has_final_rescaled:
            scat_x_re.set_offsets(np.array([[res.T_re[-1], res.X_re_final]]))

        scat_r_re.set_visible(has_final_rescaled)
        scat_r_re.set_label(
            "RK45 fast-path final state" if has_final_rescaled else "_nolegend_"
        )
        if has_final_rescaled:
            scat_r_re.set_offsets(np.array([[res.T_re[-1], res.R_re_final]]))

        has_extrapolation = (
            np.isfinite(res.t_strip)
            and len(res.T_re) >= 1
            and np.isfinite(res.T_re[-1])
            and np.isfinite(res.X_re[-1])
            and np.isfinite(res.R_re[-1])
        )
        for line, marker, y_values in (
            (line_x_extrapolation, mark_x_extrapolation, res.X_re),
            (line_r_extrapolation, mark_r_extrapolation, res.R_re),
        ):
            line.set_visible(has_extrapolation)
            marker.set_visible(has_extrapolation)
            if has_extrapolation:
                line.set_data([res.T_re[-1], 1.0], [y_values[-1], 0.0])
                marker.set_offsets(np.array([[res.T_re[-1], y_values[-1]]]))

        has_strip = np.isfinite(res.t_strip)
        for vline in strip_lines_orig:
            vline.set_visible(has_strip)
            if has_strip:
                vline.set_xdata([res.t_strip, res.t_strip])
                vline.set_label(
                    f"RK45 fast-path stripping time: {res.t_strip:.2f} Myr"
                )
            else:
                vline.set_label("_nolegend_")

        has_strip_re = np.isfinite(res.t_strip_re)
        for vline in strip_lines_re:
            vline.set_visible(has_strip_re)
            if has_strip_re:
                vline.set_xdata([res.t_strip_re, res.t_strip_re])
                vline.set_label(
                    f"RK45 fast-path stripping time: {res.t_strip_re:.2f}"
                )
            else:
                vline.set_label("_nolegend_")

        for vline in sat_lines_orig:
            vline.set_xdata([res.vline_saturation, res.vline_saturation])
            vline.set_label(f"Saturation time: {res.vline_saturation:.2f} Myr")

        has_sat_re = np.isfinite(res.vline_saturation_re)
        for vline in sat_lines_re:
            vline.set_visible(has_sat_re)
            if has_sat_re:
                vline.set_xdata([res.vline_saturation_re, res.vline_saturation_re])
                vline.set_label(f"Saturation time: {res.vline_saturation_re:.2f}")
            else:
                vline.set_label("_nolegend_")

        for ax in axes[:, 0]:
            ax.relim(visible_only=True)
            ax.autoscale_view()

        for ax in axes[:, 1]:
            ax.relim(visible_only=True)
            ax.autoscale_view(scalex=False, scaley=True)

        for ax in axes.flat:
            ax.legend(fontsize=7.8)

        lines = [
            _format_nn_line("NN X", res.nn_x, "dex"),
            _format_nn_line("NN R", res.nn_r, "Re"),
        ]
        if SHOW_ORACLE_3K_FIT:
            lines.append(_format_kuma3_line("3K X", res.fit_x))
            lines.append(_format_kuma3_line("3K R", res.fit_r))

        fit_readout.set_color("0.15")
        fit_readout.set_text("\n".join(lines))
        fig.canvas.draw_idle()

    apply_result(initial)

    # Create sliders
    sliders: dict[str, Slider] = {}
    y_top = 0.180
    y_step = 0.036

    for idx, (name, label, vmin, vmax, valfmt) in enumerate(SLIDER_SPECS):
        slider_ax = fig.add_axes((0.14, y_top - idx * y_step, 0.68, 0.024))
        valinit = (
            np.log10(INITIAL_PARAMS[name])
            if name == "X_int"
            else INITIAL_PARAMS[name]
        )
        sliders[name] = Slider(
            ax=slider_ax,
            label=label,
            valmin=vmin,
            valmax=vmax,
            valinit=valinit,
            valfmt=valfmt,
        )

    reset_ax = fig.add_axes((0.86, 0.095, 0.10, 0.045))
    reset_button = Button(reset_ax, "Reset")
    bounds_warning = fig.text(
        0.14,
        0.004,
        "",
        color="tab:red",
        fontsize=8,
        va="bottom",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "mistyrose",
            "edgecolor": "tab:red",
        },
    )
    bounds_warning.set_visible(False)

    def reset(_event: Any) -> None:
        for name, slider in sliders.items():
            slider.eventson = False
            val = (
                np.log10(INITIAL_PARAMS[name])
                if name == "X_int"
                else INITIAL_PARAMS[name]
            )
            slider.set_val(val)
            slider.eventson = True
        update(0.0)

    reset_button.on_clicked(reset)

    def update_bounds_warning() -> None:
        warnings = _filtering_bound_warnings(
            X_int=10 ** sliders["X_int"].val,
            P=sliders["P"].val,
            M_s=sliders["M_s"].val,
            M_c=sliders["M_c"].val,
            rho=sliders["rho"].val,
        )
        bounds_warning.set_text(
            "Outside filtering bounds:\n" + "\n".join(warnings) if warnings else ""
        )
        bounds_warning.set_visible(bool(warnings))

    def update(_val: float) -> None:
        update_bounds_warning()
        params = {
            "X_int": 10 ** sliders["X_int"].val,
            "P": sliders["P"].val,
            "M_s": sliders["M_s"].val,
            "M_c": sliders["M_c"].val,
            "rho": sliders["rho"].val,
        }
        try:
            res = compute_evolution(**params, kuma_models=kuma_models)
        except Exception as exc:
            fit_readout.set_color("tab:red")
            fit_readout.set_text(f"Solver error: {exc}")
            fig.canvas.draw_idle()
            return

        apply_result(res)

    for slider in sliders.values():
        slider.on_changed(update)

    update_bounds_warning()
    plt.show()


if __name__ == "__main__":
    main()