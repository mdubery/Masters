from __future__ import annotations

import math
from pathlib import Path
from time import time
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn

# =============================================================================
# FREE PARAMETERS (edit here, then run the file directly)
# =============================================================================

# --- Paths ---
INPUT_PATH = Path(__file__).with_name("NA_training_data_5D_logwarped.npz")
OUTPUT_DIR = Path(__file__).parent
OUTPUT_PREFIX = "kuma_curr"

# --- Runs to execute sequentially in one go ---
# Comment out any entry you want to skip. Optional per-run overrides:
# max_k, stage1_epochs, warmup_epochs, finetune_epochs, batch_size, lr,
# finetune_lr_factor, loss_space, r_scale, min_improve, target_p99, ab_min, ab_max.
RUNS: list[dict[str, Any]] = [
    {"branch": "retained", "target": "x", "snap": False},
    {"branch": "stripped", "target": "x", "snap": False},
    {"branch": "retained", "target": "r", "r_scale": "log", "snap": False},
    {"branch": "stripped", "target": "r", "r_scale": "log", "snap": True},
]

# --- Curriculum & stopping ---
MAX_K = 6                      # Max number of Kumaraswamy components N
STAGE1_EPOCHS = 40
WARMUP_EPOCHS = 15             # Frozen-trunk warmup when adding each new stage
FINETUNE_EPOCHS = 30           # Joint fine-tuning after warmup (0 to skip)
MIN_IMPROVE = 1e-6             # Min val-loss drop required to keep a new stage
TARGET_P99: float | None = None  # Optional early-stop target in dex (x) or Re (r)

# --- Optimization ---
BATCH_SIZE = 2048
LR = 3e-3
FINETUNE_LR_FACTOR = 0.35
WEIGHT_DECAY = 1e-5
GRAD_CLIP_NORM = 5.0

# --- Architecture & Kumaraswamy parameterization ---
TRUNK_DIM = 128
TRUNK_LAYERS = 3
HEAD_DIM = 32
AB_MIN = 0.01
AB_MAX = 150.0
ALPHA_INIT = 0.05

# --- Data & loss defaults ---
LOSS_SPACE = "rescaled"        # "rescaled" or "physical"
R_SCALE = "log"                # "log" or "linear" (used when target == "r")
USE_ENDPOINT_FEATURE = True    # Append log10(t_strip) or log10(X_init / X_end)
VAL_FRAC = 0.10
TEST_FRAC = 0.10
MIN_TRACK_SPAN = 1e-4          # Drop nearly flat tracks below this span
SEED = 42
DEVICE = "auto"                # "auto", "cuda", "mps", or "cpu"

# =============================================================================
# MODEL & HELPERS
# =============================================================================

_BASE_SEEDS: tuple[tuple[float, float], ...] = (
    (1.00, 1.00),  # neutral diagonal
    (0.35, 3.00),  # early drop
    (5.00, 0.60),  # late runaway cliff
    (3.00, 3.00),  # S-curve knee
    (0.15, 8.00),  # sharp early contraction
    (15.0, 0.35),  # sharp terminal plunge
)


def _stage_seed_ab(stage_idx: int, ab_min: float, ab_max: float) -> tuple[float, float]:
    """Return a distinct initial (a, b) seed for arbitrary 0-based stage_idx."""
    if stage_idx < len(_BASE_SEEDS):
        a0, b0 = _BASE_SEEDS[stage_idx]
    else:
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        fa = (0.17 + stage_idx * phi) % 1.0
        fb = (0.61 + stage_idx * (phi * phi)) % 1.0
        lo, hi = math.log(max(ab_min, 0.08)), math.log(min(ab_max, 40.0))
        a0 = math.exp(lo + fa * (hi - lo))
        b0 = math.exp(lo + fb * (hi - lo))
    return (
        float(np.clip(a0, ab_min * 1.05, ab_max * 0.95)),
        float(np.clip(b0, ab_min * 1.05, ab_max * 0.95)),
    )


def _inv_sigmoid_bounded(val: float, lo: float, hi: float) -> float:
    """Inverse of lo + (hi - lo) * sigmoid(u)."""
    p = float(np.clip((val - lo) / (hi - lo), 1e-4, 1.0 - 1e-4))
    return math.log(p / (1.0 - p))


def _clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


class StageHead(nn.Module):
    """Lightweight nonlinear head mapping trunk embedding -> one Kumaraswamy stage."""

    def __init__(
        self,
        trunk_dim: int,
        head_dim: int,
        out_dim: int,
        init_bias: list[float],
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(trunk_dim, head_dim),
            nn.SiLU(),
            nn.Linear(head_dim, out_dim),
        )
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-2)
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor(init_bias, dtype=torch.float32))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class GrowingKumaraswamyModel(nn.Module):
    """Shared MLP trunk with N progressively added convex Kumaraswamy heads."""

    def __init__(
        self,
        in_dim: int,
        *,
        trunk_dim: int = 128,
        trunk_layers: int = 3,
        head_dim: int = 32,
        has_snap: bool = False,
        init_snap_c: float = 0.1,
        ab_min: float = 0.01,
        ab_max: float = 150.0,
        alpha_init: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.trunk_dim = trunk_dim
        self.trunk_layers = trunk_layers
        self.head_dim = head_dim
        self.has_snap = has_snap
        self.ab_min = ab_min
        self.ab_max = ab_max
        self.log_ab_min = math.log(ab_min)
        self.log_ab_max = math.log(ab_max)
        self.alpha_init_logit = math.log(alpha_init / (1.0 - alpha_init))

        layers: list[nn.Module] = []
        d_prev = in_dim
        for _ in range(trunk_layers):
            layers.extend(
                [nn.Linear(d_prev, trunk_dim), nn.LayerNorm(trunk_dim), nn.SiLU()]
            )
            d_prev = trunk_dim
        self.trunk = nn.Sequential(*layers)

        self.heads = nn.ModuleList()
        self.add_stage()

        self.snap_head: StageHead | None = None
        if has_snap:
            c0 = float(np.clip(init_snap_c / 0.99, 1e-3, 1.0 - 1e-3))
            snap_bias = math.log(c0 / (1.0 - c0))
            self.snap_head = StageHead(trunk_dim, head_dim, 1, [snap_bias])

    @property
    def n_stages(self) -> int:
        return len(self.heads)

    def add_stage(self) -> None:
        """Append a new Kumaraswamy component head with staggered (a, b) init."""
        stage_idx = len(self.heads)
        a0, b0 = _stage_seed_ab(stage_idx, self.ab_min, self.ab_max)
        u_a0 = _inv_sigmoid_bounded(math.log(a0), self.log_ab_min, self.log_ab_max)
        u_b0 = _inv_sigmoid_bounded(math.log(b0), self.log_ab_min, self.log_ab_max)

        if stage_idx == 0:
            head = StageHead(self.trunk_dim, self.head_dim, 2, [u_a0, u_b0])
        else:
            head = StageHead(
                self.trunk_dim,
                self.head_dim,
                3,
                [self.alpha_init_logit, u_a0, u_b0],
            )
        ref = next(self.trunk.parameters())
        self.heads.append(head.to(device=ref.device, dtype=ref.dtype))

    def pop_stage(self) -> None:
        """Remove the last added stage head (used for rollback if no gain)."""
        if len(self.heads) <= 1:
            raise RuntimeError("Cannot pop the base stage (K=1).")
        self.heads.pop(-1)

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
        """Evaluate (1 - tau^a)^b on strictly interior tau in (0, 1)."""
        a_log_t = a[:, None] * log_tau_int[None, :]
        v = (-torch.expm1(a_log_t)).clamp(min=1e-12)
        return torch.exp((b[:, None] * torch.log(v)).clamp(min=-80.0, max=0.0))

    def forward_interior(
        self,
        x: torch.Tensor,
        log_tau_int: torch.Tensor,
    ) -> torch.Tensor:
        """Predict curve values on strictly interior tau points (shape: B x M)."""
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
        """Evaluate the full curve on arbitrary tau in [0, 1] (pinned 1 -> 0)."""
        out = torch.zeros((x.shape[0], tau.shape[0]), device=x.device, dtype=x.dtype)
        out[:, tau <= 0.0] = 1.0
        interior = (tau > 0.0) & (tau < 1.0)
        if torch.any(interior):
            out[:, interior] = self.forward_interior(x, torch.log(tau[interior]))
        return out

    @torch.no_grad()
    def export_kuma_params(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Convert stick-breaking stages to flat mixture (weights, a, b, snap_c)."""
        h = self.trunk(x)
        bsz = x.shape[0]
        n = len(self.heads)

        a_list: list[torch.Tensor] = []
        b_list: list[torch.Tensor] = []
        alphas: list[torch.Tensor] = [torch.ones(bsz, device=x.device, dtype=x.dtype)]

        raw0 = self.heads[0](h)
        a0, b0 = self._decode_ab(raw0[:, 0], raw0[:, 1])
        a_list.append(a0)
        b_list.append(b0)

        for head in self.heads[1:]:
            raw = head(h)
            alphas.append(torch.sigmoid(raw[:, 0]))
            am, bm = self._decode_ab(raw[:, 1], raw[:, 2])
            a_list.append(am)
            b_list.append(bm)

        weights = torch.empty((bsz, n), device=x.device, dtype=x.dtype)
        remaining = torch.ones(bsz, device=x.device, dtype=x.dtype)
        for m in range(n - 1, 0, -1):
            weights[:, m] = remaining * alphas[m]
            remaining = remaining * (1.0 - alphas[m])
        weights[:, 0] = remaining

        snap_c = (
            0.99 * torch.sigmoid(self.snap_head(h)).squeeze(-1)
            if self.snap_head is not None
            else None
        )
        return weights, torch.stack(a_list, dim=1), torch.stack(b_list, dim=1), snap_c

    def get_config(self) -> dict[str, Any]:
        return {
            "in_dim": self.in_dim,
            "trunk_dim": self.trunk_dim,
            "trunk_layers": self.trunk_layers,
            "head_dim": self.head_dim,
            "n_stages": self.n_stages,
            "has_snap": self.has_snap,
            "ab_min": self.ab_min,
            "ab_max": self.ab_max,
        }


def load_kuma_checkpoint(
    path: Path | str,
    device: str | torch.device = "cpu",
) -> tuple[GrowingKumaraswamyModel, dict[str, Any]]:
    """Reload a trained variable-N model and its normalization metadata."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = GrowingKumaraswamyModel(
        in_dim=cfg["in_dim"],
        trunk_dim=cfg["trunk_dim"],
        trunk_layers=cfg["trunk_layers"],
        head_dim=cfg["head_dim"],
        has_snap=cfg["has_snap"],
        ab_min=cfg["ab_min"],
        ab_max=cfg["ab_max"],
    ).to(device)
    for _ in range(cfg["n_stages"] - 1):
        model.add_stage()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def build_features(
    params: NDArray[np.float64],
    t_warped: NDArray[np.float64] | None,
    t_strip: NDArray[np.float64],
    x_init: NDArray[np.float64],
    x_end: NDArray[np.float64],
    branch: str,
    use_endpoint_feature: bool,
) -> tuple[NDArray[np.float32], list[str]]:
    """Construct log-scaled input features matching the planet parameter vector."""
    cols = [
        np.log10(np.maximum(params[:, 0], 1e-12)),
        params[:, 1],
        params[:, 2],
        params[:, 3],
        np.log10(np.maximum(params[:, 4], 1e-30)),
    ]
    names = ["log10_P", "M_star", "M_core", "rho", "log10_X_int"]

    if t_warped is not None:
        t_start = np.maximum(t_warped[:, 0], 1e-6)
        t_end = np.maximum(t_warped[:, -1], t_start * (1.0 + 1e-9))
    else:
        t_start = np.full(len(params), 10.0, dtype=np.float64)
        t_end = np.where(
            (branch == "stripped") & np.isfinite(t_strip) & (t_strip > t_start),
            t_strip,
            5000.0,
        )

    t_sat = 100.0 / np.maximum(params[:, 1], 1e-6)
    tau_sat = np.clip(np.log(t_sat / t_start) / np.log(t_end / t_start), -1.0, 2.0)
    cols.append(tau_sat)
    names.append("tau_sat")

    if use_endpoint_feature:
        if branch == "stripped":
            t_eff = np.where(np.isfinite(t_strip) & (t_strip > 0.0), t_strip, t_end)
            cols.append(np.log10(t_eff))
            names.append("log10_t_strip")
        else:
            cols.append(np.log10(np.maximum(x_init / np.maximum(x_end, 1e-30), 1.0)))
            names.append("log10_X_ratio")

    return np.column_stack(cols).astype(np.float32), names


def compute_curve_loss(
    pred_int: torch.Tensor,
    y_int: torch.Tensor,
    scale: torch.Tensor,
    base_val: torch.Tensor,
    *,
    target: str,
    r_scale: str,
    loss_space: str,
) -> torch.Tensor:
    if loss_space == "rescaled":
        return torch.mean((pred_int - y_int) ** 2)

    if target == "x" or r_scale == "linear":
        diff = (pred_int - y_int) * scale[:, None]
        return torch.mean(diff ** 2)

    r_pred = torch.exp(base_val[:, None] + pred_int * scale[:, None])
    r_true = torch.exp(base_val[:, None] + y_int * scale[:, None])
    return torch.mean((r_pred - r_true) ** 2)


@torch.no_grad()
def evaluate_split(
    model: GrowingKumaraswamyModel,
    log_tau_int: torch.Tensor,
    x: torch.Tensor,
    y_int: torch.Tensor,
    scale: torch.Tensor,
    base_val: torch.Tensor,
    *,
    target: str,
    r_scale: str,
    loss_space: str,
    batch_size: int = 8192,
) -> dict[str, float]:
    model.eval()
    n = x.shape[0]
    n_full = y_int.shape[1] + 2

    loss_sum = 0.0
    mae_re_sum = 0.0
    phys_abs_chunks: list[np.ndarray] = []
    rel_chunks: list[np.ndarray] = []

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        pred = model.forward_interior(x[s:e], log_tau_int)
        yi = y_int[s:e]
        sc = scale[s:e]
        bv = base_val[s:e]

        loss_b = compute_curve_loss(
            pred, yi, sc, bv, target=target, r_scale=r_scale, loss_space=loss_space
        )
        loss_sum += float(loss_b.item()) * (e - s)
        mae_re_sum += float(torch.sum(torch.abs(pred - yi)).item())

        if target == "x":
            phys_abs_chunks.append(torch.abs((pred - yi) * sc[:, None]).cpu().numpy())
        elif r_scale == "log":
            r_pred = torch.exp(bv[:, None] + pred * sc[:, None])
            r_true = torch.exp(bv[:, None] + yi * sc[:, None])
            err_phys = torch.abs(r_pred - r_true)
            phys_abs_chunks.append(err_phys.cpu().numpy())
            rel_chunks.append((err_phys / r_true).cpu().numpy())
        else:
            r_true = bv[:, None] + yi * sc[:, None]
            err_phys = torch.abs((pred - yi) * sc[:, None])
            phys_abs_chunks.append(err_phys.cpu().numpy())
            rel_chunks.append((err_phys / r_true.clamp(min=1e-6)).cpu().numpy())

    phys_pad = np.pad(np.concatenate(phys_abs_chunks, axis=0), ((0, 0), (1, 1)), mode="constant")
    metrics = {
        "loss": loss_sum / n,
        "mae_re": mae_re_sum / (n * n_full),
        "phys_mae": float(np.mean(phys_pad)),
        "phys_p99": float(np.quantile(phys_pad, 0.99)),
    }
    if rel_chunks:
        rel_pad = np.pad(np.concatenate(rel_chunks, axis=0), ((0, 0), (1, 1)), mode="constant")
        metrics["rel_p99"] = float(np.quantile(rel_pad, 0.99))
    return metrics


def _train_phase(
    model: GrowingKumaraswamyModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    epochs: int,
    batch_size: int,
    log_tau_int: torch.Tensor,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    sc_tr: torch.Tensor,
    bv_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    sc_va: torch.Tensor,
    bv_va: torch.Tensor,
    *,
    target: str,
    r_scale: str,
    loss_space: str,
    phase_name: str,
    best_val: float,
    best_state: dict[str, torch.Tensor],
) -> tuple[float, dict[str, torch.Tensor]]:
    n_tr = x_tr.shape[0]
    device = x_tr.device

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model.forward_interior(x_tr[idx], log_tau_int)
            loss = compute_curve_loss(
                pred,
                y_tr[idx],
                sc_tr[idx],
                bv_tr[idx],
                target=target,
                r_scale=r_scale,
                loss_space=loss_space,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=GRAD_CLIP_NORM,
            )
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        val_m = evaluate_split(
            model,
            log_tau_int,
            x_va,
            y_va,
            sc_va,
            bv_va,
            target=target,
            r_scale=r_scale,
            loss_space=loss_space,
        )
        if val_m["loss"] < best_val:
            best_val = val_m["loss"]
            best_state = _clone_state(model)

        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 4) == 0:
            unit = "dex" if target == "x" else "Re"
            rel_str = (
                f" | rel p99={100.0 * val_m['rel_p99']:.2f}%"
                if "rel_p99" in val_m
                else ""
            )
            print(
                f"    [{phase_name}] ep {epoch:3d}/{epochs} | "
                f"val_loss={val_m['loss']:.6f} | re_MAE={val_m['mae_re']:.4f} | "
                f"phys MAE={val_m['phys_mae']:.4f} p99={val_m['phys_p99']:.4f} {unit}{rel_str}"
            )

    return best_val, best_state


def _resolve_device(choice: str) -> torch.device:
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_run(
    run_cfg: dict[str, Any],
    dataset: dict[str, NDArray[Any]],
    device: torch.device,
) -> dict[str, Any] | None:
    """Curriculum-train a single (branch, target) model using module defaults + overrides."""
    branch: str = run_cfg["branch"]
    target: str = run_cfg["target"]
    r_scale: str = run_cfg.get("r_scale", R_SCALE)
    snap: bool = bool(run_cfg.get("snap", False))
    loss_space: str = run_cfg.get("loss_space", LOSS_SPACE)
    max_k: int = int(run_cfg.get("max_k", MAX_K))
    stage1_epochs: int = int(run_cfg.get("stage1_epochs", STAGE1_EPOCHS))
    warmup_epochs: int = int(run_cfg.get("warmup_epochs", WARMUP_EPOCHS))
    finetune_epochs: int = int(run_cfg.get("finetune_epochs", FINETUNE_EPOCHS))
    batch_size: int = int(run_cfg.get("batch_size", BATCH_SIZE))
    lr: float = float(run_cfg.get("lr", LR))
    finetune_lr_factor: float = float(run_cfg.get("finetune_lr_factor", FINETUNE_LR_FACTOR))
    min_improve: float = float(run_cfg.get("min_improve", MIN_IMPROVE))
    target_p99: float | None = run_cfg.get("target_p99", TARGET_P99)
    ab_min: float = float(run_cfg.get("ab_min", AB_MIN))
    ab_max: float = float(run_cfg.get("ab_max", AB_MAX))

    if branch not in ("stripped", "retained"):
        raise ValueError(f"Invalid branch: {branch!r}")
    if target not in ("x", "r"):
        raise ValueError(f"Invalid target: {target!r}")
    if r_scale not in ("log", "linear"):
        raise ValueError(f"Invalid r_scale: {r_scale!r}")
    if loss_space not in ("rescaled", "physical"):
        raise ValueError(f"Invalid loss_space: {loss_space!r}")

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    out_name = (
        f"{OUTPUT_PREFIX}_{branch}_{target}"
        + (f"_{r_scale}" if target == "r" else "")
        + ("_snap" if snap else "")
        + ".pt"
    )
    out_path = Path(run_cfg["output"]) if "output" in run_cfg else OUTPUT_DIR / out_name

    tau = dataset["tau"]
    params = dataset["params"]
    is_str = dataset["is_stripped"]
    t_strip = dataset["t_strip"]
    t_w = dataset["t_warped"]
    x_w = dataset["X_warped"]
    r_w = dataset["Rtr_warped"]

    branch_mask = is_str if branch == "stripped" else ~is_str

    if target == "x":
        valid_vals = np.all(np.isfinite(x_w) & (x_w > 0.0), axis=1)
        log10_x = np.full_like(x_w, np.nan)
        log10_x[valid_vals] = np.log10(x_w[valid_vals])
        dx = log10_x[:, 0] - log10_x[:, -1]
        idx = np.flatnonzero(branch_mask & valid_vals & (dx > MIN_TRACK_SPAN))
        base_np = log10_x[idx, -1].astype(np.float32)
        scale_np = dx[idx].astype(np.float32)
        y_int_np = np.clip(
            (log10_x[idx, 1:-1] - log10_x[idx, -1:]) / dx[idx, None], 0.0, 1.0
        ).astype(np.float32)
    else:
        valid_vals = np.all(np.isfinite(r_w) & (r_w > 0.0), axis=1)
        if r_scale == "log":
            log_r = np.full_like(r_w, np.nan)
            log_r[valid_vals] = np.log(r_w[valid_vals])
            dr = log_r[:, 0] - log_r[:, -1]
            idx = np.flatnonzero(branch_mask & valid_vals & (dr > MIN_TRACK_SPAN))
            base_np = log_r[idx, -1].astype(np.float32)
            scale_np = dr[idx].astype(np.float32)
            y_int_np = np.clip(
                (log_r[idx, 1:-1] - log_r[idx, -1:]) / dr[idx, None], 0.0, 1.0
            ).astype(np.float32)
        else:
            dr = r_w[:, 0] - r_w[:, -1]
            idx = np.flatnonzero(branch_mask & valid_vals & (np.abs(dr) > MIN_TRACK_SPAN))
            base_np = r_w[idx, -1].astype(np.float32)
            scale_np = dr[idx].astype(np.float32)
            y_int_np = np.clip(
                (r_w[idx, 1:-1] - r_w[idx, -1:]) / dr[idx, None], 0.0, 1.0
            ).astype(np.float32)

    n_total = len(idx)
    if n_total < 10:
        print(f"\n[SKIP] {branch}/{target}: only {n_total} valid tracks.")
        return None

    feats_np, feat_names = build_features(
        params[idx],
        None if t_w is None else t_w[idx],
        t_strip[idx],
        x_w[idx, 0],
        x_w[idx, -1],
        branch,
        use_endpoint_feature=USE_ENDPOINT_FEATURE,
    )

    perm = rng.permutation(n_total)
    n_test = max(1, int(TEST_FRAC * n_total))
    n_val = max(1, int(VAL_FRAC * n_total))
    te_i = perm[:n_test]
    va_i = perm[n_test : n_test + n_val]
    tr_i = perm[n_test + n_val :]

    # Standardize inputs strictly on the training split.
    feat_mean = feats_np[tr_i].mean(axis=0)
    feat_std = np.maximum(feats_np[tr_i].std(axis=0), 1e-8)
    feats_z = (feats_np - feat_mean) / feat_std

    def _to_dev(arr: NDArray[np.float32]) -> torch.Tensor:
        return torch.from_numpy(arr).to(device=device)

    x_tr, y_tr, sc_tr, bv_tr = _to_dev(feats_z[tr_i]), _to_dev(y_int_np[tr_i]), _to_dev(scale_np[tr_i]), _to_dev(base_np[tr_i])
    x_va, y_va, sc_va, bv_va = _to_dev(feats_z[va_i]), _to_dev(y_int_np[va_i]), _to_dev(scale_np[va_i]), _to_dev(base_np[va_i])
    x_te, y_te, sc_te, bv_te = _to_dev(feats_z[te_i]), _to_dev(y_int_np[te_i]), _to_dev(scale_np[te_i]), _to_dev(base_np[te_i])
    tau_t = torch.from_numpy(tau.astype(np.float32)).to(device=device)
    log_tau_int = torch.log(tau_t[1:-1])

    init_snap_c = (
        float(np.clip(np.median(y_int_np[tr_i, -1]), 0.01, 0.90)) if snap else 0.1
    )
    model = GrowingKumaraswamyModel(
        in_dim=feats_np.shape[1],
        trunk_dim=TRUNK_DIM,
        trunk_layers=TRUNK_LAYERS,
        head_dim=HEAD_DIM,
        has_snap=snap,
        init_snap_c=init_snap_c,
        ab_min=ab_min,
        ab_max=ab_max,
        alpha_init=ALPHA_INIT,
    ).to(device)

    run_label = f"{branch}/{target}" + (f" ({r_scale}, snap={snap})" if target == "r" else "")
    print("\n" + "=" * 78)
    print(
        f"RUN: {run_label} | n_tr={len(tr_i):,}, n_va={len(va_i):,}, n_te={len(te_i):,}\n"
        f"features={feat_names} | max_k={max_k} | loss={loss_space} | min_improve={min_improve:.2e}"
    )
    print("=" * 78)

    t0 = time()
    stage_history: list[dict[str, Any]] = []
    unit = "dex" if target == "x" else "Re"
    accepted_val = float("inf")
    accepted_state = _clone_state(model)

    for stage in range(1, max_k + 1):
        print(f"\n--- Stage K={stage} ---")
        if stage == 1:
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=stage1_epochs, eta_min=lr * 0.05
            )
            stage_best_val, stage_best_state = _train_phase(
                model,
                opt,
                sched,
                stage1_epochs,
                batch_size,
                log_tau_int,
                x_tr, y_tr, sc_tr, bv_tr,
                x_va, y_va, sc_va, bv_va,
                target=target,
                r_scale=r_scale,
                loss_space=loss_space,
                phase_name="K=1 train",
                best_val=float("inf"),
                best_state=_clone_state(model),
            )
            model.load_state_dict(stage_best_state)
            accepted_val = stage_best_val
            accepted_state = stage_best_state
        else:
            prev_state = _clone_state(model)
            model.add_stage()

            # Phase A: freeze trunk and prior stages so the new head captures the residual.
            for p in model.parameters():
                p.requires_grad_(False)
            for p in model.heads[-1].parameters():
                p.requires_grad_(True)

            opt_warm = torch.optim.AdamW(
                model.heads[-1].parameters(), lr=lr, weight_decay=WEIGHT_DECAY
            )
            sched_warm = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt_warm, T_max=max(1, warmup_epochs), eta_min=lr * 0.1
            )
            stage_best_val, stage_best_state = _train_phase(
                model,
                opt_warm,
                sched_warm,
                warmup_epochs,
                batch_size,
                log_tau_int,
                x_tr, y_tr, sc_tr, bv_tr,
                x_va, y_va, sc_va, bv_va,
                target=target,
                r_scale=r_scale,
                loss_space=loss_space,
                phase_name=f"K={stage} warmup",
                best_val=float("inf"),
                best_state=_clone_state(model),
            )

            # Phase B: unfreeze everything and jointly refine at a lower LR.
            if finetune_epochs > 0:
                model.load_state_dict(stage_best_state)
                for p in model.parameters():
                    p.requires_grad_(True)
                old_params = [
                    p
                    for name, p in model.named_parameters()
                    if not name.startswith(f"heads.{stage - 1}.")
                ]
                ft_lr = lr * finetune_lr_factor
                opt_ft = torch.optim.AdamW(
                    [
                        {"params": old_params, "lr": ft_lr},
                        {"params": model.heads[-1].parameters(), "lr": ft_lr * 1.5},
                    ],
                    weight_decay=WEIGHT_DECAY,
                )
                sched_ft = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt_ft, T_max=finetune_epochs, eta_min=ft_lr * 0.05
                )
                stage_best_val, stage_best_state = _train_phase(
                    model,
                    opt_ft,
                    sched_ft,
                    finetune_epochs,
                    batch_size,
                    log_tau_int,
                    x_tr, y_tr, sc_tr, bv_tr,
                    x_va, y_va, sc_va, bv_va,
                    target=target,
                    r_scale=r_scale,
                    loss_space=loss_space,
                    phase_name=f"K={stage} joint",
                    best_val=stage_best_val,
                    best_state=stage_best_state,
                )

            improvement = accepted_val - stage_best_val
            rel_pct = 100.0 * improvement / max(accepted_val, 1e-12)
            if improvement < min_improve:
                print(
                    f"  -> Rollback K={stage}: val improvement {improvement:.3e} ({rel_pct:.2f}%) "
                    f"< min_improve ({min_improve:.3e}). Keeping K={stage - 1}."
                )
                model.pop_stage()
                model.load_state_dict(prev_state)
                break

            model.load_state_dict(stage_best_state)
            accepted_val = stage_best_val
            accepted_state = stage_best_state

        val_best_m = evaluate_split(
            model,
            log_tau_int,
            x_va, y_va, sc_va, bv_va,
            target=target,
            r_scale=r_scale,
            loss_space=loss_space,
        )
        val_best_m["k"] = stage
        stage_history.append(val_best_m)
        rel_str = (
            f" | rel p99={100.0 * val_best_m['rel_p99']:.2f}%"
            if "rel_p99" in val_best_m
            else ""
        )
        print(
            f"  [Accepted K={stage}] val_loss={val_best_m['loss']:.6f} | "
            f"re_MAE={val_best_m['mae_re']:.4f} | "
            f"phys MAE={val_best_m['phys_mae']:.4f} p99={val_best_m['phys_p99']:.4f} {unit}{rel_str}"
        )

        if target_p99 is not None and val_best_m["phys_p99"] <= target_p99:
            print(
                f"  -> Reached target p99 <= {target_p99} {unit} at K={stage}. Stopping."
            )
            break

    model.load_state_dict(accepted_state)
    test_m = evaluate_split(
        model,
        log_tau_int,
        x_te, y_te, sc_te, bv_te,
        target=target,
        r_scale=r_scale,
        loss_space=loss_space,
    )
    elapsed = time() - t0
    rel_str = (
        f" | rel p99={100.0 * test_m['rel_p99']:.2f}%"
        if "rel_p99" in test_m
        else ""
    )
    print(
        f"\n  FINAL TEST [{run_label}] K={model.n_stages} ({elapsed:.1f}s): "
        f"re_MAE={test_m['mae_re']:.4f} | "
        f"phys MAE={test_m['phys_mae']:.4f} p99={test_m['phys_p99']:.4f} {unit}{rel_str}"
    )

    torch.save(
        {
            "config": model.get_config(),
            "state_dict": accepted_state,
            "input_mean": feat_mean,
            "input_std": feat_std,
            "feature_names": feat_names,
            "branch": branch,
            "target": target,
            "r_scale": r_scale,
            "loss_space": loss_space,
            "tau": tau,
            "stage_history": stage_history,
            "test_metrics": test_m,
            "source_file": INPUT_PATH.name,
        },
        out_path,
    )
    print(f"  Saved checkpoint -> {out_path}")

    n_final = model.n_stages
    del model, x_tr, y_tr, sc_tr, bv_tr, x_va, y_va, sc_va, bv_va, x_te, y_te, sc_te, bv_te
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "label": run_label,
        "k": n_final,
        "unit": unit,
        "metrics": test_m,
        "elapsed": elapsed,
        "output": out_path.name,
    }


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}\n"
            "Update INPUT_PATH at the top of this script."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(DEVICE)
    print(f"Loading {INPUT_PATH} once... (device={device})")

    t_all = time()
    with np.load(INPUT_PATH) as d:
        dataset: dict[str, NDArray[Any]] = {
            "tau": np.asarray(d["tau"], dtype=np.float64),
            "params": np.asarray(d["params"], dtype=np.float64),
            "is_stripped": np.asarray(d["is_stripped"], dtype=bool).ravel(),
            "t_strip": np.asarray(d["t_strip"], dtype=np.float64).ravel(),
            "t_warped": (
                np.asarray(d["t_warped"], dtype=np.float64)
                if "t_warped" in d.files
                else None
            ),
            "X_warped": np.asarray(d["X_warped"], dtype=np.float64),
            "Rtr_warped": np.asarray(d["Rtr_warped"], dtype=np.float64),
        }

    summaries: list[dict[str, Any]] = []
    for run_cfg in RUNS:
        res = train_one_run(run_cfg, dataset, device)
        if res is not None:
            summaries.append(res)

    print("\n" + "=" * 78)
    print(f"ALL RUNS COMPLETE in {time() - t_all:.1f}s")
    print("=" * 78)
    for s in summaries:
        m = s["metrics"]
        rel_str = f" | rel p99={100.0 * m['rel_p99']:.2f}%" if "rel_p99" in m else ""
        print(
            f"  {s['label']:<30s} | K={s['k']} | re_MAE={m['mae_re']:.4f} | "
            f"phys MAE={m['phys_mae']:.4f} p99={m['phys_p99']:.4f} {s['unit']}{rel_str} "
            f"| {s['elapsed']:5.1f}s -> {s['output']}"
        )


if __name__ == "__main__":
    main()