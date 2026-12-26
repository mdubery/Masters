# Photoevaporation Evolution and Emulator Project

This repository models the thermal and hydrodynamic evolution of a small planet's
hydrogen envelope under stellar irradiation. It provides:

- a one-planet envelope-evolution integrator;
- a compiled, lower-memory fast integrator for large parameter sweeps;
- interpolation of an Aiolos mass-loss grid;
- filtered Sobol sampling tools for generating endpoint and time-warped training data;
- a Stage 1 TensorFlow/Keras 3-seed endpoint emulator (`FIVE_two_stage_emulator.joblib`);
- Stage 2 PyTorch Kumaraswamy curriculum curve emulators (`kuma_curr_*.pt`) for normalized evolution tracks;
- a single-file pure-PyTorch bundled emulator (`NA_unified_emulator.pt` via `unified_emulator.py`) with zero TensorFlow or joblib dependency at inference time.

The primary implementation is in [`evolution_model/`](evolution_model/).

## Physical model

### Planet and core

The calculation follows a solid core with a hydrogen-rich envelope. The core
mass, composition, orbital period, and stellar mass are fixed during a run;
the envelope mass and its structure evolve. Kepler's third law converts the
orbital period and stellar mass to a fixed semi-major axis.

The core radius is calculated from the Fortney et al. composition fits. The
`composition` argument is sign-coded:

- `composition <= 0`: ice-rock core, with ice mass fraction
  `-composition`;
- `composition > 0`: rock-iron core, with iron mass fraction
  `composition`.

The envelope is represented by its mass relative to the core:

```text
X = M_envelope / M_core.
```

Thus `M_envelope = X * M_core` and the planet mass supplied to the Aiolos
grid is `M_core * (1 + X)`. The orbit and core are not eroded or migrated by
this model.

### Envelope structure and radius

At each evolution step, the model solves for a one-dimensional envelope
structure. It uses an ideal-gas equation of state with mean molecular weight
`mu = 2.35` and adiabatic index `gamma = 5/3`. The opacity follows the
power-law form

```text
kappa = kappa_0 * rho_gas**alpha * T**beta.
```

The radiative-convective boundary (RCB) is found by solving the envelope
structure equation using the core mass and radius, `X`, equilibrium
temperature, opacity law, and cooling timescale. The cooling timescale is the
configured initial Kelvin-Helmholtz time while the planet is younger than
that time, and then follows the planet's age. Setting `use_Lcore=True`
includes the core-luminosity contribution in the RCB energy balance; setting
it to false omits that contribution.

Above the RCB, the code attaches an isothermal layer. It calculates radii at
the optical transit pressure (20 mbar) and the XUV pressure (1 nbar), using
the model's Bondi radius to bound the outer atmosphere. The plotted radius
and the radius used by both mass-loss prescriptions are the optical transit
radius, not the core radius or the XUV radius.

### Stellar irradiation and mass loss

The equilibrium temperature is calculated from stellar mass, orbital
separation, and bolometric luminosity. By default the bolometric luminosity
uses a main-sequence mass-luminosity relation proportional to
`M_star**4.5`. If a stellar-luminosity interpolator is supplied, its
age-dependent luminosity tracks are used instead, with `smet` providing the
stellar metallicity input.

The default X-ray luminosity follows a saturated-then-declining prescription:

```text
t_sat = 100 Myr * M_star**(-1)
L_X,sat = 10**(-3.5) * L_sun * M_star**0.5
L_X(t) = L_X,sat * (1 + (t / t_sat)**n_rollover)**(-1.3 / n_rollover)
```

Here stellar mass is in solar masses and `n_rollover = 4` controls how
smoothly the luminosity leaves saturation. When stellar tracks are supplied,
the code instead applies the age-dependent X-ray-to-bolometric luminosity
ratio to the interpolated bolometric luminosity.

The model offers two alternative prescriptions for the envelope mass-loss
rate. Select one with `use_aiolos`; their rates are not added together.

**Energy-limited rate (`use_aiolos=False`).** The incident X-ray power drives
escape with an efficiency that depends on the core escape speed:

```text
eta = eta_0 * (v_esc / 23 km s**-1)**(-0.42)
M_dot = eta * R_transit**3 * L_X / (4 * a**2 * G * M_core)
```

`eta_0 = 0.1`; quantities are converted to SI units in the implementation.
The `R_transit**3` dependence and core escape velocity are the specific
prescription implemented here.

**Aiolos hydrodynamic rate (`use_aiolos=True`).** The tabulated rate is
interpolated over planet mass, equilibrium temperature, transit radius, and
X-ray luminosity. The grid accepts transit radius in cm and X-ray luminosity
in erg/s, and returns a rate in g/s; the evolution code converts that rate to
kg/s. The default table set is in
[`Aiolos mass loss rates/V2/`](evolution_model/Aiolos%20mass%20loss%20rates/V2/).

### Envelope evolution and stripping

For either prescription, the mass-loss timescale is
`t_X = M_envelope / M_dot`. With fixed core mass, the envelope fraction obeys
the evolution equation:

```text
dX/dt = -X / t_X,
```

The loop couples the processes: a changing `X` changes the envelope
structure and transit radius, which changes the mass-loss rate and therefore
the subsequent evolution of `X`.

An envelope at or below `Stripping_Threshold = 1.5e-6` is considered stripped.
Stripped planets are assigned `Floor = 1.49e-6` and the bare-core radius. For
history output, the driver estimates the time of threshold crossing and
records the stripped state for the remainder of the run. The default
integration interval in `constants.py` is `10` to `5000` Myr, with
`use_Lcore = True` and `use_aiolos = False` (energy-limited escape; note that
`main.py` explicitly overrides `use_aiolos=True` for its example plot).

The Stage 1 emulator defines stripped vs. retained directly from the stripping
event (`isfinite(t_strip) & (t_strip > t_start)` and `X_final > 1.5e-6`), using
`Stripping_Threshold` as the envelope floor and an optional late-stripper
buffer (`BUFFER_T_STRIP_MIN = 4500.0` Myr) when training the retained
regressor.

These are model assumptions and prescriptions, not a full hydrodynamic
simulation of the atmosphere. Results depend on the selected escape-rate
model, opacity and cooling assumptions, stellar irradiation history, and
the supplied parameter range.

## Running a planet evolution

Run the example from the repository directory:

```bash
cd evolution_model
python main.py
```

The plot script evolves the planet configured near the top of
[`main.py`](evolution_model/main.py). Edit these variables to change the
planet:

| Parameter | Units | Meaning |
| --- | --- | --- |
| `M_core` | Earth masses | Core mass |
| `period` | days | Orbital period |
| `M_star` | solar masses | Stellar mass |
| `initial_X` | dimensionless | Initial envelope fraction |
| `composition` | Fortney composition parameter | Negative values select ice-rock; positive values select rock-iron |
| `initial_KH_timescale` | Myr | Initial Kelvin-Helmholtz/cooling timescale |
| `t_start`, `t_stop` | Myr | Integration interval |

The script uses the public `RK45_driver` interface:

```python
from mass_fraction_evolver import RK45_driver

time_myr, envelope_fraction, radius_earth = RK45_driver(
    t_start=10.0,
    t_stop=5000.0,
    dt_try=0.001,
    accuracy=1e-5,
    initial_X=0.11,
    composition=-0.2469,
    M_core=5.0,
    period=80.0,
    M_star=1.0,
    smet=0.0,
    initial_KH_timescale=100.0,
    return_history=True,
    use_Lcore=True,
    use_aiolos=True,
)
```

For a single final result, set `return_history=False`. This takes the compiled
fast path when stellar-evolution interpolation is not supplied. Set
`return_t_strip=True` to additionally receive the estimated stripping time.

```python
radius, final_X, t_strip = RK45_driver(
    # ...
    return_history=False,
    return_t_strip=True,
)
```

The fast path reports `-1.0` as the stripping time when the planet remains
unstripped and `(0.0, 0.0, -1.0)` when an integration fails.

### Track warping and stripping extrapolation

[`track_rescaling.py`](evolution_model/track_rescaling.py) maps a history onto
normalized coordinates for plotting and basis-function fitting. For stripped
tracks, it retains history through the last point above the stripping threshold.

For a retained track, the final history sample is the normalization endpoint:

```text
tau = log(t / t_start) / log(t_final / t_start)
chi_X = log(X / X_final) / log(X_initial / X_final)
chi_R = (R - R_final) / (R_initial - R_final)
```

This maps the initial state to `(tau, chi_X, chi_R) = (0, 1, 1)` and the
final state to `(1, 0, 0)`.

For a stripped track, the endpoint is the inferred stripping state instead:

```text
t_end = t_strip
X_end = Stripping_Threshold
R_end = R_core
```

The same formulas are applied to the retained history using these endpoints.
The final retained sample therefore remains at a `tau` below 1 and at
nonzero envelope/radius coordinates. The plotted straight segment from that
sample to `(1, 0, 0)` is the extrapolation to the stripping state; its start
is marked with a cross. The stripping marker is placed at
`tau_strip = log(t_strip / t_start) / log(t_strip / t_start) = 1`.

This distinction matters because normalizing by the last retained sample
would make the stored sample appear to be the endpoint and would not
guarantee that the stripping time lies at `tau = 1`.

## How `RK45_driver` works

[`RK45_driver`](evolution_model/mass_fraction_evolver.py) is the high-level
interface for one planet. It converts the supplied orbital period to a
semi-major axis, calculates the initial core and transit radii, and integrates
the envelope fraction from `t_start` to `t_stop`.

The integration has two execution paths:

1. **Compiled fast path:** used by `return_history=False` when no
   stellar-evolution interpolator is supplied. It calls
   [`evolve_planet_fast`](evolution_model/fast_evolver.py), which uses a
   Numba-compiled loop and does not retain intermediate states.
2. **History-capable Python path:** used when `return_history=True` or when
   `MIST_interp` is supplied. This path retains every accepted time, envelope
   fraction, and transit radius.

At each Python-path step:

1. `RKF45.step_control` proposes a timestep beginning at `dt_try`.
2. [`RKCashKarp_Step45`](evolution_model/RKF45.py) evaluates the envelope
   derivative at six intermediate stages.
3. The fifth- and fourth-order solutions are compared to estimate the local
   truncation error.
4. If the error is within `accuracy`, the step is accepted and a larger
   timestep is proposed. Otherwise, the timestep is reduced and the step is
   retried.
5. The current transit radius is used to solve the envelope structure at the
   next state. The resulting radius becomes the radius guess for the next
   step.

The derivative is:

```text
dX/dt = -X / t_X
```

`calculate_tX` obtains the envelope structure and then computes either the
energy-limited mass-loss rate or an Aiolos-grid rate. The resulting
`t_X = M_envelope / M_dot` determines the derivative. The adaptive controller
uses a scaled error based on `abs(X) + abs(dX/dt * dt) + 1e-3`, so the
requested `accuracy` is a relative tolerance with a small absolute floor.

The driver treats two states specially:

- An initial `X` at or below `1.5e-6` immediately returns the bare-core radius
  and `X = 1.49e-6`.
- A step crossing the stripping threshold is refined by
  `_interpolate_stripping_time`. The final history includes the estimated
  crossing time, followed by the bare-core state if the integration continues.

The final step is shortened to end exactly at `t_stop`. If the structure
cannot be solved, the envelope becomes negative, or the timestep underflows,
the Python path returns empty history or `(0.0, 0.0)` for a final-value call.
The compiled path returns `(0.0, 0.0, -1.0)` for a failed integration.

## Main modules

| Module | Responsibility |
| --- | --- |
| [`constants.py`](evolution_model/constants.py) | Physical constants, units, default ages, Sobol bounds, and stripping thresholds |
| [`planet_structure.py`](evolution_model/planet_structure.py) | Equilibrium temperature and envelope structural calculations |
| [`mass_fraction_evolver.py`](evolution_model/mass_fraction_evolver.py) | Core public evolution API and adaptive integration |
| [`RKF45.py`](evolution_model/RKF45.py) | Cash-Karp RK45 step and adaptive step control |
| [`fast_evolver.py`](evolution_model/fast_evolver.py) | Numba-compiled fast integration path for parameter sweeps |
| [`aiolos_mass_loss.py`](evolution_model/aiolos_mass_loss.py) | Loads and interpolates the Aiolos mass-loss tables |
| [`fluence_utils.py`](evolution_model/fluence_utils.py) | Smooth-rollover XUV fluence integral and invertible `t_strip <-> f_strip` mapping |
| [`filtering.py`](evolution_model/filtering.py) | Physical filtering (Bondi/`lambda`, Roche, `T_eq < 2500 K`) for 5D Sobol sampling |
| [`Owen_and_Wu.py`](evolution_model/Owen_and_Wu.py) | Compares Owen-and-Wu model tracks with the trained emulator |
| [`fiveD_training_data.py`](evolution_model/fiveD_training_data.py) | Generates the five-dimensional endpoint training table (`NA_training_data_5D.csv`) |
| [`training_data_TIME.py`](evolution_model/training_data_TIME.py) | Generates time-warped full evolution tracks (`NA_training_data_5D_logwarped.npz`) |
| [`track_rescaling.py`](evolution_model/track_rescaling.py) | Warps tracks onto normalized `(tau, chi_X, chi_R)` coordinates |
| [`tf_models.py`](evolution_model/tf_models.py) | Sklearn-compatible TensorFlow/Keras MLP wrappers for Stage 1 training |
| [`five_d_MLRP.py`](evolution_model/five_d_MLRP.py) | Trains and validates the Stage 1 3-seed endpoint emulator (`FIVE_two_stage_emulator.joblib`) |
| [`kuma_3_training.py`](evolution_model/kuma_3_training.py) | Offline 3-component Kumaraswamy mixture fitter with exact analytic Jacobian |
| [`train_kuma_curiculum.py`](evolution_model/train_kuma_curiculum.py) | Curriculum-trains the Stage 2 PyTorch Kumaraswamy curve models (`kuma_curr_*.pt`) |
| [`unified_emulator.py`](evolution_model/unified_emulator.py) | Packs Stage 1 + Stage 2 into `NA_unified_emulator.pt` and provides `PhotoevapEmulator` |
| [`evaluate_two_stage_pipeline.py`](evolution_model/evaluate_two_stage_pipeline.py) | End-to-end evaluation, diagnostics, and speed benchmark for Stage 1 + Stage 2 |
| [`visualisation.py`](evolution_model/visualisation.py) | Interactive viewer comparing RK45 tracks, 3K Kumaraswamy fits, and `kuma_curr_*.pt` predictions |
| [`test_combined.py`](evolution_model/test_combined.py) | Quick inspector for `NA_unified_emulator.pt` keys, metadata, and tensor shapes |
| [`old_testing/HP_search.py`](evolution_model/old_testing/HP_search.py) | Archived time-bounded hyperparameter search |
| [`five_d_MLRP_convergence.py`](evolution_model/five_d_MLRP_convergence.py) | Training-data convergence benchmark |

## Generating emulator training data

The 5D Sobol parameter space (configured in [`constants.py`](evolution_model/constants.py)) is:

- orbital period: `1` to `100` days (`log10_P` in `[0.0, 2.0]`);
- stellar mass: `0.5` to `2.0` solar masses;
- core mass: `0.6` to `20` Earth masses;
- composition parameter `rho`: `-1` to `1`;
- initial envelope fraction: `10^-3` to `10^-0.7` (`~0.001` to `0.1995`, logarithmic).

[`filtering.py`](evolution_model/filtering.py) filters out unphysical Sobol draws
before integration (`lambda > 1.0`, `roche < 1.0`, and `T_eq < 2500 K`).

Generate endpoint data in parallel:

```bash
cd evolution_model
python fiveD_training_data.py
```

The default run draws `2^20` Sobol samples (filtered via
`filtering.generate_filtered_sobol_samples`), runs with `use_Lcore=True`,
`use_aiolos=False`, adaptive relative accuracy `1e-5`, and initial cooling
timescale `100` Myr, and writes
[`NA_training_data_5D.csv`](evolution_model/NA_training_data_5D.csv) including
the `t_strip (Myr)` column. Worker failures and time-outs are reported; rows
are appended incrementally.

To generate full time-warped evolution tracks for Stage 2 curve training on a
uniform 128-point normalized log-time grid `tau` in `[0, 1]`, run:

```bash
cd evolution_model
python training_data_TIME.py
```

This produces `NA_training_data_5D_logwarped.npz` (containing `tau`, `params`,
`is_stripped`, `t_strip`, `t_warped`, `X_warped`, and `Rtr_warped`).

Adjust the `use_Lcore` / `use_aiolos` flags in these generators only when
intentionally changing the target physical regime.

## Two-stage emulator architecture

The full emulator splits prediction into two stages:

```text
5 physical inputs (P, M_star, M_core, rho, X_int)
        |
        +---> Stage 1 (endpoints at t_stop = 5 Gyr; 10 engineered features)
        |         |
        |         v
        |     Classifier: retained vs. stripped (3-seed ensemble)
        |         |
        |         +-- retained --> X_end (via delta_log10_X), R_end
        |         +-- stripped --> f_strip -> t_strip (Myr), X_end = 1.5e-6, R_end = R_core
        |
        +---> Stage 2 (normalized time shapes on warped tau in [0, 1]; 7 features)
                  |
                  v
              Branch-specific GrowingKumaraswamyModel networks
                  |-- retained: (X, R_log) using log10_X_ratio
                  +-- stripped: (X, R_log + snap head) using log10_t_strip
                  |
                  v
              Unrescale with (X_init, X_end, R_init, R_end) -> X(t), R(t)
```

For inference in scripts, population synthesis, or MCMC, use the single bundled
pure-PyTorch file [`NA_unified_emulator.pt`](evolution_model/NA_unified_emulator.pt)
via [`unified_emulator.py`](evolution_model/unified_emulator.py) (documented
below).

### Stage 1: Endpoint emulator (`five_d_MLRP.py`)

Train Stage 1 from `NA_training_data_5D.csv`:

```bash
cd evolution_model
python five_d_MLRP.py
```

[`five_d_MLRP.py`](evolution_model/five_d_MLRP.py) trains a 3-seed
(`ENSEMBLE_SEEDS = (42, 43, 44)`) TensorFlow/Keras ensemble via
[`tf_models.py`](evolution_model/tf_models.py) using SiLU activations and
`batch_size=2048`:

1. **Feature construction:** the five sampled inputs are expanded to ten
   features. `log_F_XUV` and `log_Psi` use the exact smooth-rollover XUV
   fluence integral from [`fluence_utils.py`](evolution_model/fluence_utils.py).
2. **Standardization:** a separate `StandardScaler` is fitted for each
   Stage 1 model so all neural-network inputs have zero mean and unit variance.
3. **Classifier:** hidden layers `(64, 32)`, `learning_rate=2e-3`, early
   stopping on a 10% validation fraction (`n_iter_no_change=50`). The retained
   class is defined directly by `(~is_stripped) & (Y_frac > 1.5e-6)`.
4. **Retained regressor:** hidden layers `(128, 128, 128)` with two output
   heads predicting `delta_log10_X` (constrained non-positive via
   `neg_softplus`) and `log10_final_radius_R_earth` (linear). Training includes
   a late-stripper buffer (`BUFFER_T_STRIP_MIN = 4500.0` Myr).
5. **Stripped regressor:** hidden layers `(128, 128, 128)` trained on actual
   stripping events (`isfinite(t_strip) & (t_strip > t_start)`), predicting the
   dimensionless XUV fluence fraction `f_strip` in `[0, 1]` (via `sigmoid`
   output) and `log10_final_radius_R_earth`. At inference time, `f_strip` is
   inverted to `t_strip` [Myr] via `fluence_utils.fluence_to_t_strip`, and the
   stripped final radius uses the exact analytic bare-core radius.

The ten Stage 1 input features are:

| Feature | Definition |
| --- | --- |
| `log10_Period` | Logarithm of orbital period in days |
| `Stellar_Mass` | Stellar mass in solar masses |
| `M_core` | Core mass in Earth masses |
| `rho` | Core composition parameter |
| `log10_X_int` | Logarithm of initial envelope fraction |
| `Core_Radius` | Fortney core radius in Earth radii |
| `log_v_esc` | Logarithm of escape speed in Earth-unit scaling |
| `log_T_eq` | Logarithm of equilibrium temperature |
| `log_F_XUV` | Logarithm of integrated XUV fluence flux (`xuv_fluence_integral`) |
| `log_Psi` | Logarithm of the dimensionless photoevaporation parameter |

The data split is reproducible: 80% training and 20% test with
`random_state=42`, stratified by `retained_mask`. The bundle is saved to
[`FIVE_two_stage_emulator.joblib`](evolution_model/FIVE_two_stage_emulator.joblib)
and tail-error diagnostics are written to `stage2_diagnostics.png`.

### Stage 2: Kumaraswamy curve emulators (`train_kuma_curiculum.py`)

Stage 2 replaces earlier polynomial/FPCA curve fits with progressive
**Kumaraswamy mixture** neural networks (`GrowingKumaraswamyModel` in
[`train_kuma_curiculum.py`](evolution_model/train_kuma_curiculum.py)) trained
on the 128-point log-warped tracks in `NA_training_data_5D_logwarped.npz`.

On normalized log-time `tau` in `[0, 1]`, each track is pinned from `1` at
`tau = 0` to `0` at `tau = 1`:

- **Envelope fraction (`target="x"`):** normalized in `log10(X)` between
  `X_init` and `X_end`.
- **Transit radius (`target="r"`, `r_scale="log"`):** normalized in `ln(R)`
  between `R_init` and `R_end`.

#### Kumaraswamy mixture and terminal snap head

Each component is a survival-form Kumaraswamy function:

```text
K(tau; a, b) = (1 - tau^a)^b,   with a, b in [0.01, 150.0]
```

This basis is strictly monotonic on `[0, 1]`, automatically satisfies
`K(0) = 1` and `K(1) = 0`, and represents early drops, S-curves, and sharp
late runaway cliffs with only two positive shape parameters `(a, b)` per
component.

Multiple components are combined sequentially via stick-breaking convex
weights (`alpha_m = sigmoid(...)` in `(0, 1)`):

```text
f_m(tau) = (1 - alpha_m) * f_{m-1}(tau) + alpha_m * K(tau; a_m, b_m)
```

For stripped radius tracks (`has_snap=True`), an additional `snap_head`
predicts a floor offset `c = 0.99 * sigmoid(...)` so the curve can snap sharply
to the bare-core radius near `tau = 1`:

```text
f_snap(tau) = c + (1 - c) * f(tau)   for tau in (0, 1),  with f(0)=1, f(1)=0.
```

#### Curriculum training

```bash
cd evolution_model
python train_kuma_curiculum.py
```

The script trains all four `(branch, target)` models sequentially using a
shared 3-layer MLP trunk (`trunk_dim=128`, `LayerNorm` + `SiLU`) and
lightweight `StageHead` MLPs (`head_dim=32`), with `loss_space="rescaled"`,
`BATCH_SIZE=2048`, `LR=3e-3`, `WEIGHT_DECAY=1e-5`, and `VAL_FRAC=TEST_FRAC=0.10`
(`SEED=42`):

1. Train the base `K=1` model for `STAGE1_EPOCHS=40` epochs.
2. For each new stage `K = 2 ... MAX_K` (`MAX_K=6`), append a component head
   initialized with a staggered `(a, b)` seed and `ALPHA_INIT=0.05`.
3. **Warmup:** freeze the trunk and earlier heads and train only the new head
   for `WARMUP_EPOCHS=15` epochs.
4. **Joint fine-tuning:** unfreeze all parameters and refine with
   `ft_lr = LR * 0.35` (new head at `1.5 * ft_lr`) for `FINETUNE_EPOCHS=30`
   epochs using cosine annealing.
5. Keep the new stage only if validation loss decreases by at least
   `MIN_IMPROVE=1e-6`; otherwise roll back to `K - 1` and stop.

#### Input features (7D)

Every Stage 2 model uses the 5 physical parameters plus the normalized stellar
saturation time and one Stage 1 endpoint feature:

| Feature | Branch | Definition |
| --- | --- | --- |
| `log10_P` | both | `log10(Period [days])` |
| `M_star` | both | Stellar mass [solar masses] |
| `M_core` | both | Core mass [Earth masses] |
| `rho` | both | Core composition parameter |
| `log10_X_int` | both | `log10(X_init)` |
| `tau_sat` | both | `tau` corresponding to `t_sat = 100 / M_star` Myr (clipped to `[-1, 2]`) |
| `log10_X_ratio` | retained | `log10(X_init / X_end)` |
| `log10_t_strip` | stripped | `log10(t_strip [Myr])` |

#### Trained checkpoints in `evolution_model/`

The current checkpoints packed into `NA_unified_emulator.pt` (and their
held-out test metrics stored in the checkpoint dicts) are:

| Checkpoint | Branch / Target | Stages `K` | `has_snap` | `r_scale` | Rescaled MAE | Physical MAE | Physical p99 | Rel p99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [`kuma_curr_retained_x.pt`](evolution_model/kuma_curr_retained_x.pt) | retained `X` | 6 | `False` | — | `0.00181` | `0.00050 dex` | `0.00525 dex` | — |
| [`kuma_curr_stripped_x.pt`](evolution_model/kuma_curr_stripped_x.pt) | stripped `X` | 6 | `False` | — | `0.00454` | `0.01658 dex` | `0.16470 dex` | — |
| [`kuma_curr_retained_r_log.pt`](evolution_model/kuma_curr_retained_r_log.pt) | retained `R` | 4 | `False` | `log` | `0.00327` | `0.01545 Re` | `0.15593 Re` | `1.54%` |
| [`kuma_curr_stripped_r_log_snap.pt`](evolution_model/kuma_curr_stripped_r_log_snap.pt) | stripped `R` | 6 | `True` | `log` | `0.00344` | `0.04413 Re` | `0.77260 Re` | `6.53%` |

#### Related Kumaraswamy tools

- **Offline 3-component fitter ([`kuma_3_training.py`](evolution_model/kuma_3_training.py)):**
  fits a K-component Kumaraswamy mixture (default `K=3`) directly to each
  track in parallel using SciPy trust-region `least_squares` with an exact
  analytic Jacobian, writing `*_kuma3_linearR_weights.npz`.
- **Interactive viewer ([`visualisation.py`](evolution_model/visualisation.py)):**
  loads all four `kuma_curr_*.pt` checkpoints and overlays both the neural
  curve predictions and live 3-component Kumaraswamy fits against the numerical
  RK45 evolution in original and rescaled coordinates.
- **End-to-end evaluation ([`evaluate_two_stage_pipeline.py`](evolution_model/evaluate_two_stage_pipeline.py)):**
  chains Stage 1 (`FIVE_two_stage_emulator.joblib`) and all four Stage 2
  Kumaraswamy checkpoints to evaluate end-to-end accuracy, generate diagnostic
  plots (`pipeline_diagnostics/`), and benchmark throughput.

*(The earlier FPCA/Chebyshev retained-track prototype is archived under
[`old_testing/FPCA_weights_training.py`](evolution_model/old_testing/FPCA_weights_training.py)
and `old_testing/FPCA_retained_cheb_emulator.joblib`.)*

## Bundled pure-PyTorch emulator (`unified_emulator.py`)

[`unified_emulator.py`](evolution_model/unified_emulator.py) combines Stage 1
and all four Stage 2 Kumaraswamy checkpoints into one self-contained PyTorch
file, [`NA_unified_emulator.pt`](evolution_model/NA_unified_emulator.pt)
(`~1.8 MB`, `format_version = 1`):

- Stage 1 Keras weights from `FIVE_two_stage_emulator.joblib` are extracted and
  stacked along the seed axis as plain float32 tensors; `StandardScaler` stats
  are stored as float64 tensors.
- At inference time, Keras's two parallel `(128 -> 1)` regressor heads are
  fused into a single `(128 -> 2)` batched matrix multiplication.
- All four Stage 2 `GrowingKumaraswamyModel` checkpoints (config, state dict,
  normalization stats, feature names, and `r_scale`) are embedded verbatim.
- Normal inference requires **zero TensorFlow and zero `joblib`** (both are
  imported only during `--export` / `--verify`).

### CLI commands

```bash
cd evolution_model

# Quick 3-planet smoke test (automatically packs bundle if missing)
python unified_emulator.py

# Re-pack after retraining Stage 1 or any Stage 2 checkpoint
python unified_emulator.py --export

# Verify 1:1 parity (auto R_init vs NPZ, PyTorch vs TF joblib) + CPU speed benchmark
python unified_emulator.py --verify
```

To inspect the top-level keys, metadata, Stage 1 tensor shapes, and Stage 2
checkpoint dicts inside `NA_unified_emulator.pt`:

```bash
python evolution_model/test_combined.py
```

### Inference modes

`PhotoevapEmulator(..., mode=...)` controls how many Stage 1 ensemble seeds are
evaluated:

| Mode | Stage 1 classifier | Stage 1 regressors | Notes |
| --- | --- | --- | --- |
| `"seed42"` | 1 seed | 1 seed | Fastest |
| `"hybrid"` *(default)* | 3 seeds | 1 seed | Recommended balance of boundary accuracy and speed |
| `"ensemble"` | 3 seeds | 3 seeds | Matches original `FIVE_two_stage_emulator.joblib` 1:1 |

### Python API

```python
from evolution_model.unified_emulator import PhotoevapEmulator
import numpy as np

emu = PhotoevapEmulator(
    device="cpu",   # "cpu", "cuda", "mps", or "auto"
    mode="hybrid",  # "seed42", "hybrid", or "ensemble"
)

# 1. Stage 1 only — 5 Gyr endpoints (fastest; does NOT compute R_init)
ep = emu.predict_endpoints(
    period=22.76, m_star=0.99, m_core=10.58, rho=-0.52, x_int=0.0206,
)
# Keys: is_stripped, p_retained, x_end, r_end, t_strip, f_strip, core_radius

# 2. MCMC workhorse — each planet evaluated at ONE observed age [Myr]
#    (scalars, lists, or broadcast NumPy arrays are all accepted)
out = emu.predict_at_age(
    period=22.76, m_star=0.99, m_core=10.58, rho=-0.52, x_int=0.0206,
    age=1200.0,           # Myr
    r_init=None,          # auto-solved via Numba only for active/early planets
    return_radius=True,   # set False to skip R_init and radius Stage 2 models
)
print(out["x_at_age"], out["r_at_age"])
# Keys: x_at_age, r_at_age, endpoints

# 3. Full evolution tracks (N, M) on a shared 1D time grid [Myr]
t_grid = np.geomspace(emu.t_start, emu.t_stop, 128)
trk = emu.predict_tracks(
    period=[22.76, 7.28],
    m_star=[0.99, 1.52],
    m_core=[10.58, 5.82],
    rho=[-0.52, 0.28],
    x_int=[0.0206, 0.0011],
    t_eval=t_grid,
)
# Keys: t_eval, x_tracks, r_tracks, r_init, endpoints

# 4. Standalone automatic initial transit radius at t_start [R_earth]
r0 = emu.compute_r_init(22.76, 0.99, 10.58, -0.52, 0.0206)
```

When `r_init=None` and `return_radius=True`, `PhotoevapEmulator` lazily
compiles a sequential Numba batch kernel around `fast_evolver._solve_structure`
to solve the exact static transit radius at `t_start` using
`initial_kh_timescale` (defaults to `constants.py` / `100.0` Myr) and
`use_Lcore` from the bundle metadata.

### Benchmarks and archived hyperparameter search

The convergence benchmark can be run with:

```bash
cd evolution_model
python five_d_MLRP_convergence.py
```

It evaluates model accuracy as the training-set size increases and writes
[`five_d_MLRP_convergence.png`](evolution_model/five_d_MLRP_convergence.png).

The archived rough hyperparameter search lives in
[`old_testing/HP_search.py`](evolution_model/old_testing/HP_search.py):

```bash
cd evolution_model
python old_testing/HP_search.py --minutes 30 --workers 8
```

### Loading the legacy Stage 1 `.joblib` bundle

For scripts that still load Stage 1 directly (requires TensorFlow/Keras via
[`tf_models.py`](evolution_model/tf_models.py)):

```python
import joblib

bundle = joblib.load("evolution_model/FIVE_two_stage_emulator.joblib")

clf_scaler = bundle["clf_scaler"]
clf_ensemble = bundle["clf_ensemble"]
reg_scaler = bundle["reg_scaler"]
reg_ensemble = bundle["reg_ensemble"]
stripped_reg_scaler = bundle["stripped_reg_scaler"]
stripped_reg_ensemble = bundle["stripped_reg_ensemble"]
```

## Aiolos mass-loss tables

The default grid is loaded from
[`Aiolos mass loss rates/V2/`](evolution_model/Aiolos%20mass%20loss%20rates/V2/).
CSV tables in this directory are assembled into a regular four-dimensional
interpolator over:

1. planet mass;
2. equilibrium temperature;
3. transit radius;
4. XUV luminosity.

The evaluator expects a single planet or broadcast NumPy-like inputs and
returns mass-loss rate in g/s. The shared grid is cached after the first load.

## Units

Use the units below unless a function docstring states otherwise:

| Quantity | Unit |
| --- | --- |
| Time | Myr |
| Planet/core mass | Earth masses |
| Stellar mass | solar masses |
| Radius | Earth radii |
| Orbital period | days |
| Orbital separation | AU |
| Envelope fraction `X` | dimensionless |
| Aiolos table input radius | cm |
| Aiolos table input XUV luminosity | erg/s |

Constants in [`constants.py`](evolution_model/constants.py) use SI units.

## Dependencies

The core physics and data scripts use NumPy, SciPy, pandas, scikit-learn,
Matplotlib, joblib, Numba, and Pebble (listed in `requirements.txt`).
Additional emulator components use:

- **PyTorch (`torch`)**: Stage 2 Kumaraswamy training
  (`train_kuma_curiculum.py`), `unified_emulator.py` / `NA_unified_emulator.pt`
  inference, `evaluate_two_stage_pipeline.py`, and `visualisation.py`;
- **TensorFlow/Keras (`tensorflow`)**: Stage 1 training (`five_d_MLRP.py`,
  `tf_models.py`), re-packing (`unified_emulator.py --export`), and loading the
  legacy `.joblib` bundle.

Note that `torch` and `tensorflow` are not yet pinned in
[`requirements.txt`](requirements.txt) and should be installed separately in the
virtual environment.

Create a virtual environment and install the base dependencies from the
repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Numba compilation occurs on the first compiled fast-path call.