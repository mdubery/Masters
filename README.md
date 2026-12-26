# Photoevaporation Evolution and Emulator Project

This repository models the thermal and hydrodynamic evolution of a small planet's
hydrogen envelope under stellar irradiation. It provides:

- a one-planet envelope-evolution integrator;
- a compiled, lower-memory fast integrator for large parameter sweeps;
- interpolation of an Aiolos mass-loss grid;
- Sobol sampling tools for generating training data;
- scikit-learn two-stage neural-network models that emulate the physics results.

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

An envelope at or below `Stripping_Threshold = 5e-6` is considered stripped.
Stripped planets are assigned `Floor = 4.9e-6` and the bare-core radius. For
history output, the driver estimates the time of threshold crossing and
records the stripped state for the remainder of the run. The default
integration interval is `10` to `5000` Myr.

The emulator uses a separate `1e-3` retained-classification cutoff and a
`5.01e-4` regressor training cutoff. These are machine-learning data-selection
settings, not the physical stripping threshold.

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

- An initial `X` at or below `5e-6` immediately returns the bare-core radius
  and `X = 4.9e-6`.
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
| [`constants.py`](evolution_model/constants.py) | Physical constants, units, default ages, and stripping thresholds |
| [`planet_structure.py`](evolution_model/planet_structure.py) | Equilibrium temperature and envelope structural calculations |
| [`mass_fraction_evolver.py`](evolution_model/mass_fraction_evolver.py) | Core public evolution API and adaptive integration |
| [`RKF45.py`](evolution_model/RKF45.py) | Cash-Karp RK45 step and adaptive step control |
| [`fast_evolver.py`](evolution_model/fast_evolver.py) | Numba-compiled fast integration path for parameter sweeps |
| [`aiolos_mass_loss.py`](evolution_model/aiolos_mass_loss.py) | Loads and interpolates the Aiolos mass-loss tables |
| [`Owen_and_Wu.py`](evolution_model/Owen_and_Wu.py) | Compares Owen-and-Wu model tracks with the trained emulator |
| [`fiveD_training_data.py`](evolution_model/fiveD_training_data.py) | Generates the five-dimensional physics training table |
| [`training_data_TIME.py`](evolution_model/training_data_TIME.py) | Alternative/time-oriented Sobol training-data generator |
| [`five_d_MLRP.py`](evolution_model/five_d_MLRP.py) | Trains and validates the two-stage emulator |
| [`HP_search.py`](evolution_model/HP_search.py) | Time-bounded hyperparameter search |
| [`five_d_MLRP_convergence.py`](evolution_model/five_d_MLRP_convergence.py) | Training-data convergence benchmark |

## Generating emulator training data

The 5D Sobol parameter space is:

- orbital period: `1` to `100` days, logarithmic;
- stellar mass: `0.5` to `2.0` solar masses;
- core mass: `0.6` to `20` Earth masses;
- composition parameter `rho`: `-1` to `1`;
- initial envelope fraction: `10^-3.5` to `1`.

Generate data in parallel:

```bash
cd evolution_model
python fiveD_training_data.py
```

The default run performs `2^20` Sobol samples and writes
[`training_data_5D.csv`](evolution_model/training_data_5D.csv). It uses process
workers and appends completed rows incrementally. Worker failures and
time-outs are reported; the CSV header identifies the saved columns.

The generator uses:

- `use_Lcore=True`;
- `use_aiolos=True`;
- adaptive relative accuracy `1e-5`;
- initial cooling timescale `100` Myr.

Adjust these constants in `fiveD_training_data.py` only when intentionally
changing the generated model regime.

## Training the emulator

Train from a generated or existing `training_data_5D.csv`:

```bash
cd evolution_model
python five_d_MLRP.py
```

The emulator is a two-stage model with a specialist branch for stripped
planets:

```text
5 physical inputs
        |
        v
10 engineered features
        |
        v
Stage 1: retained/stripped classifier
        |
        +-- retained --> Stage 2: final X and radius regressor
        |
        +-- stripped --> stripping-time/radius regressor
```

The model architecture is implemented by
[`five_d_MLRP.py`](evolution_model/five_d_MLRP.py):

1. **Feature construction:** the five sampled inputs are expanded to ten
   features. Period, initial envelope fraction, and core-mass terms are
   logarithmically transformed; core radius, escape speed, equilibrium
   temperature, XUV flux, and a dimensionless photoevaporation parameter
   `Psi` are also calculated.
2. **Standardization:** a separate `StandardScaler` is fitted for each
   model stage, so all neural-network inputs have zero mean and unit
   variance.
3. **Stage 1 classifier:** an `MLPClassifier` with hidden layers `(64, 32)`
   predicts the probability that the planet retains an envelope. The
   retained class is defined by a final envelope fraction greater than
   `1e-3`; probability `>= 0.5` selects the retained branch.
4. **Stage 2 retained regressor:** an `MLPRegressor` with hidden layers
   `(100, 100, 50, 15)` predicts:
   - `log10(final X / initial X)`, constrained to non-positive values at
     prediction time; and
   - `log10(final transit radius in Earth radii)`.
5. **Stripped-planet regressor:** a second `(100, 100, 50, 15)`
   `MLPRegressor` is trained only on simulations with a finite, positive
   stripping time. It predicts:
   - `log10(stripping time in Myr)`; and
   - `log10(final transit radius in Earth radii)`.

All networks use ReLU activations and the Adam optimizer. The retained and
stripped regressors use multi-output training, while the classifier produces
two-class probabilities. The current training script uses one seed
(`ENSEMBLE_SEEDS = (42,)`), but the bundle stores each model in an ensemble
list so additional seeds can be averaged without changing the file format.

The ten model inputs are:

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
| `log_F_XUV` | Logarithm of integrated XUV flux |
| `log_Psi` | Logarithm of the dimensionless photoevaporation parameter |

The data split is reproducible: 80% training and 20% test with
`random_state=42`, stratified by whether the planet retains an envelope.
The classifier uses early stopping on a 10% validation fraction. Regressors
train for up to 3000 iterations with a tolerance of `1e-6` and L2 regularization
`alpha=1e-5`.

The bundle is saved to
[`FIVE_two_stage_emulator.joblib`](evolution_model/FIVE_two_stage_emulator.joblib).

Run the rough hyperparameter search with:

```bash
cd evolution_model
python HP_search.py --minutes 30 --workers 8
```

Useful options:

- `--data PATH`: training CSV;
- `--out-dir PATH`: search result directory;
- `--minutes FLOAT`: wall-clock budget;
- `--clf-frac FLOAT`: fraction assigned to classifier search;
- `--workers INTEGER`: process-pool worker count.

The convergence benchmark can be run with:

```bash
cd evolution_model
python five_d_MLRP_convergence.py
```

It evaluates model accuracy as the training-set size increases and writes
[`five_d_MLRP_convergence.png`](evolution_model/five_d_MLRP_convergence.png).

### Retained-track curve emulator

Train the Chebyshev/MLP curve model from
[`training_data_5D_logwarped.npz`](evolution_model/training_data_5D_logwarped.npz):

```bash
cd evolution_model
python FPCA_weights_training.py
```

This writes `FPCA_retained_cheb_emulator.joblib` alongside the script. Running
[`visualisation.py`](evolution_model/visualisation.py) loads that bundle and
overlays the reconstructed envelope-fraction track and its degree-5 Chebyshev
fit floor in the original and rescaled plots. The emulator was trained on
retained tracks, so its overlay is hidden when the current evolution is
stripped; the Chebyshev floor only spans the simulated history available.

## Loading the emulator

The model bundle is loaded with `joblib`:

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

[`Owen_and_Wu.py`](evolution_model/Owen_and_Wu.py) contains complete feature
construction and example prediction helpers. Reuse that implementation for
consistent scaling and derived physical features.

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

The code uses NumPy, SciPy, pandas, scikit-learn, Matplotlib, joblib, Numba,
and Pebble. Aiolos-table and plotting utilities additionally use the Python
standard library.

Create a virtual environment and install the dependencies from the repository
root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Numba compilation occurs on the first compiled fast-path call.