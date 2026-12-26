```mermaid
flowchart LR
    S["1. 5D Sobol Sampling<br/>(P, M*, M_core, ρ, X_int)"]
    F["2. Track & Domain Filtering<br/>Physical validity, bounds,<br/>and convergence checks"]

    subgraph SIM["3. Physical Forward Simulations"]
        direction TB
        FAST["Fast Endpoint Runs<br/>fast_evolver.py (5 Gyr)<br/>Large sample for sharp boundary"]
        SLOW["Slow Full-History Tracks<br/>RK45_driver (return_history=True)<br/>Log-warped time τ ∈ [0, 1]"]
    end

    subgraph ML["4. Two-Stage Neural Emulator Training"]
        direction TB
        S1["Stage 1: Endpoint Models<br/>• 3-seed Classifier (Retained vs. Stripped)<br/>• Retained Regressor → X_end, R_end<br/>• Stripped Regressor → f_strip → t_strip"]
        S2["Stage 2: Kumaraswamy Time-Shape Models<br/>• Retained branch: X(τ), R(τ)<br/>• Stripped branch: X(τ), R(τ)<br/>(Monotonic normalized curves)"]
    end

    R0["Static Structure at t_start (10 Myr)<br/>fast_evolver._solve_structure (Numba)<br/>→ Exact R_init"]

    OUT["5. Complete Unified Model<br/>NA_unified_emulator.pt + PhotoevapEmulator<br/>Pure PyTorch (~9.6 µs/planet)<br/>→ predict_at_age / Population MCMC"]

    S --> F
    F --> FAST
    F --> SLOW
    FAST --> S1
    SLOW --> S2
    S1 -. "Endpoints (t_strip, X_end, R_end)<br/>condition & unrescale shapes" .-> S2
    S1 --> OUT
    S2 --> OUT
    R0 --> OUT
```