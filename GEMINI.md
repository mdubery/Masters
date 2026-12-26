# Astrophysics Research Repo Rules

## Read-Only Physics & Data (NEVER modify without explicit user approval)
- Treat the following files as strictly read-only:
  - `evolution_model/constants.py`
  - `evolution_model/fast_evolver.py`
  - `evolution_model/fluence_utils.py`
  - `evolution_model/NA_training_data_5D_logwarped.npz`
  - `evolution_model/NA_unified_emulator.pt`
  - `evolution_model/FIVE_two_stage_emulator.joblib`
  - `evolution_model/kuma_curr_*.pt`
- Never silently change physical constants, unit conversions, `Stripping_Threshold` (1.5e-6), `use_Lcore` (True), `initial_KH_timescale` (100.0 Myr), or parameter bounds.
- If a fix requires changing any file above, STOP, explain why, and wait for explicit "yes" confirmation before editing.

## Emulator & Compute Standards
- Always use `PhotoevapEmulator` from `unified_emulator.py` (pure PyTorch, zero TensorFlow imports at runtime).
- Do not re-introduce TensorFlow or `joblib` into inference, plotting, or MCMC scripts.
- Respect `emu.param_bounds` in all priors so walkers never extrapolate outside the neural network training domain.
- Set `torch.set_num_threads(1)` in multiprocessing / worker scripts to prevent CPU oversubscription.
- Never run long MCMC chains (>30 seconds) without asking first; verify new inference code on a small synthetic smoke test first.

## Learning & Transparency Rules (Thesis Work)
- Before writing statistical or inference code (likelihoods, priors, KDEs, completeness maps, MCMC setups), briefly explain the math and every assumption in plain English first.
- Keep new experiments in separate scripts (e.g., `inference/` or `experiments/`) rather than modifying working core files.
- Never silently swap in approximations, hardcoded fudge factors, or dummy values without flagging them clearly with `# ASSUMPTION:`.
- After any edit that touches `unified_emulator.py` or physics helpers, run `python unified_emulator.py` to confirm outputs still match.