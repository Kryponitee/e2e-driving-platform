# Changelog

## Unreleased

### Added

- Initial scalable repository structure.
- Core data contracts for E2E components.
- Roadmap, backlog, architecture, and experiment templates.
- GitHub task, experiment, bug, PR, and CI templates.
- Framework-neutral `BaseEncoder V1`, observable-only `EncoderInput`, validated
  `SceneRepresentation`, and two deterministic reference encoders.
- Dual-server external storage contract, safe directory checker, checkpoint retention policy,
  and backup tiers.
- Time-conditioned trainable `RegressionPlanner` with a differentiable Torch forward path and
  a `TrajectorySet V1` inference adapter.
- Mask-aware trajectory regression loss with Smooth L1 position supervision, periodic heading
  error, and finite-gradient validation on both server CPU environments.
- Reusable trajectory Planner train/validation loops with safe label separation and structured
  epoch, step, loss, learning-rate, and valid-pose logging.
- Atomic Planner and optimizer checkpoints with validated resume state, protected `best` and
  `last` aliases, managed-directory safety, and recent-epoch retention.
- Deterministic eight-sample CPU tiny-overfit CLI with automatic convergence, checkpoint reload,
  recent-epoch, and cross-server reproducibility acceptance gates.
- One-command server bootstrap with safe environment reuse/creation, automatic hardware discovery,
  live test output, and visible tiny-overfit progress.
- CPU-only newcomer research quickstart covering one real NAVSIM scene, reference encoder
  switching, a contract-validated reference planner, and inspectable PNG/NPY/JSON artifacts.
