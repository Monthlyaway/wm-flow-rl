# WM-QF3 experiment log

## 1. System & Environment Summary

- Host `5090gpu-edge-11`. GPU NVIDIA GeForce RTX 5090 with 32607 MiB reported by `nvidia-smi`. [System probe](results/system.json)
- Python 3.12.13, PyTorch 2.7.1+cu128, CUDA runtime 12.8, NVIDIA driver 570.153.02.
- Packages `gymnasium==1.4.0`, `mujoco==4.1.0`, `numpy==2.5.5`, `ogbench==1.2.2`.
- Pure online off-policy training with the original simulator rewards. OGBench evaluates state observations conditioned on the episode goal and records the environment success flag. If a Gymnasium MuJoCo fallback appears, its episode return is measured on the native reward scale and is interpreted separately. Those tasks have no goal-success metric.
- Repository HEAD at report generation `9040e84`. The log's own subsequent commit is outside this snapshot. The run rows use the hashes captured by training.
- `cube-single-play-v0` budget per run in environment steps 20000.
- Smoke `cube-single-play-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [fql-h1](results/smoke/fql-h1.json)
- Smoke `cube-single-play-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [qf3-checkpoint-eval](results/smoke/qf3-checkpoint-eval.json)
- Smoke `cube-single-play-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [qf3-h1](results/smoke/qf3-h1.json)
- Smoke `cube-single-play-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [random-cube](results/smoke/random-cube.json)
- Smoke `pointmaze-medium-navigate-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [random-pointmaze](results/smoke/random-pointmaze.json)
- Smoke `cube-single-play-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [wm_qf3-h4](results/smoke/wm_qf3-h4.json)
- Smoke `cube-single-play-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [wm_qf3-h8](results/smoke/wm_qf3-h8.json)

## 2. Master Results Table

| Run ID | Git Hash | Task | Algo & Key Config | Seed | Final Return / Success | Best Return | Wall Time (min) | Peak VRAM (GB) | Status (OK/NaN/Timeout) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [E01-s0](results/cube-single-play-v0/E01-s0.json) | 5dc5f66 | cube-single-play-v0 | FQL (H=1) | 0 | 0.0 / 0.0 | 0.0 | 1.922 | 0.038185472 | OK |
| [E02-s0](results/cube-single-play-v0/E02-s0.json) | 9040e84 | cube-single-play-v0 | QF3 (H=1, δ=0.3) | 0 | 0.0 / 0.0 | 0.0 | 2.016 | 0.033327104 | OK |

Wall time is converted from saved seconds and displayed to three decimal places. Missing measurements are shown as `—`. Run links contain the raw values.

## 3. Diagnostic Signals Table

| Run ID | wm_mse_1step | wm_mse_Hstep | grad_norm_p50 / p95 / max | prox_keep_ratio | cap_trigger_ratio | grad_sim_agreement |
| --- | --- | --- | --- | --- | --- | --- |

`grad_sim_agreement` reports the cosine between the world-model and critic gradients for the first action of each chunk.

## 4. Key Observations & Anomalies

- `cube-single-play-v0` seed-zero runs still lacking a completed result E03, E04, E05, E06, E07, E08.
- Every saved checkpoint from completed `cube-single-play-v0` runs is at the zero-return and zero-success floor, leaving learning performance inconclusive on that task.
- `cube-single-play-v0` H1A. `E05` vs `E01` has no configuration-matched completed seed pair. `E05` vs `E02` has no configuration-matched completed seed pair.
- `cube-single-play-v0` H1B. `E07` vs `E05` has no configuration-matched completed seed pair.
- H1A changes both the gradient source and the action representation. WM-QF3 uses a chunk policy, while the baseline runs use primitive-action policies. The paired results are preliminary screening evidence.
- FQL is the shared-backbone, minimum target-Q implementation in the pure online regime. QF3 denotes the replay-proximity-filtered critic gradient specified in the study plan.

### Saved evaluation checkpoints

- `cube-single-play-v0` [E01-s0](results/cube-single-play-v0/E01-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.
- `cube-single-play-v0` [E02-s0](results/cube-single-play-v0/E02-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.

## 5. Recommended Next Actions for Tomorrow Morning

- Complete the primary task's missing seed-zero runs and inspect exact failures before extending the matrix.
- If the primary task is at the sparse-reward floor, establish an exploration or common offline-to-online baseline on the same frozen evaluation protocol. Keep the original online screen for comparison.
- If the screen separates methods, extend the baselines and top two WM variants on paired seeds. Add a horizon-matched actor control before attributing a gain to the model gradient.
