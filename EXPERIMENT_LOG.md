# WM-QF3 experiment log

Both primitive offline baselines cleared the Cube gate after the full budget. FQL finished at 68% and QF3 at 60%. The active matrix matches the two baselines to the WM H=4 action horizon. [Protocol record](results/protocol_status.json)

## 1. System & Environment Summary

- Host `5090gpu-edge-11`. GPU NVIDIA GeForce RTX 5090 with 32607 MiB reported by `nvidia-smi`. [System probe](results/system.json)
- Python 3.12.13, PyTorch 2.7.1+cu128, CUDA runtime 12.8, NVIDIA driver 570.153.02.
- Packages `gymnasium==1.4.0`, `mujoco==4.1.0`, `numpy==2.5.5`, `ogbench==1.2.2`.
- Offline OGBench uses the official train and validation splits and geometric future goals from the same trajectory. The relabeled reward is 1 on next-state Cube success and 0 otherwise. Dense HalfCheetah uses native online rewards. The frozen harness evaluates 50 seeded episodes per checkpoint on either task. [OGBench protocol](https://github.com/seohongpark/ogbench#usage-for-offline-goal-conditioned-rl)
- Offline chunk batches stay within physical episodes and the first relabeled goal hit. Dense online replay holds out complete episodes. The new actor, TD critic and bootstrap policy use the same action horizon within each variant.
- Repository HEAD at report generation `8e424db`. The log's own subsequent commit is outside this snapshot. The run rows use the hashes captured by training.
- The official train and validation archives passed CRC and SHA-256 checks. [Dataset manifest](results/validation/offline-dataset.json)
- `cube-single-play-v0` budget per run in gradient updates 150000.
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
| [E01-s0](results/offline/cube-single-play-v0/E01-s0.json) | 5b56037 | cube-single-play-v0 | FQL (H=1) | 0 | 0.68 / 0.68 | 0.76 | 5.552 | 0.038337536 | OK |
| [E01-chunk-s0](results/offline/cube-single-play-v0/E01-chunk-s0.json) | d781bb6 | cube-single-play-v0 | FQL (H=4) | 0 | 0.6 / 0.6 | 0.7 | 5.790 | 0.0396416 | OK |
| [E02-s0](results/offline/cube-single-play-v0/E02-s0.json) | d01a537 | cube-single-play-v0 | QF3 (H=1, δ=0.3) | 0 | 0.6 / 0.6 | 0.6 | 5.215 | 0.035294208 | OK |
| [E02-chunk-s0](results/offline/cube-single-play-v0/E02-chunk-s0.json) | 8e424db | cube-single-play-v0 | QF3 (H=4, δ=0.3) | 0 | 0.22 / 0.22 | 0.22 | 5.501 | 0.03621888 | OK |

Wall time is converted from saved seconds and displayed to three decimal places. Peak VRAM is PyTorch peak allocated memory in decimal GB. Missing measurements are shown as `—`. Run links contain the raw values.

## 3. Diagnostic Signals Table

| Run ID | wm_mse_1step | wm_mse_Hstep | grad_norm_p50 / p95 / max | prox_keep_ratio | cap_trigger_ratio | grad_sim_agreement |
| --- | --- | --- | --- | --- | --- | --- |

`grad_sim_agreement` in the new matrix reports the cosine between the world-model and critic gradients over the full action chunk. The archived runs used first-action gradients. Norms are measured before filtering. Cap triggers are measured after proximity masking and before the flow-time gate.

## 4. Key Observations & Anomalies

- `cube-single-play-v0` completed seed-zero configurations E01, E01-chunk, E02, E02-chunk.
- `cube-single-play-v0` H1A. `E05` vs `E01-chunk` has no configuration-matched completed seed pair. `E05` vs `E02-chunk` has no configuration-matched completed seed pair.
- `cube-single-play-v0` H1B. `E07` vs `E05` has no configuration-matched completed seed pair.
- The sanity gate uses primitive FQL and QF3. The new H1A comparison uses the H=4 baselines and matches the policy and critic horizon with E05.
- FQL uses the shared PyTorch backbone and minimum target Q. [FQL paper](https://arxiv.org/abs/2502.02538)
- E02 follows Gemini's endpoint-mask QF3 formula. Its critic receives the raw predicted endpoint, and the original paper queries a velocity-residual-clipped action. [QF3 paper, §3](https://qf3-rl.github.io/data/qf3.pdf#page=5)
- The flow-time comparison changes both the time window and total guidance strength. It measures the effect of applying the gate in this implementation. Mode selection was not measured.
- WM-QF3 acts on the first action of each sampled chunk and replans at every environment step. The world model rolls out primitive transitions and the return tail uses a target critic with the terminal action held fixed. [MAC chunk model](https://openreview.net/forum?id=WXGb9unEHo)

### Saved evaluation checkpoints

- `cube-single-play-v0` [E01-s0](results/offline/cube-single-play-v0/E01-s0.json) at environment steps (return / success) 25000 → 0.02 / 0.02, 50000 → 0.22 / 0.22, 75000 → 0.4 / 0.4, 100000 → 0.76 / 0.76, 125000 → 0.64 / 0.64, 150000 → 0.68 / 0.68.
- `cube-single-play-v0` [E01-chunk-s0](results/offline/cube-single-play-v0/E01-chunk-s0.json) at environment steps (return / success) 25000 → 0.02 / 0.02, 50000 → 0.42 / 0.42, 75000 → 0.66 / 0.66, 100000 → 0.64 / 0.64, 125000 → 0.7 / 0.7, 150000 → 0.6 / 0.6.
- `cube-single-play-v0` [E02-s0](results/offline/cube-single-play-v0/E02-s0.json) at environment steps (return / success) 25000 → 0.04 / 0.04, 50000 → 0.12 / 0.12, 75000 → 0.2 / 0.2, 100000 → 0.34 / 0.34, 125000 → 0.46 / 0.46, 150000 → 0.6 / 0.6.
- `cube-single-play-v0` [E02-chunk-s0](results/offline/cube-single-play-v0/E02-chunk-s0.json) at environment steps (return / success) 25000 → 0.08 / 0.08, 50000 → 0.04 / 0.04, 75000 → 0.22 / 0.22, 100000 → 0.2 / 0.2, 125000 → 0.2 / 0.2, 150000 → 0.22 / 0.22.

## 5. Recommended Next Actions for Tomorrow Morning

- Complete E01-chunk, E02-chunk, and E03–E08 on the same official offline Cube splits.
- For multi-seed expansion, look for a same-direction success gap of at least 10 percentage points over two consecutive checkpoints between an H=4 WM variant and the matched QF3 baseline. Rank WM candidates by final success, then by mean checkpoint success.
- Expand the two chunk baselines and top two WM configurations to seeds 1 and 2 after clear seed-zero separation. A dense fallback provides a control task with a learning signal.
- Before attributing a positive WM result to guidance, add the paper's clipped-query QF3 baseline. Match guidance strength when comparing flow-time gates and measure action-mode coverage directly.

## Archive

Cube pure-online screening with a 20,000-environment-step budget.

### Archived pure-online results

| Run ID | Git Hash | Task | Algo & Key Config | Seed | Final Return / Success | Best Return | Wall Time (min) | Peak VRAM (GB) | Status (OK/NaN/Timeout) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [E01-s0](results/cube-single-play-v0/E01-s0.json) | 5dc5f66 | cube-single-play-v0 | FQL (H=1) | 0 | 0.0 / 0.0 | 0.0 | 1.922 | 0.038185472 | OK |
| [E02-s0](results/cube-single-play-v0/E02-s0.json) | 9040e84 | cube-single-play-v0 | QF3 (H=1, δ=0.3) | 0 | 0.0 / 0.0 | 0.0 | 2.016 | 0.033327104 | OK |
| [E03-s0](results/cube-single-play-v0/E03-s0.json) | 8f3964a | cube-single-play-v0 | WM-QF3 (H=4, δ=—, c=—, τ min=0.0, λ=1.0, WM warmup=0) | 0 | 0.0 / 0.0 | 0.0 | 3.123 | 0.066329088 | OK |
| [E04-s0](results/cube-single-play-v0/E04-s0.json) | f7eaada | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=—, τ min=0.0, λ=1.0, WM warmup=0) | 0 | 0.0 / 0.0 | 0.0 | 3.102 | 0.066329088 | OK |
| [E05-s0](results/cube-single-play-v0/E05-s0.json) | 851cb8b | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=10.0, τ min=0.0, λ=1.0, WM warmup=0) | 0 | 0.0 / 0.0 | 0.0 | 3.165 | 0.066329088 | OK |
| [E06-s0](results/cube-single-play-v0/E06-s0.json) | e09c41d | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=3.0, τ min=0.0, λ=1.0, WM warmup=0) | 0 | 0.0 / 0.0 | 0.0 | 3.155 | 0.066329088 | OK |
| [E07-s0](results/cube-single-play-v0/E07-s0.json) | 9410727 | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=10.0, τ min=0.5, λ=1.0, WM warmup=0) | 0 | — / — | — | — | — | Interrupted: protocol pivot |

Wall time is converted from saved seconds and displayed to three decimal places. Peak VRAM is PyTorch peak allocated memory in decimal GB. Missing measurements are shown as `—`. Run links contain the raw values.

### Archived observations and failures

- `cube-single-play-v0` seed-zero runs still lacking a completed result E07, E08.
- Every saved checkpoint from completed `cube-single-play-v0` runs is at the zero-return and zero-success floor, leaving learning performance inconclusive on that task.
- Completed `cube-single-play-v0` runs recorded 0 training episode successes across 600 completed training episodes.
- `cube-single-play-v0` H1A. `E05` minus `E01` final `success_rate` has paired mean difference +0.0 (seed 0 +0.0). `E05` minus `E02` final `success_rate` has paired mean difference +0.0 (seed 0 +0.0).
- `cube-single-play-v0` H1B. `E07` vs `E05` has no configuration-matched completed seed pair.
- Archived E01 and E02 use primitive-action policies, so H1A changed both gradient source and action representation in the previous protocol.
- FQL uses the shared PyTorch backbone and minimum target Q. [FQL paper](https://arxiv.org/abs/2502.02538)
- E02 follows Gemini's endpoint-mask QF3 formula. Its critic receives the raw predicted endpoint, and the original paper queries a velocity-residual-clipped action. [QF3 paper, §3](https://qf3-rl.github.io/data/qf3.pdf#page=5)
- The flow-time comparison changes both the time window and total guidance strength. It measures the effect of applying the gate in this implementation. Mode selection was not measured.
- WM-QF3 acts on the first action of each sampled chunk and replans at every environment step. The world model rolls out primitive transitions and the return tail uses a target critic with the terminal action held fixed. [MAC chunk model](https://openreview.net/forum?id=WXGb9unEHo)

### Failed or interrupted runs

- `cube-single-play-v0` [E07-s0](results/cube-single-play-v0/E07-s0.json) recorded `Interrupted: protocol pivot`.

~~~
Coordinator and in-flight worker were terminated on the user's offline-protocol pivot.
~~~


### Saved evaluation checkpoints

- `cube-single-play-v0` [E01-s0](results/cube-single-play-v0/E01-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.
- `cube-single-play-v0` [E02-s0](results/cube-single-play-v0/E02-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.
- `cube-single-play-v0` [E03-s0](results/cube-single-play-v0/E03-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.
- `cube-single-play-v0` [E04-s0](results/cube-single-play-v0/E04-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.
- `cube-single-play-v0` [E05-s0](results/cube-single-play-v0/E05-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.
- `cube-single-play-v0` [E06-s0](results/cube-single-play-v0/E06-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.
