# WM-QF3 experiment log

## 1. System & Environment Summary

- Host `5090gpu-edge-11`. GPU NVIDIA GeForce RTX 5090 with 32607 MiB reported by `nvidia-smi`. [System probe](results/system.json)
- Python 3.12.13, PyTorch 2.7.1+cu128, CUDA runtime 12.8, NVIDIA driver 570.153.02.
- Packages `gymnasium==1.4.0`, `mujoco==4.1.0`, `numpy==2.5.5`, `ogbench==1.2.2`.
- Pure online off-policy training with the original simulator rewards. OGBench evaluates state observations conditioned on the episode goal and records the environment success flag. If a Gymnasium MuJoCo fallback appears, its episode return is measured on the native reward scale and is interpreted separately. Those tasks have no goal-success metric.
- Repository HEAD at report generation `9410727`. The log's own subsequent commit is outside this snapshot. The run rows use the hashes captured by training.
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
| [E03-s0](results/cube-single-play-v0/E03-s0.json) | 8f3964a | cube-single-play-v0 | WM-QF3 (H=4, δ=—, c=—, τ min=0.0, λ=1.0, WM warmup=0) | 0 | 0.0 / 0.0 | 0.0 | 3.123 | 0.066329088 | OK |
| [E04-s0](results/cube-single-play-v0/E04-s0.json) | f7eaada | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=—, τ min=0.0, λ=1.0, WM warmup=0) | 0 | 0.0 / 0.0 | 0.0 | 3.102 | 0.066329088 | OK |
| [E05-s0](results/cube-single-play-v0/E05-s0.json) | 851cb8b | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=10.0, τ min=0.0, λ=1.0, WM warmup=0) | 0 | 0.0 / 0.0 | 0.0 | 3.165 | 0.066329088 | OK |
| [E06-s0](results/cube-single-play-v0/E06-s0.json) | e09c41d | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=3.0, τ min=0.0, λ=1.0, WM warmup=0) | 0 | 0.0 / 0.0 | 0.0 | 3.155 | 0.066329088 | OK |
| [E07-s0](results/cube-single-play-v0/E07-s0.json) | 9410727 | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=10.0, τ min=0.5, λ=1.0, WM warmup=0) | 0 | — / — | — | — | — | Interrupted: protocol pivot |

Wall time is converted from saved seconds and displayed to three decimal places. Missing measurements are shown as `—`. Run links contain the raw values.

## 3. Diagnostic Signals Table

| Run ID | wm_mse_1step | wm_mse_Hstep | grad_norm_p50 / p95 / max | prox_keep_ratio | cap_trigger_ratio | grad_sim_agreement |
| --- | --- | --- | --- | --- | --- | --- |
| [E03-s0](results/cube-single-play-v0/E03-s0.json) at update 5000 | 0.0032258429564535618 | 0.004042774438858032 | 0.006745252292603254 / 0.011549764312803745 / 0.01260635070502758 | 1.0 | 0.0 | 0.5943301320075989 |
| [E03-s0](results/cube-single-play-v0/E03-s0.json) at update 10000 | 0.0007447990356013179 | 0.0013692749198526144 | 0.0034302144777029753 / 0.005385999567806721 / 0.005696370266377926 | 1.0 | 0.0 | 0.6849843263626099 |
| [E03-s0](results/cube-single-play-v0/E03-s0.json) at update 15000 | 0.0020042972173541784 | 0.0021384120918810368 | 0.0023615595418959856 / 0.0038140369579195976 / 0.005670360289514065 | 1.0 | 0.0 | 0.6888418793678284 |
| [E04-s0](results/cube-single-play-v0/E04-s0.json) at update 5000 | 0.003296338953077793 | 0.0044301836751401424 | 0.007073141634464264 / 0.013375024311244488 / 0.014783833175897598 | 0.5054687857627869 | 0.0 | 0.6254026889801025 |
| [E04-s0](results/cube-single-play-v0/E04-s0.json) at update 10000 | 0.0007625730941072106 | 0.0013565461849793792 | 0.0034692271146923304 / 0.00596570922061801 / 0.007133677136152983 | 0.6382812857627869 | 0.0 | 0.7148116827011108 |
| [E04-s0](results/cube-single-play-v0/E04-s0.json) at update 15000 | 0.001166371162980795 | 0.0012251947773620486 | 0.002356481971219182 / 0.0031001598108559847 / 0.0032221029978245497 | 0.617968738079071 | 0.0 | 0.7237252593040466 |
| [E05-s0](results/cube-single-play-v0/E05-s0.json) at update 5000 | 0.003296338953077793 | 0.0044301836751401424 | 0.007073141634464264 / 0.013375024311244488 / 0.014783833175897598 | 0.5054687857627869 | 0.0 | 0.6254026889801025 |
| [E05-s0](results/cube-single-play-v0/E05-s0.json) at update 10000 | 0.0007625730941072106 | 0.0013565461849793792 | 0.0034692271146923304 / 0.00596570922061801 / 0.007133677136152983 | 0.6382812857627869 | 0.0 | 0.7148116827011108 |
| [E05-s0](results/cube-single-play-v0/E05-s0.json) at update 15000 | 0.001166371162980795 | 0.0012251947773620486 | 0.002356481971219182 / 0.0031001598108559847 / 0.0032221029978245497 | 0.617968738079071 | 0.0 | 0.7237252593040466 |
| [E06-s0](results/cube-single-play-v0/E06-s0.json) at update 5000 | 0.003416655119508505 | 0.004482264164835215 | 0.0069643850438296795 / 0.011839202605187893 / 0.013075575232505798 | 0.5023437738418579 | 0.0 | 0.5995779633522034 |
| [E06-s0](results/cube-single-play-v0/E06-s0.json) at update 10000 | 0.0007099249050952494 | 0.001340440008789301 | 0.003483001608401537 / 0.005824596155434847 / 0.0061553106643259525 | 0.6265625357627869 | 0.0 | 0.7618924379348755 |
| [E06-s0](results/cube-single-play-v0/E06-s0.json) at update 15000 | 0.0008601053268648684 | 0.0009570555994287133 | 0.001976047409698367 / 0.003884778590872884 / 0.0043190596625208855 | 0.624218761920929 | 0.0 | 0.7953486442565918 |
| [E07-s0](results/cube-single-play-v0/E07-s0.json) at update 5000 | 0.003222965868189931 | 0.003811161033809185 | 0.0070953890681266785 / 0.012477250769734383 / 0.013547356240451336 | 0.49921876192092896 | 0.0 | 0.604080080986023 |

`grad_sim_agreement` reports the cosine between the world-model and critic gradients for the first action of each chunk.

## 4. Key Observations & Anomalies

- `cube-single-play-v0` seed-zero runs still lacking a completed result E07, E08.
- Every saved checkpoint from completed `cube-single-play-v0` runs is at the zero-return and zero-success floor, leaving learning performance inconclusive on that task.
- `cube-single-play-v0` H1A. `E05` minus `E01` final `success_rate` has paired mean difference +0.0 (seed 0 +0.0). `E05` minus `E02` final `success_rate` has paired mean difference +0.0 (seed 0 +0.0).
- `cube-single-play-v0` H1B. `E07` vs `E05` has no configuration-matched completed seed pair.
- H1A changes both the gradient source and the action representation. WM-QF3 uses a chunk policy, while the baseline runs use primitive-action policies. The paired results are preliminary screening evidence.
- FQL is the shared-backbone, minimum target-Q implementation in the pure online regime. QF3 denotes the replay-proximity-filtered critic gradient specified in the study plan.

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

## 5. Recommended Next Actions for Tomorrow Morning

- Complete the primary task's missing seed-zero runs and inspect exact failures before extending the matrix.
- If the primary task is at the sparse-reward floor, establish an exploration or common offline-to-online baseline on the same frozen evaluation protocol. Keep the original online screen for comparison.
- If the screen separates methods, extend the baselines and top two WM variants on paired seeds. Add a horizon-matched actor control before attributing a gain to the model gradient.
