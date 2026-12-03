# WM-QF3 experiment log

Both primitive offline baselines cleared the Cube gate after the full budget. FQL finished at 68% and QF3 at 60%. The active matrix matches the two baselines to the WM H=4 action horizon. [Protocol record](results/protocol_status.json)

## 1. System & Environment Summary

- Host `5090gpu-edge-11`. GPU NVIDIA GeForce RTX 5090 with 32607 MiB reported by `nvidia-smi`. [System probe](results/system.json)
- Python 3.12.13, PyTorch 2.7.1+cu128, CUDA runtime 12.8, NVIDIA driver 570.153.02.
- Packages `gymnasium==1.4.0`, `mujoco==4.1.0`, `numpy==2.5.5`, `ogbench==1.2.2`.
- Offline OGBench uses the official train and validation splits and geometric future goals from the same trajectory. The relabeled reward is 1 on next-state Cube success and 0 otherwise. Dense HalfCheetah uses native online rewards. The frozen harness evaluates 50 seeded episodes per checkpoint on either task. [OGBench protocol](https://github.com/seohongpark/ogbench#usage-for-offline-goal-conditioned-rl)
- Offline chunk batches stay within physical episodes and the first relabeled goal hit. Dense online replay holds out complete episodes. The new actor, TD critic and bootstrap policy use the same action horizon within each variant.
- Repository HEAD at report generation `e79bd78`. The log's own subsequent commit is outside this snapshot. The run rows use the hashes captured by training.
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
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) | e79bd78 | cube-single-play-v0 | WM-QF3 (H=4, δ=—, c=—, τ min=0.0, λ=1.0, WM warmup=10000) | 0 | 0.06 / 0.06 | 0.2 | 9.045 | 0.084045312 | OK |

Wall time is converted from saved seconds and displayed to three decimal places. Peak VRAM is PyTorch peak allocated memory in decimal GB. Missing measurements are shown as `—`. Run links contain the raw values.

## 3. Diagnostic Signals Table

| Run ID | wm_mse_1step | wm_mse_Hstep | grad_norm_p50 / p95 / max | prox_keep_ratio | cap_trigger_ratio | grad_sim_agreement |
| --- | --- | --- | --- | --- | --- | --- |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 5000 | 0.0017445723060518503 | 0.0069442614912986755 | 0.03952350094914436 / 0.20837263762950897 / 0.7232787609100342 | 1.0 | 0.0 | 0.5169899463653564 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 10000 | 0.0016780589940026402 | 0.004630533512681723 | 0.019383832812309265 / 0.5185522437095642 / 2.0604236125946045 | 1.0 | 0.0 | 0.3961801826953888 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 15000 | 0.0008097494719550014 | 0.0037935052532702684 | 0.02331213839352131 / 0.6886000633239746 / 5.261685371398926 | 1.0 | 0.0 | 0.42749613523483276 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 20000 | 0.00048256097943522036 | 0.003927355632185936 | 0.018610604107379913 / 0.5432686805725098 / 0.8935877680778503 | 1.0 | 0.0 | 0.5261027216911316 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 25000 | 0.0005123653099872172 | 0.002504979493096471 | 0.017145292833447456 / 0.4020293056964874 / 1.5076878070831299 | 1.0 | 0.0 | 0.5322781205177307 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 30000 | 0.0005368067650124431 | 0.002086206106469035 | 0.015231926925480366 / 0.7441845536231995 / 1.3288480043411255 | 1.0 | 0.0 | 0.48858878016471863 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 35000 | 0.0006659150822088122 | 0.0021088067442178726 | 0.01334272138774395 / 0.5060245990753174 / 1.178932547569275 | 1.0 | 0.0 | 0.44759637117385864 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 40000 | 0.0006512545514851809 | 0.0022187787108123302 | 0.014148459769785404 / 0.6129419803619385 / 3.6337697505950928 | 1.0 | 0.0 | 0.39174535870552063 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 45000 | 0.0006085237837396562 | 0.0014321650378406048 | 0.015058878809213638 / 0.35985416173934937 / 3.2060468196868896 | 1.0 | 0.0 | 0.4469115734100342 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 50000 | 0.0005301262717694044 | 0.0018131234683096409 | 0.014515495859086514 / 0.1606169492006302 / 0.7440435290336609 | 1.0 | 0.0 | 0.1521892547607422 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 55000 | 0.0010063115041702986 | 0.001236987067386508 | 0.012341761961579323 / 0.3970078229904175 / 1.4746460914611816 | 1.0 | 0.0 | 0.3501635491847992 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 60000 | 0.000437398673966527 | 0.0016419506864622235 | 0.013674157671630383 / 0.8179144263267517 / 2.8189902305603027 | 1.0 | 0.0 | 0.40471968054771423 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 65000 | 0.0003491408715490252 | 0.0014728069072589278 | 0.011533640325069427 / 0.6478086113929749 / 4.212491035461426 | 1.0 | 0.0 | 0.23351195454597473 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 70000 | 0.0005410881130956113 | 0.001479375408962369 | 0.010773024521768093 / 0.3650118410587311 / 1.6142470836639404 | 1.0 | 0.0 | 0.47723934054374695 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 75000 | 0.0003988835378549993 | 0.0014640343142673373 | 0.012746710330247879 / 0.8913965225219727 / 3.7876951694488525 | 1.0 | 0.0 | 0.40869295597076416 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 80000 | 0.0006063240580260754 | 0.0014589469647035003 | 0.011787153780460358 / 0.33417949080467224 / 5.0928263664245605 | 1.0 | 0.0 | 0.39835792779922485 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 85000 | 0.0005857551004737616 | 0.0011645546182990074 | 0.011756684631109238 / 0.2416008710861206 / 2.2712299823760986 | 1.0 | 0.0 | 0.346238374710083 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 90000 | 0.000518187356647104 | 0.0011475648498162627 | 0.010397080332040787 / 0.8693084716796875 / 2.1196298599243164 | 1.0 | 0.0 | 0.28542080521583557 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 95000 | 0.0003767608432099223 | 0.0015401779673993587 | 0.013275940902531147 / 0.8684131503105164 / 3.917698621749878 | 1.0 | 0.0 | 0.5189378261566162 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 100000 | 0.0003134988364763558 | 0.0013153948821127415 | 0.015461667440831661 / 0.3612358272075653 / 0.615230143070221 | 1.0 | 0.0 | 0.31180399656295776 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 105000 | 0.00024665455566719174 | 0.0012558095622807741 | 0.012678040191531181 / 0.4471098780632019 / 0.9673179388046265 | 1.0 | 0.0 | 0.27572599053382874 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 110000 | 0.0006178870098665357 | 0.001072689308784902 | 0.012762907892465591 / 0.6886655688285828 / 4.683274269104004 | 1.0 | 0.0 | 0.30078279972076416 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 115000 | 0.00031221110839396715 | 0.0009274327894672751 | 0.01126449927687645 / 0.33694225549697876 / 1.0921976566314697 | 1.0 | 0.0 | 0.3475012481212616 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 120000 | 0.0003163634683005512 | 0.0010748497443273664 | 0.01696387305855751 / 0.2767709493637085 / 2.35550594329834 | 1.0 | 0.0 | 0.4525492787361145 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 125000 | 0.00033174382406286895 | 0.0010161177488043904 | 0.010324690490961075 / 1.377540946006775 / 3.1502697467803955 | 1.0 | 0.0 | 0.22017966210842133 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 130000 | 0.00032292280229739845 | 0.0011685341596603394 | 0.015418400056660175 / 0.27755534648895264 / 3.6550559997558594 | 1.0 | 0.0 | 0.38404321670532227 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 135000 | 0.0004388614615891129 | 0.0010466480161994696 | 0.011547226458787918 / 1.0697602033615112 / 2.892275333404541 | 1.0 | 0.0 | 0.3096458315849304 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 140000 | 0.0003825495659839362 | 0.000986654544249177 | 0.011015365831553936 / 0.12222597002983093 / 4.830048561096191 | 1.0 | 0.0 | 0.2197384238243103 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 145000 | 0.0003197795304004103 | 0.000883562199305743 | 0.012051002122461796 / 1.0345423221588135 / 1.9709666967391968 | 1.0 | 0.0 | 0.3271520137786865 |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at update 150000 | 0.0002833541657309979 | 0.0011709420941770077 | 0.016763009130954742 / 1.0083131790161133 / 2.063676357269287 | 1.0 | 0.0 | 0.3652501702308655 |

`grad_sim_agreement` in the new matrix reports the cosine between the world-model and critic gradients over the full action chunk. The archived runs used first-action gradients. Norms are measured before filtering. Cap triggers are measured after proximity masking and before the flow-time gate.

## 4. Key Observations & Anomalies

- `cube-single-play-v0` completed seed-zero configurations E01, E01-chunk, E02, E02-chunk, E03.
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
- `cube-single-play-v0` [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at environment steps (return / success) 25000 → 0.06 / 0.06, 50000 → 0.2 / 0.2, 75000 → 0.16 / 0.16, 100000 → 0.1 / 0.1, 125000 → 0.1 / 0.1, 150000 → 0.06 / 0.06.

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
