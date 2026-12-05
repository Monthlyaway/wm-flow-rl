# WM-QF3-RESET-2026-12

The reward-based OGBench reset was paused on 2026-12-05 at 11:46 CST at the user's request. Five local seed-0 runs finished at 1M updates. Two MAC jobs were interrupted, and both GPUs were clear after the trainers and dispatchers exited. The unfinished comparisons use original-paper results where a matching result exists. [Separate Phase 1–5 log](EXPERIMENT_LOG.md)

## What the original baseline got wrong

- The Phase 1–5 comparison treated goal-conditioned `-v0` results as if they measured the papers' fixed-task `-singletask-taskN-v0` benchmark. The historical evaluator mixed goals, and its binary relabeling discarded the fixed-task manipulation rewards for partial progress.
- The historical FQL arm used a four-action critic, 150k–500k updates, `alpha=10`, target-min aggregation, and two 256-wide SiLU layers. Released FQL uses one-step TD, 1M updates, `alpha=300` on the audited Cube and Scene tasks, target-mean aggregation on those tasks, and four 512-wide GELU layers. The reset changed these settings together, so the local comparison provides no isolated effect size for any one change.
- The historical MAC-RS-16 arm reranked proposals with a one-chunk ensemble and an existing Twin-Q. Released MAC learns its value with ten imagined ten-action chunks and evaluates one-pass proposals with the resulting chunk Q. The historical label attributed the result to the wrong method. [Line-level baseline audit](BASELINE_AUDIT.md)

## What the reset changed

The reset pinned the official FQL, QC, DQC, MAC, and OGBench source revisions, fixed task IDs, launch settings, and dataset hashes. The shared launcher uses each upstream trainer and its native evaluator. It directs dataset reads to the verified cache and records flags, checkpoints, losses, evaluation counts, and wall time. FQL and QC used 50 episodes per checkpoint, and MAC used 15. The fixed-reset replay was verified separately with real smoke checkpoints on the Mac CPU. [Five-module map](UNIFIED_FRAMEWORK_MAP.md) · [Resolved flags and receipts](reset_benchmarks/receipts/stage2/)

## Local results at the pause

| Verified seed-0 run | 1M episodes | 800k / 900k / 1M average | Full job | Job minus native eval | Native 1M eval |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Cube Single FQL, RTX 4090 D](reset_benchmarks/receipts/stage2/4090-edge-04/cube-single-fql-s0-attempt2/receipt.json) | 50/50 (100%) | 95.3% | 19m 53s | 18m 43s | 4.96s / 3,347 transitions |
| [Cube Double FQL, RTX 5090](reset_benchmarks/receipts/stage2/5090-edge-11/cube-double-fql-s0-attempt2/receipt.json) | 19/50 (38%) | 44.0% | 21m 20s | 15m 14s | 35.19s / 21,474 transitions |
| [Scene FQL, RTX 4090 D](reset_benchmarks/receipts/stage2/4090-edge-04/scene-fql-s0/receipt.json) | 42/50 (84%) | 91.3% | 25m 27s | 18m 15s | 35.87s / 22,596 transitions |
| [Cube Double QC-FQL, RTX 5090](reset_benchmarks/receipts/stage2/5090-edge-11/cube-double-qc-fql-s0/receipt.json) | 22/50 (44%) | 34.0% | 22m 22s | 17m 12s | 25.78s / 19,181 transitions |
| [Cube Single QC-FQL, RTX 4090 D](reset_benchmarks/receipts/stage2/4090-edge-04/cube-single-qc-fql-s0/receipt.json) | 49/50 (98%) | 94.7% | 19m 48s | 18m 56s | 4.34s / 3,038 transitions |

All three FQL seed-0 checkpoints and the Cube Double QC-FQL seed-0 checkpoint passed their individual floors. Cube Single QC-FQL passed the implementation and scope review and has no exact published row. Cube Double QC-FQL scored 44% at 1M and 50% at the separate 999,999 evaluation. The local values cover one training seed per row. [Cube Single QC-FQL scope review](reset_benchmarks/receipts/stage2-reviews/cube-single-qc-fql-s0.json)

| Interrupted MAC run | Worker | Last logged update | Last native evaluation | Evidence |
| --- | --- | ---: | ---: | --- |
| Cube Single task 2, seed 0 | RTX 4090 D | 400k | 15/15 at 400k | [Native evaluation timing](reset_benchmarks/receipts/stage2-paused/4090-edge-04/cube-single-mac-s0/eval_timing.jsonl) |
| Cube Double task 2, seed 0 | RTX 5090 | 770k | 8/15 at 700k | [Native evaluation timing](reset_benchmarks/receipts/stage2-paused/5090-edge-11/cube-double-mac-s0/eval_timing.jsonl) |

Both native loss logs were finite through the last recorded row. The archived raw MAC receipts retain their last `running` state because termination occurred before the wrapper wrote a terminal receipt. Process and GPU checks confirmed both exits. Each native output directory retained only `params_1.pkl`. The 400k and 700k scores are evaluations recorded during training. The full three-seed grid, formal paired GPU replays, and DQC GPU timing were incomplete at the pause.

## Original-paper results for unfinished comparisons

| Unfinished local comparison | Original-paper result |
| --- | --- |
| FQL on Puzzle 3×3 task 4 | 16 ± 5% |
| MAC on Cube Single task 2, Scene task 2, Cube Double task 2, Puzzle 3×3 task 4 | 100 ± 0%, 100 ± 0%, 50 ± 12%, 0 ± 0%, respectively |
| QC-FQL on Scene task 2 and Puzzle 3×3 task 4, sparse reward | 88% [82, 94] and 75% [25, 100], respectively |
| QC-FQL on standard-reward Scene task 2 and Puzzle 3×3 task 4 | Unreported in the QC-FQL paper |
| DQC on Puzzle 4×5, oracle goals, critic/policy horizons 25/5 | 96% [95, 97] success. Local GPU timing unavailable. |

The [full paper table and evaluation protocols](UNIFIED_FRAMEWORK_MAP.md#original-paper-baselines) also cover the authors' multi-seed results for the settings completed locally with seed 0. The papers report aggregate statistics over their own seeds. [FQL Table 3](https://arxiv.org/pdf/2502.02538v2#page=17) · [QC-FQL Table 6](https://arxiv.org/pdf/2507.07969v3#page=32) · [MAC Table 13](https://proceedings.iclr.cc/paper_files/paper/2026/file/1056d17e239b7f82fbfe47170cced506-Paper-Conference.pdf#page=21) · [DQC Table 3](https://arxiv.org/pdf/2512.10926v1#page=21)

The MAC paper reports a single-task average of 3.1 hours of training and 2.5 ms of inference on an RTX A5000. The local timing table above covers the completed 4090 D and 5090 jobs. [MAC Appendix A.2](https://proceedings.iclr.cc/paper_files/paper/2026/file/1056d17e239b7f82fbfe47170cced506-Paper-Conference.pdf#page=17)

## Related Stage 3 literature

The controlled substitutions remained unrun at the pause. MAC Table 3 reports the authors' joint `MAC (FQL)` variant at 40 ± 47% on Scene task 2, 2 ± 3% on Cube Double task 2, and 0 ± 0% on Puzzle 3×3 task 4. The corresponding MAC results are 100 ± 0%, 50 ± 12%, and 0 ± 0%. The published variant also changes the policy used for imagined rollouts during training. The planned frozen-checkpoint extraction, direct-model actor gradient on QC-FQL, and single value-backup substitutions have no exact result in the audited papers. [MAC Table 3](https://proceedings.iclr.cc/paper_files/paper/2026/file/1056d17e239b7f82fbfe47170cced506-Paper-Conference.pdf#page=9) · [MAC Appendix A.3](https://proceedings.iclr.cc/paper_files/paper/2026/file/1056d17e239b7f82fbfe47170cced506-Paper-Conference.pdf#page=18) · [Original QC-FQL method](https://arxiv.org/html/2507.07969v3)

## Work completed before the pause

<details>
<summary>Chronological implementation and validation notes</summary>

FQL's first smoke attempts exposed an argument-discovery error in the launcher. ML Collections reads nested `--agent.*` overrides at import. Both retries completed native two-update smokes and saved checkpoints after the launcher installed the official argument vector before import. The formal seed-0 jobs used the corrected wrapper and the same upstream commits. Seed-0 queues hold the later jobs until the first FQL 1M receipt completes. All NPZ inputs were found in the existing caches and SHA-256 matched their Mac copies.

First live checkpoints on 2026-12-05 showed Cube Single FQL at 47/50 at 100k, 45/50 at 200k, and 47/50 at 600k. Cube Double FQL was 0/50 at 100k and 200k, 6/50 at 300k, 12/50 at 400k, and 15/50 at 500k. The archived Phase 1–5 Cube Double FQL run was 0/50 at the same 500k budget under its multi-goal protocol. The equal-budget comparison still includes changes to the task goal, dataset labels, and agent configuration. The 1M checkpoints determine the gate.

The released MAC imports a missing helper that its trainer never calls. The launcher supplies a fail-closed import shim. QC's generic entry point imports RoboMimic even for OGBench. Its ancillary CPU Torch/Torchvision wheels avoid a conflict between Torch CUDA 13 and the pinned JAX CUDA 12 NCCL runtime. The QC package freezes differ by the 5090's CMake build dependency. FQL and MAC each have identical freezes across both hosts. [Worker package freezes](reset_benchmarks/runtime_snapshots/)

The paired timing rehearsal compared 50 identical fixed reset seeds on each of the four tasks on MuJoCo 3.3.1. With NumPy held fixed, initial observations, physical states, and targets matched byte-for-byte across OGBench 1.1.0, 1.1.2, and 1.1.3. With native NumPy 1.26 and 2.2, all matched starts agreed at `1e-10` and the target poses agreed byte-for-byte. Native training evaluation keeps each upstream reset behavior. Timing on a common schedule is a separate replay of completed checkpoints, with reset fingerprints recorded per method.

DQC timing uses its released Puzzle 4×5 oracle benchmark, seed `100001`, and critic/policy horizons 25/5 on both GPUs. The native 1M loop applies 1,000,001 updates because index zero also trains. The released train and validation data passed SHA-256 and ZIP CRC checks on the Mac. Both workers verified matching SHA-256 before installing their copies under `~/wm-flow-reset/datasets`. The native DQC CPU smoke on the Mac ran three optimizer updates and evaluated all five tasks at indices 0 and 2, with 5,000 simulator transitions at each evaluation. This smoke validates the native path. Formal GPU measurements remain pending and outside the fixed-task score gate. [Dataset manifest](reset_benchmarks/receipts/datasets/puzzle-4x5-play-v0.integrity.json) · [DQC CPU smoke receipt](reset_benchmarks/receipts/dqc-cpu-smoke/timing_receipt.json)

The repeat runner passed dry-run checks on both GPU workers against their completed FQL seed-0 receipts. Each plan contained two training runs and three replays. The runner keeps the accepted seed-0 flags and runtime bound to seeds 1 and 2 on the same worker. The paired replay uses each checkpoint's original policy with the common 50-reset schedule.

The separate publication review covers six arms once their seed-0 receipts complete. Exact fixed-task references are Cube Single MAC 100 ± 0%, Puzzle task-4 FQL 16 ± 5% on the last-three average, and Puzzle task-4 MAC 0 ± 0%. Cube Single QC-FQL and the standard-reward Scene and Puzzle QC-FQL arms have no exact released comparator. These three arms establish the matched evaluation scope, with the published sparse QC-FQL recipes retained in parallel for Scene and Puzzle. Record each review against the selected seed-0 receipt digest before dispatching its repeats.

On 2026-12-05 at 10:30 CST, both seed-0 worker queues and their repeat dispatchers were live. Each GPU had one active trainer. The latest complete 300k evaluations were Scene FQL 36/50 on the 4090 D and Cube Double QC-FQL 6/50 on the 5090. The repeat dispatchers wait for the respective seed-0 queue to finish, then revalidate the numeric floors and exact run settings before launching seeds 1 and 2. Arms with no numeric floor await comparison against their documented reference scope.

At 400k, Scene FQL reached 43/50 and Cube Double QC-FQL reached 7/50. The released QC-FQL Cube Double task-2 curve averages 11.90% at 300k and 25.51% at 400k across paper seeds. Table 4 specifies the deployed QC-FQL `alpha=300` for Cube Double. The 1M outcome is the alignment criterion. [QC paper and hyperparameters](https://arxiv.org/html/2507.07969v3) · [Released individual task curves](https://github.com/ColinQiyangLi/qc/blob/48283b4f662bd1c127ec9fa80647b49759f10653/plot_data/ogbench-individual.pkl)

At 10:47 CST, the 5090 had passed the native MAC smoke and advanced the formal Cube Double MAC seed-0 run past 21k. The 4090 D passed the Cube Single QC-FQL smoke and advanced its formal seed-0 run past 8k. GPU process checks showed one trainer on each worker. Both repeat dispatchers were still waiting on their original seed-0 queues.

At 10:54 CST, Cube Double MAC completed its first native evaluation with 3/15 successes at 100k. Cube Single QC-FQL reached 50/50 at 200k and 46/50 at 400k. Both trainers were still live on their assigned GPUs. The archive now also includes the official training CSVs for the four completed 1M runs, with finite logged losses verified through the final step. The full timing audit distinguishes missing training receipts from missing same-GPU replays.

At 11:06 CST, Cube Single QC-FQL completed at 49/50 and the 4090 D advanced the seed-0 queue to Cube Single MAC. Cube Double MAC remained live on the 5090 and had logged 3/15 at 200k. The Cube Single QC-FQL publication-scope review is bound to the exact seed-0 receipt digest. A dry run on the assigned worker verified the two additional seeds and three replays. The first dry run exposed that the repeat CLI discarded supplied review reasons. The parser fix retains those reasons and rejects a manual override for a numeric-floor arm. [Cube Single QC-FQL review](reset_benchmarks/receipts/stage2-reviews/cube-single-qc-fql-s0.json)

A recheck on the two producing workers verified the actual checkpoint and flag bytes against the SHA-256 values in all five completed 1M receipts, along with their native training losses through 1M. The live Cube Double MAC run logged 4/15 at 300k. For both MAC jobs, all 16 recorded loss fields were finite through the latest logged training row.

At 11:10 CST, the RTX 4090 D's dispatcher for reviewed arms was waiting on the numeric repeat queue. The dispatcher read the approved Cube Single QC-FQL receipt on its producing worker and validated two additional seeds and three paired replays in a dry run. The approved arm will run serially after the numeric queue. The Cube Single MAC and Cube Double MAC seed-0 jobs each still held their respective GPU.

The full gate audit checks training coverage, published score floors, paired replays, and the receipt hash for each recorded scope review. It validated the existing Cube Single QC-FQL review. The five verified training receipts still await paired replay, and 37 formal training receipts remain pending.

At 11:17 CST, the native MAC seed-0 evaluators recorded 11/15 for Cube Single at 100k on the RTX 4090 D and 5/15 for Cube Double at 400k on the RTX 5090. Their evaluation wall times were 3.77s for 1,823 transitions and 9.38s for 6,289 transitions, respectively. Both runs were still training, with exactly one GPU process per worker. The gate uses the final 1M results.

Both DQC workers passed a read-only launch preflight. Each has the clean released revision, the installed train and validation shards, and a runner resolving the same 1M update and 50 episodes per task recipe. The DQC timing archive validator passed on the existing native CPU smoke and rejected a mismatch between task timing and the native evaluation CSV.

Before the first formal paired replay, the runner was updated to wait for the last submitted policy draw at the end of the wall measurement. This captures pending QC draws when its native evaluator uses a queued action. Archive validation now checks the planned 50 resets, warmup, GPU and runtime identity, and the per-episode and latency records. A timing mock verified that the last draw completes before the clock stops. Both workers received matching runner bytes and passed dry-run checks against their completed FQL checkpoints.

On the Mac CPU, the official FQL, QC-FQL, and MAC trainers each completed two updates on Cube Single task 2. Each two-pass replay loaded its saved checkpoint, evaluated 50 episodes per pass, and recorded 10,000 simulator transitions and 10,000 timed policy draws. All 50 start-state and target fingerprints matched across the three native implementations. The archived checks bind each replay to the checkpoint and resolved flags by SHA-256. The CPU runs validate the replay procedure. Formal score and speed comparisons use the 1M checkpoints on their assigned GPUs. [CPU smoke evidence](reset_benchmarks/receipts/paired-cpu-smoke/)

At 11:25 CST, Cube Double MAC completed its 500k native evaluation at 4/15 in 10.17s over 6,641 transitions. Cube Single MAC had logged 180k updates. Both seed-0 trainers remained active with one GPU process per worker.

At 11:26 CST, Cube Single MAC reached 15/15 at 200k in 1.78s over 1,090 transitions. A live audit checked the resolved settings for both MAC runs, the identical runtime versions, and finite values in all 16 loss fields through the latest logged updates. The native CSVs agreed with the recorded evaluation counts and steps.

For Cube Double task 2, the published four-seed MAC curve averages approximately 17% at its 400k point and 45% at 600k. The reproduction uses the stated 1M gate of 6/15. A local check with the pinned MAC and OGBench loader confirmed that using the verified shard through the cache or supplying its path explicitly produced identical compact training and validation arrays and identical normalization statistics. The cache contained 1,001,000 training rows and 100,100 validation rows, including the compact trajectory end markers. [MAC Figure 6](https://proceedings.iclr.cc/paper_files/paper/2026/file/1056d17e239b7f82fbfe47170cced506-Paper-Conference.pdf#page=23)

On the 5090, both queued Puzzle 3×3 shards again matched the pinned SHA-256 values. The sparse QC-FQL command resolved to task 4, horizon 5, `alpha=300`, 1M offline updates, zero online updates, and 50 evaluation episodes. For that task, the released curve gives 75.319% with a lower bootstrap bound of 26.5% at 1.0M. The paper table gives 75% with a lower bound of 25% at its offline boundary. The reproduction gate uses the released curve's lower bound at the exact 1M checkpoint, requiring at least 14 successes in 50 episodes. The plot release does not identify which native evaluation row was used for that boundary. [Released task curve](https://github.com/ColinQiyangLi/qc/blob/48283b4f662bd1c127ec9fa80647b49759f10653/plot_data/ogbench-individual.pkl) · [QC paper tables 4 and 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/50348e8f9aef984abe0ea1ec2a326f78-Paper-Conference.pdf#page=30)

At 11:33 CST, the Cube Double MAC 600k evaluation recorded 5/15 in 10.31s over 6,788 transitions. Cube Single MAC had logged 270k. Both trainers and their assigned queues were still active.

At 11:41 CST, Cube Double MAC had reached 720k. Its 700k evaluation recorded 8/15 in 8.07s over 5,235 transitions. Cube Single MAC had reached 350k and recorded 15/15 at 300k in 1.79s over 1,087 transitions. Each machine still had one active GPU trainer and its serial dispatchers. Both alignment decisions use the 1M checkpoints.

</details>
