# WM-QF3 experiment log

## Phase 5 Summary Table

The protocol uses official OGBench full goal features and pure geometric relabeling, H=4, batch size 256, ten Euler steps and the frozen 50-episode evaluator. Hybrid uses the same resln world model, observation normalization and η=0.65 across tasks.

### Unified ICML main table

Each cell reports final successes across seeds 0, 1 and 2 (150 episodes). A dash indicates that the arm lacks three qualifying seeds.

| Task | Updates per seed | FQL | Clipped QF3 | MAC-RS-16 | WM4-nogate | Hybrid WM-QF3 (resln, η=0.65) |
| --- | --- | --- | --- | --- | --- | --- |
| scene-play-v0 | 300,000 | 34/150 (22.7%) | 64/150 (42.7%) | — | — | 50/150 (33.3%) |
| antmaze-medium-navigate-v0 | 500,000 | 28/150 (18.7%) | 35/150 (23.3%) | — | 28/150 (18.7%) | 28/150 (18.7%) |
| cube-single-play-v0 | 150,000 | 102/150 (68.0%) | 123/150 (82.0%) | 125/150 (83.3%) | 140/150 (93.3%) | 127/150 (84.7%) |
| pointmaze-medium-navigate-v0 | 150,000 | 125/150 (83.3%) | 127/150 (84.7%) | 101/150 (67.3%) | 129/150 (86.0%) | 133/150 (88.7%) |
| pointmaze-large-navigate-v0 | 150,000 | 88/150 (58.7%) | 97/150 (64.7%) | — | 106/150 (70.7%) | 114/150 (76.0%) |
| puzzle-3x3-play-v0 | 300,000 | 12/150 (8.0%) | 54/150 (36.0%) | — | — | 20/150 (13.3%) |

### Seed-matched results and paired deltas

Deltas subtract the reference from Hybrid WM-QF3 at the same seed and budget. Scene FQL and Clipped QF3 reuse their RTX 4090 D seed-0 archive with the new RTX 5090 results. For PointMaze Medium, Phase 2 FQL and Clipped QF3 ran on RTX 5090. Hybrid, WM4-nogate and MAC-RS-16 ran on RTX 4090 D. The Cube MAC-RS-16 reference also ran on RTX 4090 D. Training and evaluation timings across GPU models are hardware-dependent.

| Task, three-seed pairs | Δ vs FQL | Δ vs Clipped QF3 | Δ vs WM4-nogate |
| --- | --- | --- | --- |
| scene-play-v0 | +16/150 (+10.7 pp) | -14/150 (-9.3 pp) | — |
| antmaze-medium-navigate-v0 | +0/150 (+0.0 pp) | -7/150 (-4.7 pp) | +0/150 (+0.0 pp) |
| cube-single-play-v0 | +25/150 (+16.7 pp) | +4/150 (+2.7 pp) | -13/150 (-8.7 pp) |
| pointmaze-medium-navigate-v0 | +8/150 (+5.3 pp) | +6/150 (+4.0 pp) | +4/150 (+2.7 pp) |
| pointmaze-large-navigate-v0 | +26/150 (+17.3 pp) | +17/150 (+11.3 pp) | +8/150 (+5.3 pp) |
| puzzle-3x3-play-v0 | +8/150 (+5.3 pp) | -34/150 (-22.7 pp) | — |

| Task | Seed | FQL | Clipped QF3 | MAC-RS-16 | WM4-nogate | Hybrid WM-QF3 (resln, η=0.65) | Δ vs FQL | Δ vs Clipped QF3 | Δ vs WM4-nogate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scene-play-v0 | 0 | [11/50](results/phase4/scene-play-v0/P4-SC-FQL4-300k-s0.json) · 4090-edge-04 | [19/50](results/phase4/scene-play-v0/P4-SC-QF34-300k-s0.json) · 4090-edge-04 | — | [11/50](results/phase4/scene-play-v0/P4-SC-WM4-nogate-300k-s0.json) · 4090-edge-04 | [18/50](results/phase5/scene-play-v0/P5-SC-HYB4-s0.json) · 5090-edge-11 | +7/50 (+14.0 pp) | -1/50 (-2.0 pp) | +7/50 (+14.0 pp) |
| scene-play-v0 | 1 | [12/50](results/phase5/scene-play-v0/P5-SC-FQL4-s1.json) · 5090-edge-11 | [22/50](results/phase5/scene-play-v0/P5-SC-QF34-s1.json) · 5090-edge-11 | — | — | [11/50](results/phase5/scene-play-v0/P5-SC-HYB4-s1.json) · 5090-edge-11 | -1/50 (-2.0 pp) | -11/50 (-22.0 pp) | — |
| scene-play-v0 | 2 | [11/50](results/phase5/scene-play-v0/P5-SC-FQL4-s2.json) · 5090-edge-11 | [23/50](results/phase5/scene-play-v0/P5-SC-QF34-s2.json) · 5090-edge-11 | — | — | [21/50](results/phase5/scene-play-v0/P5-SC-HYB4-s2.json) · 5090-edge-11 | +10/50 (+20.0 pp) | -2/50 (-4.0 pp) | — |
| antmaze-medium-navigate-v0 | 0 | [7/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-FQL4-500k-s0.json) · 5090-edge-11 | [11/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-QF34-500k-s0.json) · 5090-edge-11 | — | [13/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s0.json) · 5090-edge-11 | [7/50](results/phase5/antmaze-medium-navigate-v0/P5-AM-HYB4-s0.json) · 5090-edge-11 | +0/50 (+0.0 pp) | -4/50 (-8.0 pp) | -6/50 (-12.0 pp) |
| antmaze-medium-navigate-v0 | 1 | [11/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-FQL4-500k-s1.json) · 5090-edge-11 | [15/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-QF34-500k-s1.json) · 5090-edge-11 | — | [10/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s1.json) · 5090-edge-11 | [8/50](results/phase5/antmaze-medium-navigate-v0/P5-AM-HYB4-s1.json) · 5090-edge-11 | -3/50 (-6.0 pp) | -7/50 (-14.0 pp) | -2/50 (-4.0 pp) |
| antmaze-medium-navigate-v0 | 2 | [10/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-FQL4-500k-s2.json) · 5090-edge-11 | [9/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-QF34-500k-s2.json) · 5090-edge-11 | — | [5/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s2.json) · 5090-edge-11 | [13/50](results/phase5/antmaze-medium-navigate-v0/P5-AM-HYB4-s2.json) · 5090-edge-11 | +3/50 (+6.0 pp) | +4/50 (+8.0 pp) | +8/50 (+16.0 pp) |
| cube-single-play-v0 | 0 | [30/50](results/offline/cube-single-play-v0/E01-chunk-s0.json) · 5090-edge-11 | [38/50](results/phase2/A/A-QF3-4-s0.json) · 5090-edge-11 | [46/50](results/phase4/cube-single-play-v0/P4-C-MACRS16-s0.json) · 4090-edge-04 | [46/50](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s0.json) · 5090-edge-11 | [37/50](results/phase5/cube-single-play-v0/P5-C-HYB4-s0.json) · 5090-edge-11 | +7/50 (+14.0 pp) | -1/50 (-2.0 pp) | -9/50 (-18.0 pp) |
| cube-single-play-v0 | 1 | [37/50](results/offline/cube-single-play-v0/E01-chunk-s1.json) · 5090-edge-11 | [41/50](results/phase3/cube-single-play-v0/P3-C-QF34-s1.json) · 5090-edge-11 | [42/50](results/phase4/cube-single-play-v0/P4-C-MACRS16-s1.json) · 4090-edge-04 | [47/50](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s1.json) · 5090-edge-11 | [47/50](results/phase5/cube-single-play-v0/P5-C-HYB4-s1.json) · 5090-edge-11 | +10/50 (+20.0 pp) | +6/50 (+12.0 pp) | +0/50 (+0.0 pp) |
| cube-single-play-v0 | 2 | [35/50](results/offline/cube-single-play-v0/E01-chunk-s2.json) · 5090-edge-11 | [44/50](results/phase3/cube-single-play-v0/P3-C-QF34-s2.json) · 5090-edge-11 | [37/50](results/phase4/cube-single-play-v0/P4-C-MACRS16-s2.json) · 4090-edge-04 | [47/50](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s2.json) · 5090-edge-11 | [43/50](results/phase5/cube-single-play-v0/P5-C-HYB4-s2.json) · 5090-edge-11 | +8/50 (+16.0 pp) | -1/50 (-2.0 pp) | -4/50 (-8.0 pp) |
| pointmaze-medium-navigate-v0 | 0 | [40/50](results/phase2/C/P2-P-FQL4-s0.json) · 5090-edge-11 | [46/50](results/phase2/C/P2-P-QF34-s0.json) · 5090-edge-11 | [40/50](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s0.json) · 4090-edge-04 | [38/50](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s0.json) · 4090-edge-04 | [47/50](results/phase5/pointmaze-medium-navigate-v0/P5-PM-HYB4-s0.json) · 4090-edge-04 | +7/50 (+14.0 pp) | +1/50 (+2.0 pp) | +9/50 (+18.0 pp) |
| pointmaze-medium-navigate-v0 | 1 | [45/50](results/phase2/C/P2-P-FQL4-s1.json) · 5090-edge-11 | [38/50](results/phase2/C/P2-P-QF34-s1.json) · 5090-edge-11 | [31/50](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s1.json) · 4090-edge-04 | [50/50](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s1.json) · 4090-edge-04 | [45/50](results/phase5/pointmaze-medium-navigate-v0/P5-PM-HYB4-s1.json) · 4090-edge-04 | +0/50 (+0.0 pp) | +7/50 (+14.0 pp) | -5/50 (-10.0 pp) |
| pointmaze-medium-navigate-v0 | 2 | [40/50](results/phase2/C/P2-P-FQL4-s2.json) · 5090-edge-11 | [43/50](results/phase2/C/P2-P-QF34-s2.json) · 5090-edge-11 | [30/50](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s2.json) · 4090-edge-04 | [41/50](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s2.json) · 4090-edge-04 | [41/50](results/phase5/pointmaze-medium-navigate-v0/P5-PM-HYB4-s2.json) · 4090-edge-04 | +1/50 (+2.0 pp) | -2/50 (-4.0 pp) | +0/50 (+0.0 pp) |
| pointmaze-large-navigate-v0 | 0 | [39/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s0.json) · 4090-edge-04 | [32/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s0.json) · 4090-edge-04 | — | [37/50](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s0.json) · 4090-edge-04 | [39/50](results/phase5/pointmaze-large-navigate-v0/P5-PL-HYB4-s0.json) · 4090-edge-04 | +0/50 (+0.0 pp) | +7/50 (+14.0 pp) | +2/50 (+4.0 pp) |
| pointmaze-large-navigate-v0 | 1 | [24/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s1.json) · 4090-edge-04 | [31/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s1.json) · 4090-edge-04 | — | [32/50](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s1.json) · 4090-edge-04 | [36/50](results/phase5/pointmaze-large-navigate-v0/P5-PL-HYB4-s1.json) · 4090-edge-04 | +12/50 (+24.0 pp) | +5/50 (+10.0 pp) | +4/50 (+8.0 pp) |
| pointmaze-large-navigate-v0 | 2 | [25/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s2.json) · 4090-edge-04 | [34/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s2.json) · 4090-edge-04 | — | [37/50](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s2.json) · 4090-edge-04 | [39/50](results/phase5/pointmaze-large-navigate-v0/P5-PL-HYB4-s2.json) · 4090-edge-04 | +14/50 (+28.0 pp) | +5/50 (+10.0 pp) | +2/50 (+4.0 pp) |
| puzzle-3x3-play-v0 | 0 | [3/50](results/phase5/puzzle-3x3-play-v0/P5-PZ-FQL4-s0.json) · 4090-edge-04 | [22/50](results/phase5/puzzle-3x3-play-v0/P5-PZ-QF34-s0.json) · 4090-edge-04 | — | — | [5/50](results/phase5/puzzle-3x3-play-v0/P5-PZ-HYB4-s0.json) · 4090-edge-04 | +2/50 (+4.0 pp) | -17/50 (-34.0 pp) | — |
| puzzle-3x3-play-v0 | 1 | [4/50](results/phase5/puzzle-3x3-play-v0/P5-PZ-FQL4-s1.json) · 4090-edge-04 | [19/50](results/phase5/puzzle-3x3-play-v0/P5-PZ-QF34-s1.json) · 4090-edge-04 | — | — | [10/50](results/phase5/puzzle-3x3-play-v0/P5-PZ-HYB4-s1.json) · 4090-edge-04 | +6/50 (+12.0 pp) | -9/50 (-18.0 pp) | — |
| puzzle-3x3-play-v0 | 2 | [5/50](results/phase5/puzzle-3x3-play-v0/P5-PZ-FQL4-s2.json) · 4090-edge-04 | [13/50](results/phase5/puzzle-3x3-play-v0/P5-PZ-QF34-s2.json) · 4090-edge-04 | — | — | [5/50](results/phase5/puzzle-3x3-play-v0/P5-PZ-HYB4-s2.json) · 4090-edge-04 | +0/50 (+0.0 pp) | -8/50 (-16.0 pp) | — |

### Diagnostic regime table

For each listed task, metrics are medians across the shown seeds at the final update. Standardized H-step state MSE is dimensionless and uses the training-split observation standard deviation. Effective WM/CFM measures the weighted WM component against the weighted CFM gradient. Per-checkpoint diagnostics are preserved in the run traces.

| Task | Seeds | Standardized H-step MSE | Ensemble cosine p50 | Mean Hybrid Weight w | Effective WM/CFM | Paired Δ vs QF3 |
| --- | --- | --- | --- | --- | --- | --- |
| scene-play-v0 | 0, 1, 2 | 0.0091857 | 0.63136 | 0.24959 | 0.27896 | -14/150 (-9.3 pp) |
| antmaze-medium-navigate-v0 | 0, 1, 2 | 0.056233 | 0.58692 | 0.096795 | 0.040038 | -7/150 (-4.7 pp) |
| cube-single-play-v0 | 0, 1, 2 | 0.0024983 | 0.6933 | 0.30722 | 0.84081 | +4/150 (+2.7 pp) |
| pointmaze-medium-navigate-v0 | 0, 1, 2 | 7.8181e-06 | 0.98829 | 0.94387 | 0.011812 | +6/150 (+4.0 pp) |
| pointmaze-large-navigate-v0 | 0, 1, 2 | 5.4866e-06 | 0.97293 | 0.88966 | 0.021796 | +17/150 (+11.3 pp) |
| puzzle-3x3-play-v0 | 0, 1, 2 | 0.015138 | 0.92546 | 0.60304 | 1.0974 | -34/150 (-22.7 pp) |

#### Final hybrid diagnostics by seed

| Task | Seed | Run | Standardized H-step MSE | Ensemble cosine p50 | Mean Hybrid Weight w | Effective WM/CFM | Raw WM RMS | Raw QF3 RMS | Effective hybrid/CFM | Paired Δ vs QF3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scene-play-v0 | 0 | [P5-SC-HYB4-s0](results/phase5/scene-play-v0/P5-SC-HYB4-s0.json) | 0.0091857 | 0.63136 | 0.24415 | 0.27896 | 0.19529 | 0.047747 | 0.82675 | -1/50 (-2.0 pp) |
| scene-play-v0 | 1 | [P5-SC-HYB4-s1](results/phase5/scene-play-v0/P5-SC-HYB4-s1.json) | 0.010445 | 0.65102 | 0.24959 | 0.39837 | 0.085687 | 0.030989 | 0.6069 | -11/50 (-22.0 pp) |
| scene-play-v0 | 2 | [P5-SC-HYB4-s2](results/phase5/scene-play-v0/P5-SC-HYB4-s2.json) | 0.0083454 | 0.56861 | 0.24996 | 0.16629 | 0.036925 | 0.041789 | 0.34473 | -2/50 (-4.0 pp) |
| antmaze-medium-navigate-v0 | 0 | [P5-AM-HYB4-s0](results/phase5/antmaze-medium-navigate-v0/P5-AM-HYB4-s0.json) | 0.055239 | 0.59332 | 0.10853 | 0.033184 | 0.012577 | 0.0067068 | 0.17502 | -4/50 (-8.0 pp) |
| antmaze-medium-navigate-v0 | 1 | [P5-AM-HYB4-s1](results/phase5/antmaze-medium-navigate-v0/P5-AM-HYB4-s1.json) | 0.058119 | 0.58692 | 0.096795 | 0.052232 | 0.011656 | 0.0067538 | 0.26843 | -7/50 (-14.0 pp) |
| antmaze-medium-navigate-v0 | 2 | [P5-AM-HYB4-s2](results/phase5/antmaze-medium-navigate-v0/P5-AM-HYB4-s2.json) | 0.056233 | 0.56334 | 0.078195 | 0.040038 | 0.011098 | 0.007483 | 0.17895 | +4/50 (+8.0 pp) |
| cube-single-play-v0 | 0 | [P5-C-HYB4-s0](results/phase5/cube-single-play-v0/P5-C-HYB4-s0.json) | 0.0019284 | 0.6933 | 0.30722 | 1.2973 | 0.050119 | 0.027372 | 1.4411 | -1/50 (-2.0 pp) |
| cube-single-play-v0 | 1 | [P5-C-HYB4-s1](results/phase5/cube-single-play-v0/P5-C-HYB4-s1.json) | 0.0030138 | 0.71022 | 0.34242 | 0.41596 | 0.093772 | 0.022948 | 0.60062 | +6/50 (+12.0 pp) |
| cube-single-play-v0 | 2 | [P5-C-HYB4-s2](results/phase5/cube-single-play-v0/P5-C-HYB4-s2.json) | 0.0024983 | 0.62938 | 0.21761 | 0.84081 | 0.060066 | 0.02215 | 0.94159 | -1/50 (-2.0 pp) |
| pointmaze-medium-navigate-v0 | 0 | [P5-PM-HYB4-s0](results/phase5/pointmaze-medium-navigate-v0/P5-PM-HYB4-s0.json) | 7.8181e-06 | 0.98658 | 0.93894 | 0.011812 | 0.089363 | 0.012839 | 0.02902 | +1/50 (+2.0 pp) |
| pointmaze-medium-navigate-v0 | 1 | [P5-PM-HYB4-s1](results/phase5/pointmaze-medium-navigate-v0/P5-PM-HYB4-s1.json) | 1.0784e-05 | 0.98829 | 0.94387 | 0.11832 | 0.10628 | 0.013588 | 0.1196 | +7/50 (+14.0 pp) |
| pointmaze-medium-navigate-v0 | 2 | [P5-PM-HYB4-s2](results/phase5/pointmaze-medium-navigate-v0/P5-PM-HYB4-s2.json) | 6.6876e-06 | 0.99029 | 0.95054 | 0.010422 | 0.11883 | 0.014153 | 0.012074 | -2/50 (-4.0 pp) |
| pointmaze-large-navigate-v0 | 0 | [P5-PL-HYB4-s0](results/phase5/pointmaze-large-navigate-v0/P5-PL-HYB4-s0.json) | 5.4866e-06 | 0.98091 | 0.90667 | 0.021796 | 0.042692 | 0.0092006 | 0.026897 | +7/50 (+14.0 pp) |
| pointmaze-large-navigate-v0 | 1 | [P5-PL-HYB4-s1](results/phase5/pointmaze-large-navigate-v0/P5-PL-HYB4-s1.json) | 7.6044e-06 | 0.97293 | 0.881 | 0.098025 | 0.0087344 | 0.0098494 | 0.10108 | +5/50 (+10.0 pp) |
| pointmaze-large-navigate-v0 | 2 | [P5-PL-HYB4-s2](results/phase5/pointmaze-large-navigate-v0/P5-PL-HYB4-s2.json) | 3.8605e-06 | 0.97056 | 0.88966 | 0.016737 | 0.047626 | 0.0094039 | 0.021128 | +5/50 (+10.0 pp) |
| puzzle-3x3-play-v0 | 0 | [P5-PZ-HYB4-s0](results/phase5/puzzle-3x3-play-v0/P5-PZ-HYB4-s0.json) | 0.015498 | 0.93498 | 0.60304 | 0.4566 | 0.25596 | 0.11006 | 1.0289 | -17/50 (-34.0 pp) |
| puzzle-3x3-play-v0 | 1 | [P5-PZ-HYB4-s1](results/phase5/puzzle-3x3-play-v0/P5-PZ-HYB4-s1.json) | 0.015138 | 0.92546 | 0.65866 | 1.1124 | 0.29308 | 0.063406 | 1.2997 | -9/50 (-18.0 pp) |
| puzzle-3x3-play-v0 | 2 | [P5-PZ-HYB4-s2](results/phase5/puzzle-3x3-play-v0/P5-PZ-HYB4-s2.json) | 0.011267 | 0.88182 | 0.55706 | 1.0974 | 0.10649 | 0.061483 | 1.1504 | -8/50 (-16.0 pp) |

#### AntMaze Medium seed 2 late-training check

| Arm | Peak checkpoint | Peak before 500k | Final at 500k | Final minus earlier peak |
| --- | --- | --- | --- | --- |
| [WM4-nogate](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s2.json) | 200,000 | 15/50 | 5/50 | -10/50 |
| [Hybrid WM-QF3 (resln, η=0.65)](results/phase5/antmaze-medium-navigate-v0/P5-AM-HYB4-s2.json) | 400,000 | 15/50 | 13/50 | -2/50 |

### Execution and benchmark screens

| Group | Task | Host | Recorded status | Decision |
| --- | --- | --- | --- | --- |
| A1 | scene-play-v0 | 5090-edge-11 | complete | All planned runs and JSONL receipts were verified. |
| A2 | antmaze-medium-navigate-v0 | 5090-edge-11 | complete | All planned runs and JSONL receipts were verified. |
| A3 | cube-single-play-v0 | 5090-edge-11 | complete | All planned runs and JSONL receipts were verified. |
| B1 | pointmaze-medium-navigate-v0, pointmaze-large-navigate-v0 | 4090-edge-04 | complete | All planned runs and JSONL receipts were verified. |
| B2 | puzzle-3x3-play-v0 | 4090-edge-04 | complete | All planned runs and JSONL receipts were verified. |
| B3 | pointmaze-giant-navigate-v0 | 4090-edge-04 | not-triggered | B1 and all selected B2 work ended at or after 180 minutes. |

[Queue decisions and elapsed times](results/phase5/queue-status.json)

Puzzle seeds 1 and 2 are conditional on a seed-0 score of at least 10/50 from Clipped QF3 or Hybrid and a Queue B elapsed time under 180 minutes. Giant is a seed-0 screen conditional on B1 and B2 finishing within 180 minutes.

| Seed-0 screen | Updates | FQL | Clipped QF3 | Hybrid WM-QF3 (resln, η=0.65) |
| --- | --- | --- | --- | --- |
| puzzle-3x3-play-v0 | 300,000 | [3/50](results/phase5/puzzle-3x3-play-v0/P5-PZ-FQL4-s0.json) · 4090-edge-04 | [22/50](results/phase5/puzzle-3x3-play-v0/P5-PZ-QF34-s0.json) · 4090-edge-04 | [5/50](results/phase5/puzzle-3x3-play-v0/P5-PZ-HYB4-s0.json) · 4090-edge-04 |

#### Preflight and official dataset receipts

| Evidence | Status | Wall seconds | Detail |
| --- | --- | --- | --- |
| [Scene 2,000-update smoke](results/phase5/preflight/scene-2000.json) | OK | 52.561 | — |
| [Inference parity](results/phase5/preflight/inference-parity.json) | OK | 24.524 | — |
| [scene-play-v0](results/phase5/datasets/scene-play-v0.json) | ready | 0.585 | — |
| [puzzle-3x3-play-v0](results/phase5/datasets/puzzle-3x3-play-v0.json) | ready | 171.892 | — |
| [pointmaze-giant-navigate-v0](results/phase5/datasets/pointmaze-giant-navigate-v0.json) | ready | 188.773 | — |

### Phase 5 run records

| Group | Task | Seed | JSON run record | Status | Host | GPU | Git | Updates | Final | Best | Final eval seconds | Run wall seconds | Trace |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A2 | antmaze-medium-navigate-v0 | 0 | [P5-AM-HYB4-s0](results/phase5/antmaze-medium-navigate-v0/P5-AM-HYB4-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | f6ec6aa | 500000 | 7/50 | 14/50 | 11.442 | 1774.709 | [JSONL](results/phase5/antmaze-medium-navigate-v0/P5-AM-HYB4-s0.jsonl) |
| A2 | antmaze-medium-navigate-v0 | 1 | [P5-AM-HYB4-s1](results/phase5/antmaze-medium-navigate-v0/P5-AM-HYB4-s1.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | f6ec6aa | 500000 | 8/50 | 18/50 | 11.177 | 1772.803 | [JSONL](results/phase5/antmaze-medium-navigate-v0/P5-AM-HYB4-s1.jsonl) |
| A2 | antmaze-medium-navigate-v0 | 2 | [P5-AM-HYB4-s2](results/phase5/antmaze-medium-navigate-v0/P5-AM-HYB4-s2.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | f6ec6aa | 500000 | 13/50 | 15/50 | 10.632 | 1771.889 | [JSONL](results/phase5/antmaze-medium-navigate-v0/P5-AM-HYB4-s2.jsonl) |
| A3 | cube-single-play-v0 | 0 | [P5-C-HYB4-s0](results/phase5/cube-single-play-v0/P5-C-HYB4-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | f6ec6aa | 150000 | 37/50 | 42/50 | 7.037 | 548.493 | [JSONL](results/phase5/cube-single-play-v0/P5-C-HYB4-s0.jsonl) |
| A3 | cube-single-play-v0 | 1 | [P5-C-HYB4-s1](results/phase5/cube-single-play-v0/P5-C-HYB4-s1.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | f6ec6aa | 150000 | 47/50 | 47/50 | 5.942 | 546.675 | [JSONL](results/phase5/cube-single-play-v0/P5-C-HYB4-s1.jsonl) |
| A3 | cube-single-play-v0 | 2 | [P5-C-HYB4-s2](results/phase5/cube-single-play-v0/P5-C-HYB4-s2.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | f6ec6aa | 150000 | 43/50 | 49/50 | 6.111 | 548.704 | [JSONL](results/phase5/cube-single-play-v0/P5-C-HYB4-s2.jsonl) |
| B1 | pointmaze-large-navigate-v0 | 0 | [P5-PL-HYB4-s0](results/phase5/pointmaze-large-navigate-v0/P5-PL-HYB4-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 150000 | 39/50 | 40/50 | 5.401 | 546.304 | [JSONL](results/phase5/pointmaze-large-navigate-v0/P5-PL-HYB4-s0.jsonl) |
| B1 | pointmaze-large-navigate-v0 | 1 | [P5-PL-HYB4-s1](results/phase5/pointmaze-large-navigate-v0/P5-PL-HYB4-s1.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 150000 | 36/50 | 36/50 | 5.511 | 547.142 | [JSONL](results/phase5/pointmaze-large-navigate-v0/P5-PL-HYB4-s1.jsonl) |
| B1 | pointmaze-large-navigate-v0 | 2 | [P5-PL-HYB4-s2](results/phase5/pointmaze-large-navigate-v0/P5-PL-HYB4-s2.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 150000 | 39/50 | 39/50 | 5.338 | 546.742 | [JSONL](results/phase5/pointmaze-large-navigate-v0/P5-PL-HYB4-s2.jsonl) |
| B1 | pointmaze-medium-navigate-v0 | 0 | [P5-PM-HYB4-s0](results/phase5/pointmaze-medium-navigate-v0/P5-PM-HYB4-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 150000 | 47/50 | 49/50 | 4.337 | 540.414 | [JSONL](results/phase5/pointmaze-medium-navigate-v0/P5-PM-HYB4-s0.jsonl) |
| B1 | pointmaze-medium-navigate-v0 | 1 | [P5-PM-HYB4-s1](results/phase5/pointmaze-medium-navigate-v0/P5-PM-HYB4-s1.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 150000 | 45/50 | 45/50 | 4.486 | 542.909 | [JSONL](results/phase5/pointmaze-medium-navigate-v0/P5-PM-HYB4-s1.jsonl) |
| B1 | pointmaze-medium-navigate-v0 | 2 | [P5-PM-HYB4-s2](results/phase5/pointmaze-medium-navigate-v0/P5-PM-HYB4-s2.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 150000 | 41/50 | 45/50 | 4.533 | 543.514 | [JSONL](results/phase5/pointmaze-medium-navigate-v0/P5-PM-HYB4-s2.jsonl) |
| B2 | puzzle-3x3-play-v0 | 0 | [P5-PZ-FQL4-s0](results/phase5/puzzle-3x3-play-v0/P5-PZ-FQL4-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 300000 | 3/50 | 3/50 | 24.400 | 628.149 | [JSONL](results/phase5/puzzle-3x3-play-v0/P5-PZ-FQL4-s0.jsonl) |
| B2 | puzzle-3x3-play-v0 | 1 | [P5-PZ-FQL4-s1](results/phase5/puzzle-3x3-play-v0/P5-PZ-FQL4-s1.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 300000 | 4/50 | 4/50 | 24.234 | 621.800 | [JSONL](results/phase5/puzzle-3x3-play-v0/P5-PZ-FQL4-s1.jsonl) |
| B2 | puzzle-3x3-play-v0 | 2 | [P5-PZ-FQL4-s2](results/phase5/puzzle-3x3-play-v0/P5-PZ-FQL4-s2.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 300000 | 5/50 | 5/50 | 24.077 | 623.962 | [JSONL](results/phase5/puzzle-3x3-play-v0/P5-PZ-FQL4-s2.jsonl) |
| B2 | puzzle-3x3-play-v0 | 0 | [P5-PZ-HYB4-s0](results/phase5/puzzle-3x3-play-v0/P5-PZ-HYB4-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 300000 | 5/50 | 5/50 | 25.049 | 1114.173 | [JSONL](results/phase5/puzzle-3x3-play-v0/P5-PZ-HYB4-s0.jsonl) |
| B2 | puzzle-3x3-play-v0 | 1 | [P5-PZ-HYB4-s1](results/phase5/puzzle-3x3-play-v0/P5-PZ-HYB4-s1.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 300000 | 10/50 | 10/50 | 22.719 | 1110.331 | [JSONL](results/phase5/puzzle-3x3-play-v0/P5-PZ-HYB4-s1.jsonl) |
| B2 | puzzle-3x3-play-v0 | 2 | [P5-PZ-HYB4-s2](results/phase5/puzzle-3x3-play-v0/P5-PZ-HYB4-s2.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 300000 | 5/50 | 5/50 | 24.859 | 1113.815 | [JSONL](results/phase5/puzzle-3x3-play-v0/P5-PZ-HYB4-s2.jsonl) |
| B2 | puzzle-3x3-play-v0 | 0 | [P5-PZ-QF34-s0](results/phase5/puzzle-3x3-play-v0/P5-PZ-QF34-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 300000 | 22/50 | 22/50 | 21.710 | 581.902 | [JSONL](results/phase5/puzzle-3x3-play-v0/P5-PZ-QF34-s0.jsonl) |
| B2 | puzzle-3x3-play-v0 | 1 | [P5-PZ-QF34-s1](results/phase5/puzzle-3x3-play-v0/P5-PZ-QF34-s1.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 300000 | 19/50 | 19/50 | 22.177 | 579.194 | [JSONL](results/phase5/puzzle-3x3-play-v0/P5-PZ-QF34-s1.jsonl) |
| B2 | puzzle-3x3-play-v0 | 2 | [P5-PZ-QF34-s2](results/phase5/puzzle-3x3-play-v0/P5-PZ-QF34-s2.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | f6ec6aa | 300000 | 13/50 | 16/50 | 22.514 | 581.373 | [JSONL](results/phase5/puzzle-3x3-play-v0/P5-PZ-QF34-s2.jsonl) |
| A1 | scene-play-v0 | 1 | [P5-SC-FQL4-s1](results/phase5/scene-play-v0/P5-SC-FQL4-s1.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | f6ec6aa | 300000 | 12/50 | 12/50 | 27.991 | 692.634 | [JSONL](results/phase5/scene-play-v0/P5-SC-FQL4-s1.jsonl) |
| A1 | scene-play-v0 | 2 | [P5-SC-FQL4-s2](results/phase5/scene-play-v0/P5-SC-FQL4-s2.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | f6ec6aa | 300000 | 11/50 | 11/50 | 28.872 | 696.964 | [JSONL](results/phase5/scene-play-v0/P5-SC-FQL4-s2.jsonl) |
| A1 | scene-play-v0 | 0 | [P5-SC-HYB4-s0](results/phase5/scene-play-v0/P5-SC-HYB4-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | f6ec6aa | 300000 | 18/50 | 18/50 | 30.915 | 1128.955 | [JSONL](results/phase5/scene-play-v0/P5-SC-HYB4-s0.jsonl) |
| A1 | scene-play-v0 | 1 | [P5-SC-HYB4-s1](results/phase5/scene-play-v0/P5-SC-HYB4-s1.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | f6ec6aa | 300000 | 11/50 | 17/50 | 32.658 | 1124.965 | [JSONL](results/phase5/scene-play-v0/P5-SC-HYB4-s1.jsonl) |
| A1 | scene-play-v0 | 2 | [P5-SC-HYB4-s2](results/phase5/scene-play-v0/P5-SC-HYB4-s2.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | f6ec6aa | 300000 | 21/50 | 21/50 | 29.458 | 1126.109 | [JSONL](results/phase5/scene-play-v0/P5-SC-HYB4-s2.jsonl) |
| A1 | scene-play-v0 | 1 | [P5-SC-QF34-s1](results/phase5/scene-play-v0/P5-SC-QF34-s1.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | f6ec6aa | 300000 | 22/50 | 22/50 | 27.329 | 639.390 | [JSONL](results/phase5/scene-play-v0/P5-SC-QF34-s1.jsonl) |
| A1 | scene-play-v0 | 2 | [P5-SC-QF34-s2](results/phase5/scene-play-v0/P5-SC-QF34-s2.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | f6ec6aa | 300000 | 23/50 | 23/50 | 27.905 | 640.375 | [JSONL](results/phase5/scene-play-v0/P5-SC-QF34-s2.jsonl) |

## Phase 4 Summary Table

17 core runs · 17 successful · 0 other recorded outcomes · 0 pending.

All scores use the frozen 50-episode evaluator. Phase 4 uses H=4, batch size 256, ten Euler steps, full OGBench goal features and geometric relabeling.

### Hard OGBench training screen, seed 0 and H=4

| Task | Host | Updates | FQL | Clipped QF3 | Direct-Chunk WM-QF3, gate off | Direct-Chunk WM-QF3, gate η = 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| antmaze-medium-navigate-v0 | 5090-edge-11 | 500,000 | [7/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-FQL4-500k-s0.json) | [11/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-QF34-500k-s0.json) | [13/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s0.json) | [12/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-gate-500k-s0.json) |
| cube-double-play-v0 | 5090-edge-11 | 500,000 | [0/50](results/phase4/cube-double-play-v0/P4-CD-FQL4-500k-s0.json) | [1/50](results/phase4/cube-double-play-v0/P4-CD-QF34-500k-s0.json) | [0/50](results/phase4/cube-double-play-v0/P4-CD-WM4-nogate-500k-s0.json) | [1/50](results/phase4/cube-double-play-v0/P4-CD-WM4-gate-500k-s0.json) |
| scene-play-v0 | 4090-edge-04 | 300,000 | [11/50](results/phase4/scene-play-v0/P4-SC-FQL4-300k-s0.json) | [19/50](results/phase4/scene-play-v0/P4-SC-QF34-300k-s0.json) | [11/50](results/phase4/scene-play-v0/P4-SC-WM4-nogate-300k-s0.json) | [15/50](results/phase4/scene-play-v0/P4-SC-WM4-gate-300k-s0.json) |

#### Held-out H-step state prediction error

Raw MSE uses the original observation coordinates. Standardized MSE is dimensionless and uses the offline training split standard deviation. The 100k columns align update counts. The Phase 3 references use the gate-on arm.

| Task | Phase 4 method | Phase 3 gate-on raw, 100k | Phase 4 raw, 100k | Phase 3 gate-on raw, 150k | Phase 4 final raw | Phase 4 final standardized |
| --- | --- | --- | --- | --- | --- | --- |
| antmaze-medium-navigate-v0 | Direct-Chunk WM-QF3, gate off | [0.14643](results/phase3/antmaze-medium-navigate-v0/P3-AM-WM4-s0.json) | 0.1277 | [0.10683](results/phase3/antmaze-medium-navigate-v0/P3-AM-WM4-s0.json) | 0.099069 | 0.070272 |
| antmaze-medium-navigate-v0 | Direct-Chunk WM-QF3, gate η = 0.5 | [0.14643](results/phase3/antmaze-medium-navigate-v0/P3-AM-WM4-s0.json) | 0.1277 | [0.10683](results/phase3/antmaze-medium-navigate-v0/P3-AM-WM4-s0.json) | 0.099069 | 0.070272 |
| cube-double-play-v0 | Direct-Chunk WM-QF3, gate off | [0.00038295](results/phase3/cube-double-play-v0/P3-CD-WM4-s0.json) | 0.00048521 | [0.00026719](results/phase3/cube-double-play-v0/P3-CD-WM4-s0.json) | 0.00070619 | 0.013743 |
| cube-double-play-v0 | Direct-Chunk WM-QF3, gate η = 0.5 | [0.00038295](results/phase3/cube-double-play-v0/P3-CD-WM4-s0.json) | 0.00048521 | [0.00026719](results/phase3/cube-double-play-v0/P3-CD-WM4-s0.json) | 0.00070619 | 0.013743 |
| scene-play-v0 | Direct-Chunk WM-QF3, gate off | — | 0.0010793 | — | 0.0010507 | 0.011575 |
| scene-play-v0 | Direct-Chunk WM-QF3, gate η = 0.5 | — | 0.0010793 | — | 0.0010507 | 0.011575 |

[Matched 5k-update AntMaze pilot](results/phase4/wm-obs-norm-smoke.json) on 5090-edge-11. Both standardized errors use the same training-split standard deviations and fixed hold-out batches.

| Training objective | Seed | Raw H-step MSE | Standardized H-step MSE |
| --- | --- | --- | --- |
| Unnormalized training | 0 | 0.3645 | 0.24382 |
| Observation-normalized training | 0 | 0.31251 | 0.15694 |

[Matched 5k-update Scene pilot](results/phase4/scene-obs-norm-smoke.json) on 4090-edge-04. Both standardized errors use the same training-split standard deviations and fixed hold-out batches.

| Training objective | Seed | Raw H-step MSE | Standardized H-step MSE |
| --- | --- | --- | --- |
| Unnormalized training | 0 | 0.0033294 | 0.091052 |
| Observation-normalized training | 0 | 0.0035205 | 0.050239 |

### First-order WM-QF3 and zeroth-order MAC-RS-16

The archived first-order scores use RTX 5090. The same-hardware checkpoint replay and MAC-RS runs use RTX 4090 D. Eval wall time includes simulation and policy execution over the frozen 50 episodes. Episode termination changes the number of environment transitions.

| Task | Arm | Final successes | Median eval seconds across recorded seeds |
| --- | --- | --- | --- |
| cube-single-play-v0 | MAC-RS-16, main B2 evaluation | 125/150 | 7.330 |
| cube-single-play-v0 | First-order archived | 140/150 | 5.811 |
| cube-single-play-v0 | First-order checkpoint replay | 140/150 | 5.979 |
| cube-single-play-v0 | MAC-RS-16 checkpoint replay | 125/150 | 7.138 |
| pointmaze-medium-navigate-v0 | MAC-RS-16, main B2 evaluation | 101/150 | 10.440 |
| pointmaze-medium-navigate-v0 | First-order archived | 137/150 | 4.357 |
| pointmaze-medium-navigate-v0 | First-order checkpoint replay | 137/150 | 4.200 |
| pointmaze-medium-navigate-v0 | MAC-RS-16 checkpoint replay | 101/150 | 10.499 |

| Task | Seed | Arm | Host | Final successes | Eval seconds | Env transitions | Eval ms per env transition |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube-single-play-v0 | 0 | MAC-RS-16, main B2 evaluation | 4090-edge-04 | [46/50](results/phase4/cube-single-play-v0/P4-C-MACRS16-s0.json) | 6.984 | 4282 | 1.631 |
| cube-single-play-v0 | 0 | Direct-Chunk WM-QF3, gate off, archived | 5090-edge-11 | [46/50](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s0.json) | 5.811 | 4348 | 1.337 |
| cube-single-play-v0 | 0 | First-order checkpoint replay | 4090-edge-04 | [46/50](results/phase4/cube-single-play-v0/first_order_replay/seed-0.json) | 5.979 | 4348 | 1.375 |
| cube-single-play-v0 | 0 | MAC-RS-16 checkpoint replay | 4090-edge-04 | [46/50](results/phase4/cube-single-play-v0/first_order_replay/seed-0.json) | 6.947 | 4282 | 1.622 |
| cube-single-play-v0 | 1 | MAC-RS-16, main B2 evaluation | 4090-edge-04 | [42/50](results/phase4/cube-single-play-v0/P4-C-MACRS16-s1.json) | 7.330 | 4619 | 1.587 |
| cube-single-play-v0 | 1 | Direct-Chunk WM-QF3, gate off, archived | 5090-edge-11 | [47/50](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s1.json) | 6.231 | 4673 | 1.333 |
| cube-single-play-v0 | 1 | First-order checkpoint replay | 4090-edge-04 | [47/50](results/phase4/cube-single-play-v0/first_order_replay/seed-1.json) | 6.022 | 4673 | 1.289 |
| cube-single-play-v0 | 1 | MAC-RS-16 checkpoint replay | 4090-edge-04 | [42/50](results/phase4/cube-single-play-v0/first_order_replay/seed-1.json) | 7.138 | 4619 | 1.545 |
| cube-single-play-v0 | 2 | MAC-RS-16, main B2 evaluation | 4090-edge-04 | [37/50](results/phase4/cube-single-play-v0/P4-C-MACRS16-s2.json) | 7.623 | 5101 | 1.494 |
| cube-single-play-v0 | 2 | Direct-Chunk WM-QF3, gate off, archived | 5090-edge-11 | [47/50](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s2.json) | 5.575 | 3931 | 1.418 |
| cube-single-play-v0 | 2 | First-order checkpoint replay | 4090-edge-04 | [47/50](results/phase4/cube-single-play-v0/first_order_replay/seed-2.json) | 5.479 | 3931 | 1.394 |
| cube-single-play-v0 | 2 | MAC-RS-16 checkpoint replay | 4090-edge-04 | [37/50](results/phase4/cube-single-play-v0/first_order_replay/seed-2.json) | 7.455 | 5101 | 1.461 |
| pointmaze-medium-navigate-v0 | 0 | MAC-RS-16, main B2 evaluation | 4090-edge-04 | [40/50](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s0.json) | 10.355 | 17103 | 0.605 |
| pointmaze-medium-navigate-v0 | 0 | Direct-Chunk WM-QF3, gate η = 0.5, archived | 5090-edge-11 | [42/50](results/phase2/C/P2-P-WM4-s0.json) | 5.086 | 26445 | 0.192 |
| pointmaze-medium-navigate-v0 | 0 | First-order checkpoint replay | 4090-edge-04 | [42/50](results/phase4/pointmaze-medium-navigate-v0/first_order_replay/seed-0.json) | 4.943 | 26445 | 0.187 |
| pointmaze-medium-navigate-v0 | 0 | MAC-RS-16 checkpoint replay | 4090-edge-04 | [40/50](results/phase4/pointmaze-medium-navigate-v0/first_order_replay/seed-0.json) | 10.138 | 17103 | 0.593 |
| pointmaze-medium-navigate-v0 | 1 | MAC-RS-16, main B2 evaluation | 4090-edge-04 | [31/50](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s1.json) | 10.537 | 24091 | 0.437 |
| pointmaze-medium-navigate-v0 | 1 | Direct-Chunk WM-QF3, gate η = 0.5, archived | 5090-edge-11 | [49/50](results/phase2/C/P2-P-WM4-s1.json) | 3.653 | 17646 | 0.207 |
| pointmaze-medium-navigate-v0 | 1 | First-order checkpoint replay | 4090-edge-04 | [49/50](results/phase4/pointmaze-medium-navigate-v0/first_order_replay/seed-1.json) | 3.514 | 17646 | 0.199 |
| pointmaze-medium-navigate-v0 | 1 | MAC-RS-16 checkpoint replay | 4090-edge-04 | [31/50](results/phase4/pointmaze-medium-navigate-v0/first_order_replay/seed-1.json) | 10.499 | 24091 | 0.436 |
| pointmaze-medium-navigate-v0 | 2 | MAC-RS-16, main B2 evaluation | 4090-edge-04 | [30/50](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s2.json) | 10.440 | 24719 | 0.422 |
| pointmaze-medium-navigate-v0 | 2 | Direct-Chunk WM-QF3, gate η = 0.5, archived | 5090-edge-11 | [46/50](results/phase2/C/P2-P-WM4-s2.json) | 4.357 | 18270 | 0.238 |
| pointmaze-medium-navigate-v0 | 2 | First-order checkpoint replay | 4090-edge-04 | [46/50](results/phase4/pointmaze-medium-navigate-v0/first_order_replay/seed-2.json) | 4.200 | 18270 | 0.230 |
| pointmaze-medium-navigate-v0 | 2 | MAC-RS-16 checkpoint replay | 4090-edge-04 | [30/50](results/phase4/pointmaze-medium-navigate-v0/first_order_replay/seed-2.json) | 10.501 | 24719 | 0.425 |

Paired differences and ratios from the two checkpoint replays on RTX 4090 D

| Task | Seed | MAC-RS success Δ | MAC-RS / first-order eval wall time | MAC-RS / first-order eval time per env transition |
| --- | --- | --- | --- | --- |
| cube-single-play-v0 | 0 | +0 | 1.162 | 1.180 |
| cube-single-play-v0 | 1 | -5 | 1.185 | 1.199 |
| cube-single-play-v0 | 2 | -10 | 1.361 | 1.048 |
| pointmaze-medium-navigate-v0 | 0 | -2 | 2.051 | 3.171 |
| pointmaze-medium-navigate-v0 | 1 | -18 | 2.987 | 2.188 |
| pointmaze-medium-navigate-v0 | 2 | -16 | 2.500 | 1.848 |

### Same-host directional-gate ablation

| Task | Group | Host | Updates | Arm | Seed 0 | Seed 1 | Seed 2 | Final successes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cube-single-play-v0 | Phase 3 A1 | 5090-edge-11 | 150000 | Direct-Chunk WM-QF3, gate off | [46/50](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s0.json) | [47/50](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s1.json) | [47/50](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s2.json) | 140/150 |
| cube-single-play-v0 | Phase 3 A1 | 5090-edge-11 | 150000 | Direct-Chunk WM-QF3, gate η = 0.5 | [46/50](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s0.json) | [43/50](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s1.json) | [45/50](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s2.json) | 134/150 |
| pointmaze-large-navigate-v0 | Phase 3 B2/B4 | 4090-edge-04 | 150000 | FQL | [39/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s0.json) | [24/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s1.json) | [25/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s2.json) | 88/150 |
| pointmaze-large-navigate-v0 | Phase 3 B2/B4 | 4090-edge-04 | 150000 | Clipped QF3 | [32/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s0.json) | [31/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s1.json) | [34/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s2.json) | 97/150 |
| pointmaze-large-navigate-v0 | Phase 3 B2/B4 | 4090-edge-04 | 150000 | Direct-Chunk WM-QF3, gate η = 0.5 | [35/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s0.json) | [29/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s1.json) | [35/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s2.json) | 99/150 |
| pointmaze-large-navigate-v0 | B1 | 4090-edge-04 | 150000 | Direct-Chunk WM-QF3, gate off | [37/50](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s0.json) | [32/50](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s1.json) | [37/50](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s2.json) | 106/150 |
| antmaze-medium-navigate-v0 | A1 | 5090-edge-11 | 500000 | Direct-Chunk WM-QF3, gate off | [13/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s0.json) | — | — | 13/50 |
| antmaze-medium-navigate-v0 | A1 | 5090-edge-11 | 500000 | Direct-Chunk WM-QF3, gate η = 0.5 | [12/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-gate-500k-s0.json) | — | — | 12/50 |

| Task | Host | Seed 0 gate-on Δ | Seed 1 gate-on Δ | Seed 2 gate-on Δ | Paired gate-on Δ |
| --- | --- | --- | --- | --- | --- |
| cube-single-play-v0 | 5090-edge-11 | +0 | -4 | -2 | -6/150 |
| pointmaze-large-navigate-v0 | 4090-edge-04 | -2 | -3 | -2 | -7/150 |
| antmaze-medium-navigate-v0 | 5090-edge-11 | -1 | — | — | -1/50 |

#### Optional queue expansions

[Queue decisions](results/phase4/queue-status.json)

| Group | Task | Host | Decision | Reason |
| --- | --- | --- | --- | --- |
| A3 | antmaze-medium-navigate-v0 | 5090-edge-11 | complete | The 5090 queue finished before 180 minutes. Selected the largest matched WM lead, using gate-off if gate settings tie on both lead and success. |
| B3 | scene-play-v0 | 4090-edge-04 | complete | The required 4090 queue finished before 150 minutes and the Scene archives verified. |

| A3 task | Arm | Seed 0 | Seed 1 | Seed 2 | Final successes |
| --- | --- | --- | --- | --- | --- |
| antmaze-medium-navigate-v0 | FQL | [7/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-FQL4-500k-s0.json) | [11/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-FQL4-500k-s1.json) | [10/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-FQL4-500k-s2.json) | 28/150 |
| antmaze-medium-navigate-v0 | Clipped QF3 | [11/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-QF34-500k-s0.json) | [15/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-QF34-500k-s1.json) | [9/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-QF34-500k-s2.json) | 35/150 |
| antmaze-medium-navigate-v0 | Direct-Chunk WM-QF3, gate off | [13/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s0.json) | [10/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s1.json) | [5/50](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s2.json) | 28/150 |

| Bonus-task archive | Status | Wall seconds | Detail |
| --- | --- | --- | --- |
| [scene-play-v0](results/phase4/datasets/scene-play-v0.json) | ready | 648.6 | Official archives passed Mac ZIP and 4090 SHA-256 checks. Scene loader and CPU environment checks passed. |

### Phase 4 run records

| Group | Task | Run | Status | Host | GPU | Git | Updates | Final | Best | Final eval seconds | Run wall seconds | Trace |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | antmaze-medium-navigate-v0 | [P4-AM-FQL4-500k-s0](results/phase4/antmaze-medium-navigate-v0/P4-AM-FQL4-500k-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 7/50 | 7/50 | 8.236 | 1045.244 | [JSONL](results/phase4/antmaze-medium-navigate-v0/P4-AM-FQL4-500k-s0.jsonl) |
| A3 | antmaze-medium-navigate-v0 | [P4-AM-FQL4-500k-s1](results/phase4/antmaze-medium-navigate-v0/P4-AM-FQL4-500k-s1.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 11/50 | 11/50 | 7.809 | 1043.561 | [JSONL](results/phase4/antmaze-medium-navigate-v0/P4-AM-FQL4-500k-s1.jsonl) |
| A3 | antmaze-medium-navigate-v0 | [P4-AM-FQL4-500k-s2](results/phase4/antmaze-medium-navigate-v0/P4-AM-FQL4-500k-s2.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 10/50 | 10/50 | 7.922 | 1044.476 | [JSONL](results/phase4/antmaze-medium-navigate-v0/P4-AM-FQL4-500k-s2.jsonl) |
| A1 | antmaze-medium-navigate-v0 | [P4-AM-QF34-500k-s0](results/phase4/antmaze-medium-navigate-v0/P4-AM-QF34-500k-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 11/50 | 13/50 | 11.312 | 968.334 | [JSONL](results/phase4/antmaze-medium-navigate-v0/P4-AM-QF34-500k-s0.jsonl) |
| A3 | antmaze-medium-navigate-v0 | [P4-AM-QF34-500k-s1](results/phase4/antmaze-medium-navigate-v0/P4-AM-QF34-500k-s1.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 15/50 | 15/50 | 10.689 | 965.837 | [JSONL](results/phase4/antmaze-medium-navigate-v0/P4-AM-QF34-500k-s1.jsonl) |
| A3 | antmaze-medium-navigate-v0 | [P4-AM-QF34-500k-s2](results/phase4/antmaze-medium-navigate-v0/P4-AM-QF34-500k-s2.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 9/50 | 16/50 | 11.261 | 966.866 | [JSONL](results/phase4/antmaze-medium-navigate-v0/P4-AM-QF34-500k-s2.jsonl) |
| A1 | antmaze-medium-navigate-v0 | [P4-AM-WM4-gate-500k-s0](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-gate-500k-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 12/50 | 12/50 | 11.149 | 1546.506 | [JSONL](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-gate-500k-s0.jsonl) |
| A1 | antmaze-medium-navigate-v0 | [P4-AM-WM4-nogate-500k-s0](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 13/50 | 13/50 | 11.020 | 1545.311 | [JSONL](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s0.jsonl) |
| A3 | antmaze-medium-navigate-v0 | [P4-AM-WM4-nogate-500k-s1](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s1.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 10/50 | 10/50 | 11.127 | 1546.521 | [JSONL](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s1.jsonl) |
| A3 | antmaze-medium-navigate-v0 | [P4-AM-WM4-nogate-500k-s2](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s2.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 5/50 | 15/50 | 11.867 | 1545.140 | [JSONL](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s2.jsonl) |
| A2 | cube-double-play-v0 | [P4-CD-FQL4-500k-s0](results/phase4/cube-double-play-v0/P4-CD-FQL4-500k-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 0/50 | 1/50 | 18.029 | 1088.471 | [JSONL](results/phase4/cube-double-play-v0/P4-CD-FQL4-500k-s0.jsonl) |
| A2 | cube-double-play-v0 | [P4-CD-QF34-500k-s0](results/phase4/cube-double-play-v0/P4-CD-QF34-500k-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 1/50 | 3/50 | 19.244 | 1005.440 | [JSONL](results/phase4/cube-double-play-v0/P4-CD-QF34-500k-s0.jsonl) |
| A2 | cube-double-play-v0 | [P4-CD-WM4-gate-500k-s0](results/phase4/cube-double-play-v0/P4-CD-WM4-gate-500k-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 1/50 | 1/50 | 19.187 | 1585.321 | [JSONL](results/phase4/cube-double-play-v0/P4-CD-WM4-gate-500k-s0.jsonl) |
| A2 | cube-double-play-v0 | [P4-CD-WM4-nogate-500k-s0](results/phase4/cube-double-play-v0/P4-CD-WM4-nogate-500k-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 25373fa | 500000 | 0/50 | 1/50 | 19.901 | 1583.555 | [JSONL](results/phase4/cube-double-play-v0/P4-CD-WM4-nogate-500k-s0.jsonl) |
| B2 | cube-single-play-v0 | [P4-C-MACRS16-s0](results/phase4/cube-single-play-v0/P4-C-MACRS16-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | 25373fa | 150000 | 46/50 | 46/50 | 6.984 | 311.759 | [JSONL](results/phase4/cube-single-play-v0/P4-C-MACRS16-s0.jsonl) |
| B2 | cube-single-play-v0 | [P4-C-MACRS16-s1](results/phase4/cube-single-play-v0/P4-C-MACRS16-s1.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | 25373fa | 150000 | 42/50 | 42/50 | 7.330 | 312.121 | [JSONL](results/phase4/cube-single-play-v0/P4-C-MACRS16-s1.jsonl) |
| B2 | cube-single-play-v0 | [P4-C-MACRS16-s2](results/phase4/cube-single-play-v0/P4-C-MACRS16-s2.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | 25373fa | 150000 | 37/50 | 37/50 | 7.623 | 311.969 | [JSONL](results/phase4/cube-single-play-v0/P4-C-MACRS16-s2.jsonl) |
| B1 | pointmaze-large-navigate-v0 | [P4-PL-WM4-nogate-s0](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | 25373fa | 150000 | 37/50 | 38/50 | 5.590 | 456.121 | [JSONL](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s0.jsonl) |
| B1 | pointmaze-large-navigate-v0 | [P4-PL-WM4-nogate-s1](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s1.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | 25373fa | 150000 | 32/50 | 32/50 | 5.549 | 456.695 | [JSONL](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s1.jsonl) |
| B1 | pointmaze-large-navigate-v0 | [P4-PL-WM4-nogate-s2](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s2.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | 25373fa | 150000 | 37/50 | 37/50 | 5.446 | 456.641 | [JSONL](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s2.jsonl) |
| B2 | pointmaze-medium-navigate-v0 | [P4-PM-MACRS16-s0](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | 25373fa | 150000 | 40/50 | 40/50 | 10.355 | 309.788 | [JSONL](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s0.jsonl) |
| B2 | pointmaze-medium-navigate-v0 | [P4-PM-MACRS16-s1](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s1.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | 25373fa | 150000 | 31/50 | 31/50 | 10.537 | 309.749 | [JSONL](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s1.jsonl) |
| B2 | pointmaze-medium-navigate-v0 | [P4-PM-MACRS16-s2](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s2.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | 25373fa | 150000 | 30/50 | 30/50 | 10.440 | 309.637 | [JSONL](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s2.jsonl) |
| B3 | scene-play-v0 | [P4-SC-FQL4-300k-s0](results/phase4/scene-play-v0/P4-SC-FQL4-300k-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | 25373fa | 300000 | 11/50 | 16/50 | 29.882 | 628.005 | [JSONL](results/phase4/scene-play-v0/P4-SC-FQL4-300k-s0.jsonl) |
| B3 | scene-play-v0 | [P4-SC-QF34-300k-s0](results/phase4/scene-play-v0/P4-SC-QF34-300k-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | 25373fa | 300000 | 19/50 | 19/50 | 28.960 | 597.620 | [JSONL](results/phase4/scene-play-v0/P4-SC-QF34-300k-s0.jsonl) |
| B3 | scene-play-v0 | [P4-SC-WM4-gate-300k-s0](results/phase4/scene-play-v0/P4-SC-WM4-gate-300k-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | 25373fa | 300000 | 15/50 | 15/50 | 30.740 | 942.223 | [JSONL](results/phase4/scene-play-v0/P4-SC-WM4-gate-300k-s0.jsonl) |
| B3 | scene-play-v0 | [P4-SC-WM4-nogate-300k-s0](results/phase4/scene-play-v0/P4-SC-WM4-nogate-300k-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | 25373fa | 300000 | 11/50 | 11/50 | 32.149 | 951.595 | [JSONL](results/phase4/scene-play-v0/P4-SC-WM4-nogate-300k-s0.jsonl) |

#### World-model diagnostics at the last recorded update

| Run | Update | Raw H-step MSE | Standardized H-step MSE | Reward MSE | Ensemble cosine p50 | Directional keep | Effective WM/CFM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [P4-AM-WM4-gate-500k-s0](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-gate-500k-s0.json) | 500000 | 0.099069 | 0.070272 | 0.014577 | 0.56582 | 0.625 | 0.5377 |
| [P4-AM-WM4-nogate-500k-s0](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s0.json) | 500000 | 0.099069 | 0.070272 | 0.014577 | 0.63003 | 1 | 0.37742 |
| [P4-AM-WM4-nogate-500k-s1](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s1.json) | 500000 | 0.1013 | 0.073745 | 0.014582 | 0.67176 | 1 | 0.63543 |
| [P4-AM-WM4-nogate-500k-s2](results/phase4/antmaze-medium-navigate-v0/P4-AM-WM4-nogate-500k-s2.json) | 500000 | 0.10588 | 0.072634 | 0.015209 | 0.68752 | 1 | 0.31264 |
| [P4-CD-WM4-gate-500k-s0](results/phase4/cube-double-play-v0/P4-CD-WM4-gate-500k-s0.json) | 500000 | 0.00070619 | 0.013743 | 0.011177 | 0.73367 | 0.75 | 0.37522 |
| [P4-CD-WM4-nogate-500k-s0](results/phase4/cube-double-play-v0/P4-CD-WM4-nogate-500k-s0.json) | 500000 | 0.00070619 | 0.013743 | 0.011177 | 0.69913 | 1 | 1.2282 |
| [P4-C-MACRS16-s0](results/phase4/cube-single-play-v0/P4-C-MACRS16-s0.json) | 150000 | 0.00019468 | — | 8.4645e-05 | 0.85332 | 1 | 0 |
| [P4-C-MACRS16-s1](results/phase4/cube-single-play-v0/P4-C-MACRS16-s1.json) | 150000 | 0.00021706 | — | 4.905e-05 | 0.88965 | 1 | 0 |
| [P4-C-MACRS16-s2](results/phase4/cube-single-play-v0/P4-C-MACRS16-s2.json) | 150000 | 0.00021225 | — | 0.0001425 | 0.95232 | 1 | 0 |
| [P4-PL-WM4-nogate-s0](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s0.json) | 150000 | 7.7145e-05 | — | 0.00023215 | 0.99926 | 1 | 0.094949 |
| [P4-PL-WM4-nogate-s1](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s1.json) | 150000 | 2.12e-05 | — | 0.010801 | 0.99877 | 1 | 0.0843 |
| [P4-PL-WM4-nogate-s2](results/phase4/pointmaze-large-navigate-v0/P4-PL-WM4-nogate-s2.json) | 150000 | 2.9003e-05 | — | 0.00089849 | 0.99847 | 1 | 0.25019 |
| [P4-PM-MACRS16-s0](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s0.json) | 150000 | 2.7501e-05 | — | 0.00028807 | 0.99875 | 1 | 0 |
| [P4-PM-MACRS16-s1](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s1.json) | 150000 | 3.3644e-05 | — | 3.0247e-05 | 0.99928 | 1 | 0 |
| [P4-PM-MACRS16-s2](results/phase4/pointmaze-medium-navigate-v0/P4-PM-MACRS16-s2.json) | 150000 | 9.5375e-05 | — | 0.0013706 | 0.99925 | 1 | 0 |
| [P4-SC-WM4-gate-300k-s0](results/phase4/scene-play-v0/P4-SC-WM4-gate-300k-s0.json) | 300000 | 0.0010507 | 0.011575 | 0.00015624 | 0.72132 | 0.75 | 1.2643 |
| [P4-SC-WM4-nogate-300k-s0](results/phase4/scene-play-v0/P4-SC-WM4-nogate-300k-s0.json) | 300000 | 0.0010507 | 0.011575 | 0.00015624 | 0.66516 | 1 | 0.72098 |

## Phase 3 Summary Table

Of 22 core runs, 22 have an OK result, 0 failed, 0 were skipped and 0 are pending.
Counts use the final 150,000-update checkpoint with 50 frozen evaluation episodes per seed.
Phase 3 uses official OGBench splits, full goal features, geometric relabeling, batch size 256 and ten Euler steps.

### `cube-single-play-v0` official-protocol comparison, H=4

| Method | Host | Seed 0 | Seed 1 | Seed 2 | Final successes |
| --- | --- | --- | --- | --- | --- |
| FQL | 5090-edge-11 | [30/50](results/offline/cube-single-play-v0/E01-chunk-s0.json) (Phase 1) | [37/50](results/offline/cube-single-play-v0/E01-chunk-s1.json) (Phase 1) | [35/50](results/offline/cube-single-play-v0/E01-chunk-s2.json) (Phase 1) | 102/150 |
| Clipped QF3 | 5090-edge-11 | [38/50](results/phase2/A/A-QF3-4-s0.json) (Phase 2) | [41/50](results/phase3/cube-single-play-v0/P3-C-QF34-s1.json) | [44/50](results/phase3/cube-single-play-v0/P3-C-QF34-s2.json) | 123/150 |
| Direct-Chunk WM-QF3, gate off | 5090-edge-11 | [46/50](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s0.json) | [47/50](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s1.json) | [47/50](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s2.json) | 140/150 |
| Direct-Chunk WM-QF3, gate η = 0.5 | 5090-edge-11 | [46/50](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s0.json) | [43/50](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s1.json) | [45/50](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s2.json) | 134/150 |

| Method | Comparator | Seed 0 Δ | Seed 1 Δ | Seed 2 Δ | Paired total Δ |
| --- | --- | --- | --- | --- | --- |
| Direct-Chunk WM-QF3, gate η = 0.5 | Direct-Chunk WM-QF3, gate off | +0 | -4 | -2 | -6/150 |
| Direct-Chunk WM-QF3, gate η = 0.5 | Clipped QF3 | +8 | +2 | +1 | +11/150 |
| Direct-Chunk WM-QF3, gate η = 0.5 | FQL | +16 | +6 | +10 | +32/150 |

### `pointmaze-medium-navigate-v0` official-protocol comparison, H=4

| Method | Host | Seed 0 | Seed 1 | Seed 2 | Final successes |
| --- | --- | --- | --- | --- | --- |
| FQL | 5090-edge-11 | [40/50](results/phase2/C/P2-P-FQL4-s0.json) (Phase 2) | [45/50](results/phase2/C/P2-P-FQL4-s1.json) (Phase 2) | [40/50](results/phase2/C/P2-P-FQL4-s2.json) (Phase 2) | 125/150 |
| Clipped QF3 | 5090-edge-11 | [46/50](results/phase2/C/P2-P-QF34-s0.json) (Phase 2) | [38/50](results/phase2/C/P2-P-QF34-s1.json) (Phase 2) | [43/50](results/phase2/C/P2-P-QF34-s2.json) (Phase 2) | 127/150 |
| Direct-Chunk WM-QF3, gate off | 4090-edge-04 | [38/50](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s0.json) | [50/50](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s1.json) | [41/50](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s2.json) | 129/150 |
| Direct-Chunk WM-QF3, gate η = 0.5 | 5090-edge-11 | [42/50](results/phase2/C/P2-P-WM4-s0.json) (Phase 2) | [49/50](results/phase2/C/P2-P-WM4-s1.json) (Phase 2) | [46/50](results/phase2/C/P2-P-WM4-s2.json) (Phase 2) | 137/150 |

The PointMaze Medium gate comparison pairs seeds across hosts. The ungated B1 arm uses the RTX 4090 and the archived gated arm uses the RTX 5090, so this comparison also includes a hardware change.

| Method | Comparator | Seed 0 Δ | Seed 1 Δ | Seed 2 Δ | Paired total Δ |
| --- | --- | --- | --- | --- | --- |
| Direct-Chunk WM-QF3, gate η = 0.5 | Direct-Chunk WM-QF3, gate off | +4 | -1 | +5 | +8/150 |
| Direct-Chunk WM-QF3, gate η = 0.5 | Clipped QF3 | -4 | +11 | +3 | +10/150 |
| Direct-Chunk WM-QF3, gate η = 0.5 | FQL | +2 | +4 | +6 | +12/150 |

### Hard OGBench generalization screen, seed 0 and H=4

| Task | Group | Host | FQL | Clipped QF3 | Direct-Chunk WM-QF3, gate η = 0.5 |
| --- | --- | --- | --- | --- | --- |
| pointmaze-large-navigate-v0 | B2 | 4090-edge-04 | [39/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s0.json) | [32/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s0.json) | [35/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s0.json) |
| antmaze-medium-navigate-v0 | A2 | 5090-edge-11 | [7/50](results/phase3/antmaze-medium-navigate-v0/P3-AM-FQL4-s0.json) | [7/50](results/phase3/antmaze-medium-navigate-v0/P3-AM-QF34-s0.json) | [7/50](results/phase3/antmaze-medium-navigate-v0/P3-AM-WM4-s0.json) |
| cube-double-play-v0 | A2 | 5090-edge-11 | [2/50](results/phase3/cube-double-play-v0/P3-CD-FQL4-s0.json) | [2/50](results/phase3/cube-double-play-v0/P3-CD-QF34-s0.json) | [1/50](results/phase3/cube-double-play-v0/P3-CD-WM4-s0.json) |

#### Official archive preparation

| Task | Status | Seconds | Detail |
| --- | --- | --- | --- |
| pointmaze-large-navigate-v0 | [Ready](results/phase3/datasets/pointmaze-large-navigate-v0.json) | 301.9 | Official archives verified on the Mac and 4090-edge-04. CPU loader and frozen evaluator passed. |
| antmaze-medium-navigate-v0 | [Ready](results/phase3/datasets/antmaze-medium-navigate-v0.json) | 898.4 | Both official archives passed local CRC and 5090 SHA-256 verification within 900 seconds. A separate CPU loader and frozen evaluator check passed; this corrects the initial provisional skip. |
| cube-double-play-v0 | [Ready](results/phase3/datasets/cube-double-play-v0.json) | 1024.6 | User authorized completion after the initial 15-minute limit. Resumed only missing official ranges; archive, loader and frozen evaluator checks passed. |

#### Optional queue expansions

[Queue decisions](results/phase3/queue-status.json)

| Group | Task | Host | Decision | Reason |
| --- | --- | --- | --- | --- |
| A3 | — | 5090-edge-11 | not-triggered | No contact-rich task had an OK gated WM run above both matched baselines. Confirmed after the authorized A2 completion. |
| B4 | pointmaze-large-navigate-v0 | 4090-edge-04 | complete | The three seed-0 runs completed before the queue time threshold. |

### B4 expansion on `pointmaze-large-navigate-v0`

| Method | Host | Seed 0 | Seed 1 | Seed 2 | Final successes |
| --- | --- | --- | --- | --- | --- |
| FQL | 4090-edge-04 | [39/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s0.json) | [24/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s1.json) | [25/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s2.json) | 88/150 |
| Clipped QF3 | 4090-edge-04 | [32/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s0.json) | [31/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s1.json) | [34/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s2.json) | 97/150 |
| Direct-Chunk WM-QF3, gate η = 0.5 | 4090-edge-04 | [35/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s0.json) | [29/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s1.json) | [35/50](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s2.json) | 99/150 |

### H=8 gradient-scale test, seed 0

| Task | WM action-gradient scale | Host | Run | Status | Final success | Best success | Effective WM/CFM at last diagnostic | WM–critic cosine at last diagnostic | Post-warmup median ratio | Post-warmup peak ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pointmaze-medium-navigate-v0 | Phase 2 unnormalized | 5090-edge-11 | [P2-P-WM8-s0](results/phase2/C/P2-P-WM8-s0.json) | OK | 32/50 | 45/50 | 3.0079 | 0.90536 | 0.67751 | 3.0079 |
| pointmaze-medium-navigate-v0 | Batch-RMS normalization | 4090-edge-04 | [P3-PM-WM8-norm-s0](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM8-norm-s0.json) | OK | 38/50 | 49/50 | 0.18728 | 0.91588 | 0.43225 | 2.3843 |
| cube-single-play-v0 | Batch-RMS normalization | 4090-edge-04 | [P3-C-WM8-norm-s0](results/phase3/cube-single-play-v0/P3-C-WM8-norm-s0.json) | OK | 18/50 | 32/50 | 0.57703 | 0.37049 | 1.1253 | 3.1069 |

The PointMaze before/after comparison also spans the RTX 5090 and RTX 4090. Cube has no official-protocol unnormalized H=8 baseline.

The batch-RMS target is 0.027972. [Calibration record](results/phase3/rms-calibration.json)

### Full run records

Superseded attempts are archived as nonformal runs and excluded from summary totals.

| Group | Task | Run | Status | Host | GPU | Git | Updates | Final | Best | Wall seconds | Peak GB | Trace |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Phase 1 | cube-single-play-v0 | [E01-chunk-s0](results/offline/cube-single-play-v0/E01-chunk-s0.json) (Phase 1) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | d781bb6 | 150000 | 30/50 | 35/50 | 347.372 | 0.039642 | [JSONL](results/offline/cube-single-play-v0/E01-chunk-s0.jsonl) |
| Phase 1 | cube-single-play-v0 | [E01-chunk-s1](results/offline/cube-single-play-v0/E01-chunk-s1.json) (Phase 1) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 754e830 | 150000 | 37/50 | 37/50 | 345.615 | 0.039642 | [JSONL](results/offline/cube-single-play-v0/E01-chunk-s1.jsonl) |
| Phase 1 | cube-single-play-v0 | [E01-chunk-s2](results/offline/cube-single-play-v0/E01-chunk-s2.json) (Phase 1) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 152b5a6 | 150000 | 35/50 | 35/50 | 348.674 | 0.039642 | [JSONL](results/offline/cube-single-play-v0/E01-chunk-s2.jsonl) |
| Phase 2 | cube-single-play-v0 | [A-QF3-4-s0](results/phase2/A/A-QF3-4-s0.json) (Phase 2) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 8050bc6 | 150000 | 38/50 | 45/50 | 315.460 | 0.036199 | [JSONL](results/phase2/A/A-QF3-4-s0.jsonl) |
| A1 | cube-single-play-v0 | [P3-C-QF34-s1](results/phase3/cube-single-play-v0/P3-C-QF34-s1.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 41/50 | 42/50 | 316.420 | 0.036199 | [JSONL](results/phase3/cube-single-play-v0/P3-C-QF34-s1.jsonl) |
| A1 | cube-single-play-v0 | [P3-C-QF34-s2](results/phase3/cube-single-play-v0/P3-C-QF34-s2.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 44/50 | 47/50 | 315.291 | 0.036199 | [JSONL](results/phase3/cube-single-play-v0/P3-C-QF34-s2.jsonl) |
| A1 | cube-single-play-v0 | [P3-C-WM4-nogate-s0](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 46/50 | 47/50 | 480.000 | 0.070129 | [JSONL](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s0.jsonl) |
| A1 | cube-single-play-v0 | [P3-C-WM4-nogate-s1](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s1.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 47/50 | 47/50 | 480.483 | 0.070129 | [JSONL](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s1.jsonl) |
| A1 | cube-single-play-v0 | [P3-C-WM4-nogate-s2](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s2.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 47/50 | 49/50 | 479.138 | 0.070129 | [JSONL](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s2.jsonl) |
| A1 | cube-single-play-v0 | [P3-C-WM4-gate-s0](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 46/50 | 46/50 | 480.918 | 0.070129 | [JSONL](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s0.jsonl) |
| A1 | cube-single-play-v0 | [P3-C-WM4-gate-s1](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s1.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 43/50 | 45/50 | 481.294 | 0.070129 | [JSONL](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s1.jsonl) |
| A1 | cube-single-play-v0 | [P3-C-WM4-gate-s2](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s2.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 45/50 | 47/50 | 478.473 | 0.070129 | [JSONL](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s2.jsonl) |
| Phase 2 | pointmaze-medium-navigate-v0 | [P2-P-FQL4-s0](results/phase2/C/P2-P-FQL4-s0.json) (Phase 2) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 1591f38 | 150000 | 40/50 | 44/50 | 306.375 | 0.037202 | [JSONL](results/phase2/C/P2-P-FQL4-s0.jsonl) |
| Phase 2 | pointmaze-medium-navigate-v0 | [P2-P-FQL4-s1](results/phase2/C/P2-P-FQL4-s1.json) (Phase 2) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 72c9a70 | 150000 | 45/50 | 45/50 | 306.314 | 0.037202 | [JSONL](results/phase2/C/P2-P-FQL4-s1.jsonl) |
| Phase 2 | pointmaze-medium-navigate-v0 | [P2-P-FQL4-s2](results/phase2/C/P2-P-FQL4-s2.json) (Phase 2) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 7a316e3 | 150000 | 40/50 | 40/50 | 307.611 | 0.037202 | [JSONL](results/phase2/C/P2-P-FQL4-s2.jsonl) |
| Phase 2 | pointmaze-medium-navigate-v0 | [P2-P-QF34-s0](results/phase2/C/P2-P-QF34-s0.json) (Phase 2) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 7d79e88 | 150000 | 46/50 | 46/50 | 298.292 | 0.03445 | [JSONL](results/phase2/C/P2-P-QF34-s0.jsonl) |
| Phase 2 | pointmaze-medium-navigate-v0 | [P2-P-QF34-s1](results/phase2/C/P2-P-QF34-s1.json) (Phase 2) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | a715337 | 150000 | 38/50 | 40/50 | 299.950 | 0.03445 | [JSONL](results/phase2/C/P2-P-QF34-s1.jsonl) |
| Phase 2 | pointmaze-medium-navigate-v0 | [P2-P-QF34-s2](results/phase2/C/P2-P-QF34-s2.json) (Phase 2) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | e590374 | 150000 | 43/50 | 43/50 | 298.871 | 0.03445 | [JSONL](results/phase2/C/P2-P-QF34-s2.jsonl) |
| B1 | pointmaze-medium-navigate-v0 | [P3-PM-WM4-nogate-s0](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 38/50 | 48/50 | 451.606 | 0.066711 | [JSONL](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s0.jsonl) |
| B1 | pointmaze-medium-navigate-v0 | [P3-PM-WM4-nogate-s1](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s1.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 50/50 | 50/50 | 447.815 | 0.066711 | [JSONL](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s1.jsonl) |
| B1 | pointmaze-medium-navigate-v0 | [P3-PM-WM4-nogate-s2](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s2.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 41/50 | 41/50 | 452.835 | 0.066711 | [JSONL](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s2.jsonl) |
| Phase 2 | pointmaze-medium-navigate-v0 | [P2-P-WM4-s0](results/phase2/C/P2-P-WM4-s0.json) (Phase 2) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 72733e7 | 150000 | 42/50 | 50/50 | 448.392 | 0.066711 | [JSONL](results/phase2/C/P2-P-WM4-s0.jsonl) |
| Phase 2 | pointmaze-medium-navigate-v0 | [P2-P-WM4-s1](results/phase2/C/P2-P-WM4-s1.json) (Phase 2) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | cf98ac4 | 150000 | 49/50 | 50/50 | 448.525 | 0.066711 | [JSONL](results/phase2/C/P2-P-WM4-s1.jsonl) |
| Phase 2 | pointmaze-medium-navigate-v0 | [P2-P-WM4-s2](results/phase2/C/P2-P-WM4-s2.json) (Phase 2) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | 9ae4056 | 150000 | 46/50 | 46/50 | 453.383 | 0.066711 | [JSONL](results/phase2/C/P2-P-WM4-s2.jsonl) |
| B2 | pointmaze-large-navigate-v0 | [P3-PL-FQL4-s0](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 39/50 | 39/50 | 266.414 | 0.037202 | [JSONL](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s0.jsonl) |
| B2 | pointmaze-large-navigate-v0 | [P3-PL-QF34-s0](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 32/50 | 32/50 | 268.836 | 0.03445 | [JSONL](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s0.jsonl) |
| B2 | pointmaze-large-navigate-v0 | [P3-PL-WM4-s0](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 35/50 | 39/50 | 457.629 | 0.066711 | [JSONL](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s0.jsonl) |
| A2 | antmaze-medium-navigate-v0 | [P3-AM-FQL4-s0](results/phase3/antmaze-medium-navigate-v0/P3-AM-FQL4-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 7/50 | 7/50 | 353.001 | 0.040238 | [JSONL](results/phase3/antmaze-medium-navigate-v0/P3-AM-FQL4-s0.jsonl) |
| A2 | antmaze-medium-navigate-v0 | [P3-AM-QF34-s0](results/phase3/antmaze-medium-navigate-v0/P3-AM-QF34-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 7/50 | 15/50 | 342.492 | 0.03651 | [JSONL](results/phase3/antmaze-medium-navigate-v0/P3-AM-QF34-s0.jsonl) |
| A2 | antmaze-medium-navigate-v0 | [P3-AM-WM4-s0](results/phase3/antmaze-medium-navigate-v0/P3-AM-WM4-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 7/50 | 12/50 | 510.348 | 0.070769 | [JSONL](results/phase3/antmaze-medium-navigate-v0/P3-AM-WM4-s0.jsonl) |
| A2 | cube-double-play-v0 | [P3-CD-FQL4-s0](results/phase3/cube-double-play-v0/P3-CD-FQL4-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 2/50 | 2/50 | 409.039 | 0.040305 | [JSONL](results/phase3/cube-double-play-v0/P3-CD-FQL4-s0.jsonl) |
| A2 | cube-double-play-v0 | [P3-CD-QF34-s0](results/phase3/cube-double-play-v0/P3-CD-QF34-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 2/50 | 3/50 | 394.900 | 0.036716 | [JSONL](results/phase3/cube-double-play-v0/P3-CD-QF34-s0.jsonl) |
| A2 | cube-double-play-v0 | [P3-CD-WM4-s0](results/phase3/cube-double-play-v0/P3-CD-WM4-s0.json) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | ae41542 | 150000 | 1/50 | 1/50 | 558.370 | 0.071129 | [JSONL](results/phase3/cube-double-play-v0/P3-CD-WM4-s0.jsonl) |
| Phase 2 | pointmaze-medium-navigate-v0 | [P2-P-WM8-s0](results/phase2/C/P2-P-WM8-s0.json) (Phase 2) | OK | 5090-edge-11 | NVIDIA GeForce RTX 5090 | bbab663 | 150000 | 32/50 | 45/50 | 459.323 | 0.067114 | [JSONL](results/phase2/C/P2-P-WM8-s0.jsonl) |
| B3 | pointmaze-medium-navigate-v0 | [P3-PM-WM8-norm-s0](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM8-norm-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 38/50 | 49/50 | 454.122 | 0.067116 | [JSONL](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM8-norm-s0.jsonl) |
| B3 | cube-single-play-v0 | [P3-C-WM8-norm-s0](results/phase3/cube-single-play-v0/P3-C-WM8-norm-s0.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 18/50 | 32/50 | 471.266 | 0.071535 | [JSONL](results/phase3/cube-single-play-v0/P3-C-WM8-norm-s0.jsonl) |
| B4 | pointmaze-large-navigate-v0 | [P3-PL-FQL4-s1](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s1.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 24/50 | 26/50 | 267.510 | 0.037202 | [JSONL](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s1.jsonl) |
| B4 | pointmaze-large-navigate-v0 | [P3-PL-FQL4-s2](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s2.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 25/50 | 32/50 | 267.802 | 0.037202 | [JSONL](results/phase3/pointmaze-large-navigate-v0/P3-PL-FQL4-s2.jsonl) |
| B4 | pointmaze-large-navigate-v0 | [P3-PL-QF34-s1](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s1.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 31/50 | 35/50 | 267.206 | 0.03445 | [JSONL](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s1.jsonl) |
| B4 | pointmaze-large-navigate-v0 | [P3-PL-QF34-s2](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s2.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 34/50 | 34/50 | 268.388 | 0.03445 | [JSONL](results/phase3/pointmaze-large-navigate-v0/P3-PL-QF34-s2.jsonl) |
| B4 | pointmaze-large-navigate-v0 | [P3-PL-WM4-s1](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s1.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 29/50 | 36/50 | 457.637 | 0.066711 | [JSONL](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s1.jsonl) |
| B4 | pointmaze-large-navigate-v0 | [P3-PL-WM4-s2](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s2.json) | OK | 4090-edge-04 | NVIDIA GeForce RTX 4090 D | ae41542 | 150000 | 35/50 | 35/50 | 457.012 | 0.066711 | [JSONL](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s2.jsonl) |

#### World-model diagnostics

| Run | Last diagnostic update | State MSE H-step | Reward MSE H-step | Ensemble cosine p50 | Direction keep | Effective WM/CFM | WM–critic cosine |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [P3-C-WM4-nogate-s0](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s0.json) | 150000 | 0.00019305 | 3.5584e-05 | 0.94067 | 1 | 1.684 | 0.26035 |
| [P3-C-WM4-nogate-s1](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s1.json) | 150000 | 0.00021853 | 8.3244e-05 | 0.95345 | 1 | 0.61859 | 0.30698 |
| [P3-C-WM4-nogate-s2](results/phase3/cube-single-play-v0/P3-C-WM4-nogate-s2.json) | 150000 | 0.0002244 | 0.00017654 | 0.94518 | 1 | 0.63656 | 0.36644 |
| [P3-C-WM4-gate-s0](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s0.json) | 150000 | 0.00019305 | 3.5584e-05 | 0.94586 | 0.875 | 0.70426 | 0.40088 |
| [P3-C-WM4-gate-s1](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s1.json) | 150000 | 0.00021853 | 8.3244e-05 | 0.95098 | 0.90625 | 0.6034 | 0.38658 |
| [P3-C-WM4-gate-s2](results/phase3/cube-single-play-v0/P3-C-WM4-gate-s2.json) | 150000 | 0.0002244 | 0.00017654 | 0.95315 | 0.92188 | 0.57243 | 0.41059 |
| [P3-PM-WM4-nogate-s0](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s0.json) | 150000 | 4.6571e-05 | 0.00034921 | 0.99922 | 1 | 1.3867 | 0.95908 |
| [P3-PM-WM4-nogate-s1](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s1.json) | 150000 | 2.5898e-05 | 5.2753e-06 | 0.99927 | 1 | 0.10447 | 0.83292 |
| [P3-PM-WM4-nogate-s2](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM4-nogate-s2.json) | 150000 | 6.7228e-05 | 0.0010768 | 0.99882 | 1 | 1.0851 | 0.96341 |
| [P2-P-WM4-s0](results/phase2/C/P2-P-WM4-s0.json) (Phase 2) | 150000 | 4.6571e-05 | 0.00034921 | 0.99918 | 0.98438 | 0.9209 | 0.90685 |
| [P2-P-WM4-s1](results/phase2/C/P2-P-WM4-s1.json) (Phase 2) | 150000 | 2.5898e-05 | 5.2753e-06 | 0.99928 | 1 | 0.10337 | 0.88433 |
| [P2-P-WM4-s2](results/phase2/C/P2-P-WM4-s2.json) (Phase 2) | 150000 | 6.7228e-05 | 0.0010768 | 0.99882 | 1 | 2.8606 | 0.95839 |
| [P3-PL-WM4-s0](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s0.json) | 150000 | 7.7145e-05 | 0.00023215 | 0.99925 | 0.98438 | 0.087604 | 0.91164 |
| [P3-AM-WM4-s0](results/phase3/antmaze-medium-navigate-v0/P3-AM-WM4-s0.json) | 150000 | 0.10683 | 0.042101 | 0.61845 | 0.75 | 0.24077 | 0.30186 |
| [P3-CD-WM4-s0](results/phase3/cube-double-play-v0/P3-CD-WM4-s0.json) | 150000 | 0.00026719 | 0.00059817 | 0.91847 | 0.9375 | 1.1361 | 0.40477 |
| [P2-P-WM8-s0](results/phase2/C/P2-P-WM8-s0.json) (Phase 2) | 150000 | 5.6391e-05 | 0.00043008 | 0.99899 | 0.98438 | 3.0079 | 0.90536 |
| [P3-PM-WM8-norm-s0](results/phase3/pointmaze-medium-navigate-v0/P3-PM-WM8-norm-s0.json) | 150000 | 5.6391e-05 | 0.00043008 | 0.99905 | 1 | 0.18728 | 0.91588 |
| [P3-C-WM8-norm-s0](results/phase3/cube-single-play-v0/P3-C-WM8-norm-s0.json) | 150000 | 0.00022528 | 0.004465 | 0.97631 | 0.90625 | 0.57703 | 0.37049 |
| [P3-PL-WM4-s1](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s1.json) | 150000 | 2.12e-05 | 0.010801 | 0.99887 | 0.98438 | 0.071279 | 0.88514 |
| [P3-PL-WM4-s2](results/phase3/pointmaze-large-navigate-v0/P3-PL-WM4-s2.json) | 150000 | 2.9003e-05 | 0.00089849 | 0.99847 | 1 | 0.41049 | 0.98035 |

## Phase 2 Summary Table

Phase 2 completed. On PointMaze H=4, Direct WM, FQL and clipped QF3 recorded 137/150, 125/150 and 127/150 final successes. At H=8 they recorded 113/150, 105/150 and 119/150. Original E08 recorded 119/150, including the archived Phase 1 seed zero.

Each checkpoint uses the frozen 50-episode evaluation. Phase 1 Section 5 is historical.

### PointMaze matched-horizon verification

20 / 20 new Stage C runs verified.

| Configuration | H | Seed 0 | Seed 1 | Seed 2 | Final total | 25k total |
| --- | --- | --- | --- | --- | --- | --- |
| FQL | 4 | 40/50 | 45/50 | 40/50 | 125/150 | 82/150 |
| Velocity-clipped QF3 | 4 | 46/50 | 38/50 | 43/50 | 127/150 | 95/150 |
| Direct WM-QF3 | 4 | 42/50 | 49/50 | 46/50 | 137/150 | 95/150 |
| FQL | 8 | 29/50 | 44/50 | 32/50 | 105/150 | 97/150 |
| Velocity-clipped QF3 | 8 | 37/50 | 36/50 | 46/50 | 119/150 | 106/150 |
| Direct WM-QF3 | 8 | 32/50 | 34/50 | 47/50 | 113/150 | 94/150 |
| Original autoregressive E08 | 8 | 42/50 (Phase 1) | 34/50 | 43/50 | 119/150 | 108/150 |

Counts are successful episodes in the corresponding frozen evaluations.

#### Direct WM minus comparator at the final checkpoint

| H | Comparator | Seed 0 | Seed 1 | Seed 2 | Paired success-count difference |
| --- | --- | --- | --- | --- | --- |
| 4 | FQL | +2 | +4 | +6 | +12/150 |
| 4 | Velocity-clipped QF3 | -4 | +11 | +3 | +10/150 |
| 8 | FQL | +3 | -10 | +15 | +8/150 |
| 8 | Velocity-clipped QF3 | -5 | -2 | +1 | -6/150 |
| 8 | Original autoregressive E08 | -10 | +0 | +4 | -6/150 |

Stage C horizon-matched comparisons are descriptive. The legacy E08 comparison also changes the model and policy-gradient scheme.

### Run records

| Stage | Run | Task | H | Seed | Goal features | Hindsight sampler | Updates | Final success | Best success | Wall seconds | Peak GB | Git source | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | [A-CFM4-HIT25-s0](results/phase2/A/A-CFM4-HIT25-s0.json) | cube-single-play-v0 | 4 | 0 | cube-xyz | geometric + 0.25 success stratum | 150000 | 0.56 | 0.8 | 160.09573587297928 | 0.032527872 | ece0832 | OK |
| A | [A-CFM4-XYZ-s0](results/phase2/A/A-CFM4-XYZ-s0.json) | cube-single-play-v0 | 4 | 0 | cube-xyz | geometric | 150000 | 0.24 | 0.32 | 161.3020675800508 | 0.032527872 | 49e85e6 | OK |
| A | [A-CFM4-s0](results/phase2/A/A-CFM4-s0.json) | cube-single-play-v0 | 4 | 0 | full | geometric | 150000 | 0.2 | 0.22 | 148.36880748393014 | 0.032525312 | bd517d6 | OK |
| A | [A-QF3-1-s0](results/phase2/A/A-QF3-1-s0.json) | cube-single-play-v0 | 1 | 0 | full | geometric | 150000 | 0.92 | 0.92 | 301.0847285069758 | 0.0352896 | e849ffa | OK |
| A | [A-QF3-4-s0](results/phase2/A/A-QF3-4-s0.json) | cube-single-play-v0 | 4 | 0 | full | geometric | 150000 | 0.76 | 0.9 | 315.4597523770062 | 0.036198912 | 8050bc6 | OK |
| B | [P2-C1-s0](results/phase2/B/P2-C1-s0.json) | cube-single-play-v0 | 4 | 0 | cube-xyz | geometric + 0.25 success stratum | 150000 | 0.82 | 0.88 | 486.9296153780306 | 0.07012864 | 1d6c37e | OK |
| B | [P2-C2-s0](results/phase2/B/P2-C2-s0.json) | cube-single-play-v0 | 4 | 0 | cube-xyz | geometric + 0.25 success stratum | 150000 | 0.92 | 0.94 | 485.4132143430179 | 0.07012864 | 350aea7 | OK |
| B | [P2-C3-s0](results/phase2/B/P2-C3-s0.json) | cube-single-play-v0 | 8 | 0 | cube-xyz | geometric + 0.25 success stratum | 150000 | 0.46 | 0.54 | 505.0620250060456 | 0.071533568 | bfd52d8 | OK |
| C | [P2-P-E08-s1](results/phase2/C/P2-P-E08-s1.json) | pointmaze-medium-navigate-v0 | 8 | 1 | full | geometric | 150000 | 0.68 | 0.84 | 567.6627822929295 | 0.100102144 | fbfa382 | OK |
| C | [P2-P-E08-s2](results/phase2/C/P2-P-E08-s2.json) | pointmaze-medium-navigate-v0 | 8 | 2 | full | geometric | 150000 | 0.86 | 0.88 | 566.8636417259695 | 0.100102144 | d69ed60 | OK |
| C | [P2-P-FQL4-s0](results/phase2/C/P2-P-FQL4-s0.json) | pointmaze-medium-navigate-v0 | 4 | 0 | full | geometric | 150000 | 0.8 | 0.88 | 306.37458104500547 | 0.037202432 | 1591f38 | OK |
| C | [P2-P-FQL4-s1](results/phase2/C/P2-P-FQL4-s1.json) | pointmaze-medium-navigate-v0 | 4 | 1 | full | geometric | 150000 | 0.9 | 0.9 | 306.31358170800377 | 0.037202432 | 72c9a70 | OK |
| C | [P2-P-FQL4-s2](results/phase2/C/P2-P-FQL4-s2.json) | pointmaze-medium-navigate-v0 | 4 | 2 | full | geometric | 150000 | 0.8 | 0.8 | 307.61059310496785 | 0.037202432 | 7a316e3 | OK |
| C | [P2-P-FQL8-s0](results/phase2/C/P2-P-FQL8-s0.json) | pointmaze-medium-navigate-v0 | 8 | 0 | full | geometric | 150000 | 0.58 | 0.86 | 310.00521053699777 | 0.037595648 | 3812dc1 | OK |
| C | [P2-P-FQL8-s1](results/phase2/C/P2-P-FQL8-s1.json) | pointmaze-medium-navigate-v0 | 8 | 1 | full | geometric | 150000 | 0.88 | 0.9 | 309.43366272898857 | 0.037595648 | f19adc8 | OK |
| C | [P2-P-FQL8-s2](results/phase2/C/P2-P-FQL8-s2.json) | pointmaze-medium-navigate-v0 | 8 | 2 | full | geometric | 150000 | 0.64 | 0.68 | 310.13419984001666 | 0.037595648 | 4a19159 | OK |
| C | [P2-P-QF34-s0](results/phase2/C/P2-P-QF34-s0.json) | pointmaze-medium-navigate-v0 | 4 | 0 | full | geometric | 150000 | 0.92 | 0.92 | 298.2918196909595 | 0.034450432 | 7d79e88 | OK |
| C | [P2-P-QF34-s1](results/phase2/C/P2-P-QF34-s1.json) | pointmaze-medium-navigate-v0 | 4 | 1 | full | geometric | 150000 | 0.76 | 0.8 | 299.94973629398737 | 0.034450432 | a715337 | OK |
| C | [P2-P-QF34-s2](results/phase2/C/P2-P-QF34-s2.json) | pointmaze-medium-navigate-v0 | 4 | 2 | full | geometric | 150000 | 0.86 | 0.86 | 298.8709384179674 | 0.034450432 | e590374 | OK |
| C | [P2-P-QF38-s0](results/phase2/C/P2-P-QF38-s0.json) | pointmaze-medium-navigate-v0 | 8 | 0 | full | geometric | 150000 | 0.74 | 0.86 | 301.54927159799263 | 0.034664448 | 3333466 | OK |
| C | [P2-P-QF38-s1](results/phase2/C/P2-P-QF38-s1.json) | pointmaze-medium-navigate-v0 | 8 | 1 | full | geometric | 150000 | 0.72 | 0.86 | 300.7381129320711 | 0.034664448 | 3fa3398 | OK |
| C | [P2-P-QF38-s2](results/phase2/C/P2-P-QF38-s2.json) | pointmaze-medium-navigate-v0 | 8 | 2 | full | geometric | 150000 | 0.92 | 0.92 | 299.03894168906845 | 0.034664448 | f5f1856 | OK |
| C | [P2-P-WM4-s0](results/phase2/C/P2-P-WM4-s0.json) | pointmaze-medium-navigate-v0 | 4 | 0 | full | geometric | 150000 | 0.84 | 1.0 | 448.391855996917 | 0.066710528 | 72733e7 | OK |
| C | [P2-P-WM4-s1](results/phase2/C/P2-P-WM4-s1.json) | pointmaze-medium-navigate-v0 | 4 | 1 | full | geometric | 150000 | 0.98 | 1.0 | 448.5249608029844 | 0.066710528 | cf98ac4 | OK |
| C | [P2-P-WM4-s2](results/phase2/C/P2-P-WM4-s2.json) | pointmaze-medium-navigate-v0 | 4 | 2 | full | geometric | 150000 | 0.92 | 0.92 | 453.3828722020844 | 0.066710528 | 9ae4056 | OK |
| C | [P2-P-WM8-s0](results/phase2/C/P2-P-WM8-s0.json) | pointmaze-medium-navigate-v0 | 8 | 0 | full | geometric | 150000 | 0.64 | 0.9 | 459.3233742809389 | 0.067113984 | bbab663 | OK |
| C | [P2-P-WM8-s1](results/phase2/C/P2-P-WM8-s1.json) | pointmaze-medium-navigate-v0 | 8 | 1 | full | geometric | 150000 | 0.68 | 0.92 | 459.25270821596496 | 0.067113984 | 527e028 | OK |
| C | [P2-P-WM8-s2](results/phase2/C/P2-P-WM8-s2.json) | pointmaze-medium-navigate-v0 | 8 | 2 | full | geometric | 150000 | 0.94 | 0.94 | 459.1046885990072 | 0.067113984 | fca4799 | OK |

### Phase 2 checkpoints and diagnostics

- [A-CFM4-HIT25-s0](results/phase2/A/A-CFM4-HIT25-s0.json) 25000 → 0.14, 50000 → 0.22, 75000 → 0.28, 100000 → 0.28, 125000 → 0.8, 150000 → 0.56.
- [A-CFM4-XYZ-s0](results/phase2/A/A-CFM4-XYZ-s0.json) 25000 → 0.24, 50000 → 0.18, 75000 → 0.18, 100000 → 0.32, 125000 → 0.16, 150000 → 0.24.
- [A-CFM4-s0](results/phase2/A/A-CFM4-s0.json) 25000 → 0.0, 50000 → 0.14, 75000 → 0.2, 100000 → 0.22, 125000 → 0.18, 150000 → 0.2.
- [A-QF3-1-s0](results/phase2/A/A-QF3-1-s0.json) 25000 → 0.44, 50000 → 0.76, 75000 → 0.88, 100000 → 0.88, 125000 → 0.9, 150000 → 0.92.
- [A-QF3-4-s0](results/phase2/A/A-QF3-4-s0.json) 25000 → 0.46, 50000 → 0.68, 75000 → 0.66, 100000 → 0.82, 125000 → 0.9, 150000 → 0.76.
- [P2-C1-s0](results/phase2/B/P2-C1-s0.json) 25000 → 0.68, 50000 → 0.82, 75000 → 0.7, 100000 → 0.72, 125000 → 0.88, 150000 → 0.82.
- [P2-C2-s0](results/phase2/B/P2-C2-s0.json) 25000 → 0.76, 50000 → 0.58, 75000 → 0.94, 100000 → 0.94, 125000 → 0.9, 150000 → 0.92.
- [P2-C3-s0](results/phase2/B/P2-C3-s0.json) 25000 → 0.2, 50000 → 0.18, 75000 → 0.52, 100000 → 0.22, 125000 → 0.54, 150000 → 0.46.
- [P2-P-E08-s1](results/phase2/C/P2-P-E08-s1.json) 25000 → 0.84, 50000 → 0.7, 75000 → 0.56, 100000 → 0.72, 125000 → 0.6, 150000 → 0.68.
- [P2-P-E08-s2](results/phase2/C/P2-P-E08-s2.json) 25000 → 0.62, 50000 → 0.54, 75000 → 0.88, 100000 → 0.8, 125000 → 0.64, 150000 → 0.86.
- [P2-P-FQL4-s0](results/phase2/C/P2-P-FQL4-s0.json) 25000 → 0.64, 50000 → 0.88, 75000 → 0.7, 100000 → 0.68, 125000 → 0.76, 150000 → 0.8.
- [P2-P-FQL4-s1](results/phase2/C/P2-P-FQL4-s1.json) 25000 → 0.6, 50000 → 0.58, 75000 → 0.78, 100000 → 0.8, 125000 → 0.64, 150000 → 0.9.
- [P2-P-FQL4-s2](results/phase2/C/P2-P-FQL4-s2.json) 25000 → 0.4, 50000 → 0.5, 75000 → 0.58, 100000 → 0.62, 125000 → 0.8, 150000 → 0.8.
- [P2-P-FQL8-s0](results/phase2/C/P2-P-FQL8-s0.json) 25000 → 0.68, 50000 → 0.54, 75000 → 0.86, 100000 → 0.66, 125000 → 0.7, 150000 → 0.58.
- [P2-P-FQL8-s1](results/phase2/C/P2-P-FQL8-s1.json) 25000 → 0.7, 50000 → 0.54, 75000 → 0.48, 100000 → 0.58, 125000 → 0.9, 150000 → 0.88.
- [P2-P-FQL8-s2](results/phase2/C/P2-P-FQL8-s2.json) 25000 → 0.56, 50000 → 0.6, 75000 → 0.66, 100000 → 0.68, 125000 → 0.56, 150000 → 0.64.
- [P2-P-QF34-s0](results/phase2/C/P2-P-QF34-s0.json) 25000 → 0.6, 50000 → 0.8, 75000 → 0.7, 100000 → 0.66, 125000 → 0.86, 150000 → 0.92.
- [P2-P-QF34-s1](results/phase2/C/P2-P-QF34-s1.json) 25000 → 0.62, 50000 → 0.7, 75000 → 0.62, 100000 → 0.58, 125000 → 0.8, 150000 → 0.76.
- [P2-P-QF34-s2](results/phase2/C/P2-P-QF34-s2.json) 25000 → 0.68, 50000 → 0.6, 75000 → 0.74, 100000 → 0.84, 125000 → 0.78, 150000 → 0.86.
- [P2-P-QF38-s0](results/phase2/C/P2-P-QF38-s0.json) 25000 → 0.86, 50000 → 0.76, 75000 → 0.68, 100000 → 0.66, 125000 → 0.7, 150000 → 0.74.
- [P2-P-QF38-s1](results/phase2/C/P2-P-QF38-s1.json) 25000 → 0.66, 50000 → 0.48, 75000 → 0.76, 100000 → 0.86, 125000 → 0.8, 150000 → 0.72.
- [P2-P-QF38-s2](results/phase2/C/P2-P-QF38-s2.json) 25000 → 0.6, 50000 → 0.6, 75000 → 0.9, 100000 → 0.92, 125000 → 0.82, 150000 → 0.92.
- [P2-P-WM4-s0](results/phase2/C/P2-P-WM4-s0.json) 25000 → 0.66, 50000 → 0.9, 75000 → 1.0, 100000 → 1.0, 125000 → 0.94, 150000 → 0.84.
- [P2-P-WM4-s1](results/phase2/C/P2-P-WM4-s1.json) 25000 → 0.56, 50000 → 0.82, 75000 → 0.98, 100000 → 0.9, 125000 → 1.0, 150000 → 0.98.
- [P2-P-WM4-s2](results/phase2/C/P2-P-WM4-s2.json) 25000 → 0.68, 50000 → 0.82, 75000 → 0.76, 100000 → 0.78, 125000 → 0.7, 150000 → 0.92.
- [P2-P-WM8-s0](results/phase2/C/P2-P-WM8-s0.json) 25000 → 0.64, 50000 → 0.62, 75000 → 0.76, 100000 → 0.74, 125000 → 0.9, 150000 → 0.64.
- [P2-P-WM8-s1](results/phase2/C/P2-P-WM8-s1.json) 25000 → 0.64, 50000 → 0.92, 75000 → 0.76, 100000 → 0.66, 125000 → 0.88, 150000 → 0.68.
- [P2-P-WM8-s2](results/phase2/C/P2-P-WM8-s2.json) 25000 → 0.6, 50000 → 0.64, 75000 → 0.66, 100000 → 0.66, 125000 → 0.8, 150000 → 0.94.
- [cfm-action-sensitivity](results/phase2/analysis/cfm-action-sensitivity.json)
- [cfm-goal-counterfactual](results/phase2/analysis/cfm-goal-counterfactual.json)
- [cfm-ode-and-execution](results/phase2/analysis/cfm-ode-and-execution.json)
- [chunk-stratification-preflight](results/phase2/analysis/chunk-stratification-preflight.json)
- [fql-teacher-execution](results/phase2/analysis/fql-teacher-execution.json)
- [historical-actor-norms](results/phase2/analysis/historical-actor-norms.json)
- [pointmaze-summary](results/phase2/analysis/pointmaze-summary.json)
- [stage-b-assessment](results/phase2/analysis/stage-b-assessment.json)
- [xyz-cfm-ode-and-execution](results/phase2/analysis/xyz-cfm-ode-and-execution.json)
- [P2-C1-s0](results/phase2/probes/P2-C1-s0.json)
- [P2-C2-s0](results/phase2/probes/P2-C2-s0.json)
- [P2-C3-s0](results/phase2/probes/P2-C3-s0.json)

#### Pure CFM inference

| Euler steps | Execution | Success | Planned chunks | Status |
| --- | --- | --- | --- | --- |
| 1 | replan | 0.34 | 8978 | OK |
| 4 | replan | 0.34 | 8645 | OK |
| 10 | replan | 0.2 | 9214 | OK |
| 20 | replan | 0.18 | 9245 | OK |
| 1 | open-loop | 0.36 | 2159 | OK |
| 4 | open-loop | 0.3 | 2234 | OK |
| 10 | open-loop | 0.28 | 2274 | OK |
| 20 | open-loop | 0.1 | 2390 | OK |

#### FQL behavior teacher inference

| Euler steps | Execution | Success | Planned chunks | Status |
| --- | --- | --- | --- | --- |
| 10 | replan | 0.14 | 9480 | OK |
| 10 | open-loop | 0.18 | 2296 | OK |

#### Cube XYZ CFM inference

| Euler steps | Execution | Success | Planned chunks | Status |
| --- | --- | --- | --- | --- |
| 1 | replan | 0.24 | 8950 | OK |
| 4 | replan | 0.26 | 9037 | OK |
| 10 | replan | 0.28 | 8807 | OK |
| 20 | replan | 0.26 | 9150 | OK |
| 1 | open-loop | 0.3 | 2152 | OK |
| 4 | open-loop | 0.36 | 2212 | OK |
| 10 | open-loop | 0.18 | 2301 | OK |
| 20 | open-loop | 0.24 | 2328 | OK |

#### Actor gradient norms on Phase 1 checkpoints

| Checkpoint | WM | CFM | WM/CFM | Effective WM/CFM |
| --- | --- | --- | --- | --- |
| E05-s0 | 0.0037075551226735115 | 0.5897813141345978 | 0.006631014170125127 | 0.006631014170125127 |
| E05-s0-lambda01 | 0.0036955371033400297 | 0.5905080735683441 | 0.006571004865691066 | 0.0006571005214937031 |
| E08-s0 | 0.0011795658501796424 | 0.5241900980472565 | 0.00217170815449208 | 0.00217170815449208 |

#### Last held-out diagnostic batch

| Run | Update | State MSE 1-step | State MSE H-step | Reward MSE H-step | Action grad p50 / p95 / max | Velocity keep | Ensemble cosine p50 | Direction keep | Mean direction weight | WM/CFM actor norms | Effective WM/CFM | WM–critic cosine |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [P2-C1-s0](results/phase2/B/P2-C1-s0.json) | 150000 | — | 0.00043240623199380934 | 3.0961793527239934e-05 | 0.02453703247010708 / 1.5164421796798706 / 6.863486289978027 | 0.9273437857627869 | 0.8200217485427856 | 1.0 | 1.0 | 0.4628157913684845 | 0.925631582736969 | 0.2776498794555664 |
| [P2-C2-s0](results/phase2/B/P2-C2-s0.json) | 150000 | — | 0.00043240623199380934 | 3.0961793527239934e-05 | 0.02315540425479412 / 1.4948203563690186 / 3.5695056915283203 | 0.932812511920929 | 0.8354988098144531 | 0.875 | 0.5790291428565979 | 0.41190874576568604 | 0.8238174915313721 | 0.4365123212337494 |
| [P2-C3-s0](results/phase2/B/P2-C3-s0.json) | 150000 | — | 0.00038895796751603484 | 0.004014670383185148 | 0.04789874330163002 / 2.2683534622192383 / 7.070950508117676 | 0.905468761920929 | 0.8777495622634888 | 0.8125 | 0.6026832461357117 | 1.5490729808807373 | 3.0981459617614746 | 0.2394028902053833 |
| [P2-P-E08-s1](results/phase2/C/P2-P-E08-s1.json) | 150000 | 1.7526901501696557e-05 | 0.0007639413233846426 | — | 0.031599901616573334 / 0.1380147933959961 / 0.22874103486537933 | 0.572265625 | — | — | — | 0.002778417896479368 | 0.002778417896479368 | 0.8796034455299377 |
| [P2-P-E08-s2](results/phase2/C/P2-P-E08-s2.json) | 150000 | 1.5246617294906173e-05 | 0.0005981541471555829 | — | 0.03380840644240379 / 0.14815138280391693 / 0.6510460376739502 | 0.646484375 | — | — | — | 0.0020902748219668865 | 0.0020902748219668865 | 0.8869140148162842 |
| [P2-P-WM4-s0](results/phase2/C/P2-P-WM4-s0.json) | 150000 | — | 4.657144017983228e-05 | 0.0003492137184366584 | 0.024008050560951233 / 0.05178004875779152 / 2.600665330886841 | 0.751953125 | 0.999183177947998 | 0.984375 | 0.9770705103874207 | 0.46045130491256714 | 0.9209026098251343 | 0.906851589679718 |
| [P2-P-WM4-s1](results/phase2/C/P2-P-WM4-s1.json) | 150000 | — | 2.589778887340799e-05 | 5.2752743613382336e-06 | 0.02412860468029976 / 0.052327144891023636 / 0.16500543057918549 | 0.740234375 | 0.9992784261703491 | 1.0 | 0.9810521602630615 | 0.05168580263853073 | 0.10337160527706146 | 0.8843318819999695 |
| [P2-P-WM4-s2](results/phase2/C/P2-P-WM4-s2.json) | 150000 | — | 6.722836405970156e-05 | 0.0010768236825242639 | 0.024213774129748344 / 0.07254309952259064 / 3.876964569091797 | 0.771484375 | 0.9988158941268921 | 1.0 | 0.9954780340194702 | 1.4303078651428223 | 2.8606157302856445 | 0.9583854675292969 |
| [P2-P-WM8-s0](results/phase2/C/P2-P-WM8-s0.json) | 150000 | — | 5.6391003454336897e-05 | 0.0004300803120713681 | 0.028306175023317337 / 0.09576679766178131 / 2.642561674118042 | 0.748046875 | 0.9989862442016602 | 0.984375 | 0.977934718132019 | 1.5039724111557007 | 3.0079448223114014 | 0.9053605794906616 |
| [P2-P-WM8-s1](results/phase2/C/P2-P-WM8-s1.json) | 150000 | — | 6.734715134371072e-05 | 7.782008469803259e-05 | 0.029588107019662857 / 0.10842897742986679 / 3.0181732177734375 | 0.7578125 | 0.9989932775497437 | 1.0 | 0.9926184415817261 | 0.6779773235321045 | 1.355954647064209 | 0.9136156439781189 |
| [P2-P-WM8-s2](results/phase2/C/P2-P-WM8-s2.json) | 150000 | — | 7.444006041623652e-05 | 0.00020341321942396462 | 0.03173968195915222 / 0.10416468977928162 / 1.0101414918899536 | 0.7607421875 | 0.9990183711051941 | 0.984375 | 0.9798094034194946 | 0.07934557646512985 | 0.1586911529302597 | 0.8901726603507996 |

#### Paired simulator perturbations

| Probe | Exact pairs | Nonzero sparse reward contrasts | Sparse reward ratio median | Critic-tail ratio median | Critic-tail + / 0 / − | Critic-tail denominator support |
| --- | --- | --- | --- | --- | --- | --- |
| [P2-C1-s0](results/phase2/probes/P2-C1-s0.json) | 32 | 2 | 0.0 | 0.5199182870086503 | 21 / 5 / 6 | 32 |
| [P2-C2-s0](results/phase2/probes/P2-C2-s0.json) | 32 | 0 | 0.0 | 0.25073591941589934 | 22 / 5 / 5 | 32 |
| [P2-C3-s0](results/phase2/probes/P2-C3-s0.json) | 32 | 2 | 0.0 | 0.6773767999406455 | 20 / 6 / 6 | 32 |

The critic-tail ratio adds a learned continuation value on the simulator and model endpoints. The sparse-reward column identifies effects measured directly from the simulator reward. The perturbation uses the raw mean gradient; gate-positive and zero-weight strata are descriptive.

### Phase 2 interpretation

- The reported Phase 1 FQL H=4 result of 68% averages three seeds. Its seed-zero deployed actor scored 60%.
- The fixed-checkpoint Euler/execution sweep peaked at 36%. The frozen evaluation compared both first-action replanning and full-chunk open-loop execution.
- The behavioral teacher from the Phase 1 FQL H=4 checkpoint scored 14% with replanning and 18% open-loop at 10 Euler steps. Phase 1 deployed its separate distilled and Q-optimized student.
- The historical reduced-guidance checkpoint had an effective WM/CFM actor-gradient ratio of 0.0006571005214937031 at the median of the held-out probe batches.
- The next Stage A control keeps the current state and native reward and removes Cube goal features other than the target XYZ, consistently across offline training and checkpoint inference.
- The complete fixed-checkpoint XYZ-only CFM inference sweep also peaked at 36%. No tested Euler/execution combination cleared the gate.
- Known-case tests verified chronological H4 chunk flattening, Euler time direction, and first-action extraction.
- Native hindsight success is sparse in the accepted H4 training chunks. The next control changes sampling frequency of genuine first hits at H4 while retaining pure CFM and the same ODE and frozen evaluation.
- The successful repair uses the same XYZ-only encoder as the 24% control. It replaces one quarter of each training chunk batch with same-trajectory hindsight samples that start outside the goal tolerance and achieve their first success at H. Primitive transitions and validation are sampled from the original protocol.
- The paper QF3 §3 controls finished at 92% (H=1) and 76% (H=4) on the original Cube relabeling. They used the shared Twin-Q backbone with alpha=1 and CFM weight=0.5. The Stage B model comparisons use the repaired Cube sampler.
- HIT25 cleared the gate with the standard 10-step, first-action replanning evaluation. The separate inference sweeps do not determine pass status.
- All Stage B variants use three direct ensemble members, a 10,000-update WM warmup, paper velocity clipping at alpha=1, CFM weight 0.5 and WM weight 1.
- The directional gate uses clip((mean pairwise cosine - eta)/(1 - eta), 0, 1) at eta=0.5. C1 and C2 match at H=4; C3 increases H to 8. The registered direct variants use only velocity clipping and the specified directional gate.
- The first-hit enriched Cube sampler is shared by matching Stage B runs. Phase 1 used a different sampler, so Phase 1 contrasts are descriptive.
- C2 gained five successes of 50 over C1 on the shared H=4 setting. This comparison uses one training seed.
- H=8 C3 ended with effective WM/CFM actor-gradient ratio 3.0981459617614746 versus 0.8238174915313721 for H=4 C2. A higher ensemble cosine did not imply higher Cube success.
- C3 paired simulation had median critic-tail ratio 0.6773767999406455 (historical Phase 1 H=8 0.008279042973831007). The comparison changes world-model architecture, actor objective and training data conditioning. The actual sparse reward differed in two of 32 C3 pairs.
- C2 reached higher evaluation success than C1, while its median critic-tail ratio was lower. Interpret the probe and learned policy metrics separately.
- PointMaze uses the original official offline splits, full goal observations, geometric relabeling and no Cube success stratification for every method.
- The six matched variants use seeds 0, 1 and 2 at H=4 or H=8. The original autoregressive E08 contributes two new seeds and its historical Phase 1 seed-0 measurement.
- All Stage C runs use 150,000 updates, batch size 256, ten Euler steps and checkpoints at 25,000-update intervals.
- Stage A debugging and the sampler repair extended beyond the nominal 15-minute sanity window. The fixed-checkpoint inference sweeps and separate Cube repair trials are recorded above.
- Every PointMaze training seed reuses the same 50 frozen evaluation starts. The pooled counts and per-seed differences are descriptive.
- Stage C compares the full Direct-Chunk and gate configuration against horizon-matched baselines. The effect of changing the gate alone is measured only by the Cube H=4 C1/C2 comparison.
- The original E08 comparison changes the actor gradient and world model jointly. Its seed-zero record is from Phase 1.

## Phase 1 Archive

### WM-QF3 experiment log

Cube three-seed final success was 102/150 for FQL H=4, 45/150 for the endpoint-mask QF3 H=4, 25/150 for E08 and 18/150 for E04. These results support holding further Cube scaling of the current WM implementation. On PointMaze seed 0, FQL was 40/50, QF3 was 34/50, E08 was 42/50 and E04 was 39/50. The PointMaze result supports a focused replication. [Protocol record](results/protocol_status.json)

[Cube seed-zero learning curves](results/figures/cube-offline-curves.pdf)

#### 1. System & Environment Summary

- Host `5090gpu-edge-11`. GPU NVIDIA GeForce RTX 5090 with 32607 MiB reported by `nvidia-smi`. [System probe](results/system.json)
- Python 3.12.13, PyTorch 2.7.1+cu128, CUDA runtime 12.8, NVIDIA driver 570.153.02.
- Packages `gymnasium==1.4.0`, `mujoco==4.1.0`, `numpy==2.5.5`, `ogbench==1.2.2`.
- Offline OGBench uses the official train and validation splits and geometric future goals from the same trajectory. The relabeled reward is 1 on the task's native geometric success in the next state and 0 otherwise. Dense HalfCheetah uses native online rewards. The frozen harness evaluates 50 seeded episodes per checkpoint on either task. [OGBench protocol](https://github.com/seohongpark/ogbench#usage-for-offline-goal-conditioned-rl)
- Offline chunk batches stay within physical episodes and the first relabeled goal hit. Dense online replay holds out complete episodes. The new actor, TD critic and bootstrap policy use the same action horizon within each variant.
- Repository HEAD at report generation `e6a85c6`. The log's own subsequent commit is outside this snapshot. The run rows use the hashes captured by training.
- The official Cube train and validation archives passed CRC and SHA-256 checks. [Cube manifest](results/validation/offline-dataset.json)
- The official PointMaze archives were downloaded on Mac, checksum-verified, and uploaded to the server. [PointMaze manifest](results/validation/pointmaze-offline-dataset.json)
- `cube-single-play-v0` budget per run in gradient updates 150000.
- `pointmaze-medium-navigate-v0` budget per run in gradient updates 150000.
- Smoke `cube-single-play-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [fql-h1](results/smoke/fql-h1.json)
- Smoke `cube-single-play-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [qf3-checkpoint-eval](results/smoke/qf3-checkpoint-eval.json)
- Smoke `cube-single-play-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [qf3-h1](results/smoke/qf3-h1.json)
- Smoke `cube-single-play-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [random-cube](results/smoke/random-cube.json)
- Smoke `pointmaze-medium-navigate-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [random-pointmaze](results/smoke/random-pointmaze.json)
- Smoke `cube-single-play-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [wm_qf3-h4](results/smoke/wm_qf3-h4.json)
- Smoke `cube-single-play-v0` over 50 episodes recorded mean return 0.0 and success 0.0. [wm_qf3-h8](results/smoke/wm_qf3-h8.json)

#### 2. Master Results Table

##### Final success by training seed

| Task | Configuration | Seed 0 | Seed 1 | Seed 2 | Seed 1–2 mean |
| --- | --- | --- | --- | --- | --- |
| cube | E01-chunk | 60.0% | 74.0% | 70.0% | 72.0% |
| cube | E02-chunk | 22.0% | 22.0% | 46.0% | 34.0% |
| cube | E08 | 14.0% | 20.0% | 16.0% | 18.0% |
| cube | E04 | 8.0% | 8.0% | 20.0% | 14.0% |
| pointmaze | E01-chunk | 80.0% | — | — | — |
| pointmaze | E02-chunk | 68.0% | — | — | — |
| pointmaze | E08 | 84.0% | — | — | — |
| pointmaze | E04 | 78.0% | — | — | — |

Training seeds 1 and 2 are the Cube follow-up after selection on seed 0. A single PointMaze seed is exploratory. [Raw summary](results/validation/offline-follow-up.json)

The separate E05 reduced-guidance trial recorded status `OK`. Best and final success were 20.0% and 4.0%. The original E05 run recorded 22.0% best and 6.0% final.

| Run ID | Git Hash | Task | Algo & Key Config | Seed | Final Return / Success | Best Return | Wall Time (min) | Peak VRAM (GB) | Status (OK/NaN/Timeout) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [E01-s0](results/offline/cube-single-play-v0/E01-s0.json) | 5b56037 | cube-single-play-v0 | FQL (H=1) | 0 | 0.68 / 0.68 | 0.76 | 5.551 | 0.038337536 | OK |
| [E01-chunk-s0](results/offline/cube-single-play-v0/E01-chunk-s0.json) | d781bb6 | cube-single-play-v0 | FQL (H=4) | 0 | 0.6 / 0.6 | 0.7 | 5.789 | 0.0396416 | OK |
| [E01-chunk-s1](results/offline/cube-single-play-v0/E01-chunk-s1.json) | 754e830 | cube-single-play-v0 | FQL (H=4) | 1 | 0.74 / 0.74 | 0.74 | 5.760 | 0.0396416 | OK |
| [E01-chunk-s2](results/offline/cube-single-play-v0/E01-chunk-s2.json) | 152b5a6 | cube-single-play-v0 | FQL (H=4) | 2 | 0.7 / 0.7 | 0.7 | 5.811 | 0.0396416 | OK |
| [E02-s0](results/offline/cube-single-play-v0/E02-s0.json) | d01a537 | cube-single-play-v0 | QF3 (H=1, δ=0.3) | 0 | 0.6 / 0.6 | 0.6 | 5.214 | 0.035294208 | OK |
| [E02-chunk-s0](results/offline/cube-single-play-v0/E02-chunk-s0.json) | 8e424db | cube-single-play-v0 | QF3 (H=4, δ=0.3) | 0 | 0.22 / 0.22 | 0.22 | 5.501 | 0.03621888 | OK |
| [E02-chunk-s1](results/offline/cube-single-play-v0/E02-chunk-s1.json) | 5c53682 | cube-single-play-v0 | QF3 (H=4, δ=0.3) | 1 | 0.22 / 0.22 | 0.22 | 5.487 | 0.03621888 | OK |
| [E02-chunk-s2](results/offline/cube-single-play-v0/E02-chunk-s2.json) | 176c1b7 | cube-single-play-v0 | QF3 (H=4, δ=0.3) | 2 | 0.46 / 0.46 | 0.46 | 5.482 | 0.03621888 | OK |
| [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) | e79bd78 | cube-single-play-v0 | WM-QF3 (H=4, δ=—, c=—, τ min=0.0, λ=1.0, WM warmup=10000) | 0 | 0.06 / 0.06 | 0.2 | 9.045 | 0.084045312 | OK |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) | fd8a0bd | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=—, τ min=0.0, λ=1.0, WM warmup=10000) | 0 | 0.08 / 0.08 | 0.24 | 9.050 | 0.084045312 | OK |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) | 855ce71 | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=—, τ min=0.0, λ=1.0, WM warmup=10000) | 1 | 0.08 / 0.08 | 0.18 | 9.010 | 0.084045312 | OK |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) | 3f1f02a | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=—, τ min=0.0, λ=1.0, WM warmup=10000) | 2 | 0.2 / 0.2 | 0.3 | 9.034 | 0.084045312 | OK |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) | 0617a3c | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=10.0, τ min=0.0, λ=1.0, WM warmup=10000) | 0 | 0.06 / 0.06 | 0.22 | 9.094 | 0.084045312 | OK |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) | 4a98e1d | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=10.0, τ min=0.0, λ=0.1, WM warmup=10000) | 0 | 0.04 / 0.04 | 0.2 | 9.098 | 0.084045312 | OK |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) | 8d87207 | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=3.0, τ min=0.0, λ=1.0, WM warmup=10000) | 0 | 0.02 / 0.02 | 0.2 | 9.101 | 0.084045312 | OK |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) | bb6c230 | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=10.0, τ min=0.5, λ=1.0, WM warmup=10000) | 0 | 0.06 / 0.06 | 0.2 | 9.099 | 0.084045312 | OK |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) | 603eeba | cube-single-play-v0 | WM-QF3 (H=8, δ=0.3, c=10.0, τ min=0.5, λ=1.0, WM warmup=10000) | 0 | 0.14 / 0.14 | 0.14 | 10.292 | 0.104082944 | OK |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) | 09618e0 | cube-single-play-v0 | WM-QF3 (H=8, δ=0.3, c=10.0, τ min=0.5, λ=1.0, WM warmup=10000) | 1 | 0.2 / 0.2 | 0.2 | 10.284 | 0.104082944 | OK |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) | 7953aa8 | cube-single-play-v0 | WM-QF3 (H=8, δ=0.3, c=10.0, τ min=0.5, λ=1.0, WM warmup=10000) | 2 | 0.16 / 0.16 | 0.18 | 10.277 | 0.104082944 | OK |
| [E01-chunk-s0](results/offline/pointmaze-medium-navigate-v0/E01-chunk-s0.json) | d4c6539 | pointmaze-medium-navigate-v0 | FQL (H=4) | 0 | 0.8 / 0.8 | 0.88 | 5.099 | 0.037202432 | OK |
| [E02-chunk-s0](results/offline/pointmaze-medium-navigate-v0/E02-chunk-s0.json) | 7ad9f21 | pointmaze-medium-navigate-v0 | QF3 (H=4, δ=0.3) | 0 | 0.68 / 0.68 | 0.8 | 4.997 | 0.034458112 | OK |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) | b132a01 | pointmaze-medium-navigate-v0 | WM-QF3 (H=4, δ=0.3, c=—, τ min=0.0, λ=1.0, WM warmup=10000) | 0 | 0.78 / 0.78 | 0.94 | 8.251 | 0.080838144 | OK |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) | 0a0c66c | pointmaze-medium-navigate-v0 | WM-QF3 (H=8, δ=0.3, c=10.0, τ min=0.5, λ=1.0, WM warmup=10000) | 0 | 0.84 / 0.84 | 0.84 | 9.438 | 0.100081152 | OK |

Wall time is converted from saved seconds and truncated to three decimal places. Peak VRAM is PyTorch peak allocated memory in decimal GB. Missing measurements are shown as `—`. Run links contain the raw values.

#### 3. Diagnostic Signals Table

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
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 5000 | 0.0017445723060518503 | 0.0069442614912986755 | 0.03952350094914436 / 0.20837263762950897 / 0.7232787609100342 | 0.90625 | 0.0 | 0.5169899463653564 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 10000 | 0.0016780589940026402 | 0.004630533512681723 | 0.019383832812309265 / 0.5185522437095642 / 2.0604236125946045 | 0.905468761920929 | 0.0 | 0.3961801826953888 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 15000 | 0.0008097494719550014 | 0.0037935052532702684 | 0.023289548233151436 / 0.6905708909034729 / 5.259402275085449 | 0.9507812857627869 | 0.0 | 0.42790019512176514 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 20000 | 0.00048256097943522036 | 0.003927355632185936 | 0.018480662256479263 / 0.5471665263175964 / 0.8938387632369995 | 0.926562488079071 | 0.0 | 0.5264060497283936 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 25000 | 0.0005123653099872172 | 0.002504979493096471 | 0.01709289848804474 / 0.3990757465362549 / 1.448634386062622 | 0.94921875 | 0.0 | 0.5305570363998413 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 30000 | 0.0005368067650124431 | 0.002086206106469035 | 0.015219655819237232 / 0.7432336211204529 / 1.3343287706375122 | 0.9554687738418579 | 0.0 | 0.48860692977905273 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 35000 | 0.0006659150822088122 | 0.0021088067442178726 | 0.013303598389029503 / 0.5245283246040344 / 1.1815786361694336 | 0.94140625 | 0.0 | 0.44682636857032776 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 40000 | 0.0006512545514851809 | 0.0022187787108123302 | 0.014144674874842167 / 0.6196876168251038 / 3.5988826751708984 | 0.9398437738418579 | 0.0 | 0.3910203278064728 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 45000 | 0.0006085237837396562 | 0.0014321650378406048 | 0.0150089580565691 / 0.3548186123371124 / 3.226419448852539 | 0.960156261920929 | 0.0 | 0.4464792311191559 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 50000 | 0.0005301262717694044 | 0.0018131234683096409 | 0.014431818388402462 / 0.15857349336147308 / 0.7207809686660767 | 0.956250011920929 | 0.0 | 0.15488794445991516 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 55000 | 0.0010063115041702986 | 0.001236987067386508 | 0.01254554744809866 / 0.39934271574020386 / 1.4863770008087158 | 0.9671875238418579 | 0.0 | 0.3461991250514984 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 60000 | 0.000437398673966527 | 0.0016419506864622235 | 0.013667459599673748 / 0.8061442375183105 / 2.5016446113586426 | 0.964062511920929 | 0.0 | 0.40375322103500366 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 65000 | 0.0003491408715490252 | 0.0014728069072589278 | 0.011523745022714138 / 0.6711071729660034 / 4.1938982009887695 | 0.956250011920929 | 0.0 | 0.22967685759067535 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 70000 | 0.0005410881130956113 | 0.001479375408962369 | 0.010663291439414024 / 0.36589857935905457 / 1.6564992666244507 | 0.949999988079071 | 0.0 | 0.47386690974235535 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 75000 | 0.0003988835378549993 | 0.0014640343142673373 | 0.012611729092895985 / 0.893074631690979 / 3.778181791305542 | 0.9742187857627869 | 0.0 | 0.4094506502151489 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 80000 | 0.0006063240580260754 | 0.0014589469647035003 | 0.011585884727537632 / 0.3342926800251007 / 5.094472885131836 | 0.921875 | 0.0 | 0.3986346125602722 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 85000 | 0.0005857551004737616 | 0.0011645546182990074 | 0.011696681380271912 / 0.2412872463464737 / 2.301860809326172 | 0.948437511920929 | 0.0 | 0.3475840389728546 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 90000 | 0.000518187356647104 | 0.0011475648498162627 | 0.010224011726677418 / 0.8678672313690186 / 2.1993825435638428 | 0.971875011920929 | 0.0 | 0.28289785981178284 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 95000 | 0.0003767608432099223 | 0.0015401779673993587 | 0.013203263282775879 / 0.8608497381210327 / 3.985940933227539 | 0.967968761920929 | 0.0 | 0.5187118649482727 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 100000 | 0.0003134988364763558 | 0.0013153948821127415 | 0.015360117889940739 / 0.3417002260684967 / 0.6170746088027954 | 0.9507812857627869 | 0.0 | 0.30593305826187134 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 105000 | 0.00024665455566719174 | 0.0012558095622807741 | 0.012530631385743618 / 0.4489481449127197 / 0.9776912927627563 | 0.956250011920929 | 0.0 | 0.27561017870903015 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 110000 | 0.0006178870098665357 | 0.001072689308784902 | 0.01279621385037899 / 0.6908725500106812 / 4.68046760559082 | 0.9585937857627869 | 0.0 | 0.2973816394805908 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 115000 | 0.00031221110839396715 | 0.0009274327894672751 | 0.011016041040420532 / 0.33748844265937805 / 1.118796944618225 | 0.9632812738418579 | 0.0 | 0.34861528873443604 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 120000 | 0.0003163634683005512 | 0.0010748497443273664 | 0.016475863754749298 / 0.2754230201244354 / 2.43859601020813 | 0.971875011920929 | 0.0 | 0.4537184238433838 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 125000 | 0.00033174382406286895 | 0.0010161177488043904 | 0.010306701064109802 / 1.3685166835784912 / 3.1497461795806885 | 0.936718761920929 | 0.0 | 0.22212359309196472 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 130000 | 0.00032292280229739845 | 0.0011685341596603394 | 0.015139545314013958 / 0.2806776762008667 / 3.5572140216827393 | 0.949999988079071 | 0.0 | 0.38383758068084717 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 135000 | 0.0004388614615891129 | 0.0010466480161994696 | 0.011454015970230103 / 1.032999038696289 / 2.8313400745391846 | 0.9625000357627869 | 0.0 | 0.3114769756793976 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 140000 | 0.0003825495659839362 | 0.000986654544249177 | 0.010902943089604378 / 0.12448225915431976 / 4.798835754394531 | 0.957812488079071 | 0.0 | 0.21241173148155212 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 145000 | 0.0003197795304004103 | 0.000883562199305743 | 0.01199321635067463 / 1.033077597618103 / 1.9680404663085938 | 0.94921875 | 0.0 | 0.3243716061115265 |
| [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at update 150000 | 0.0002833541657309979 | 0.0011709420941770077 | 0.016525913029909134 / 1.0246509313583374 / 2.115861415863037 | 0.9703125357627869 | 0.0 | 0.3670399785041809 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 5000 | 0.0019325216999277472 | 0.007498080376535654 | 0.03971748426556587 / 0.22427955269813538 / 1.3812974691390991 | 0.9140625 | 0.0 | 0.49423253536224365 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 10000 | 0.0018473565578460693 | 0.005078247748315334 | 0.019320115447044373 / 0.6250265836715698 / 2.230517864227295 | 0.90234375 | 0.0 | 0.37892162799835205 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 15000 | 0.0008613993995822966 | 0.004026308190077543 | 0.01966739445924759 / 2.0831310749053955 / 2.5933353900909424 | 0.9453125 | 0.0 | 0.4220117926597595 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 20000 | 0.0005222174804657698 | 0.00394463911652565 | 0.015128418803215027 / 0.7287963628768921 / 1.6703112125396729 | 0.9164062738418579 | 0.0 | 0.3323158025741577 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 25000 | 0.0004659303813241422 | 0.0022420622408390045 | 0.014832028187811375 / 0.3922528326511383 / 2.9745256900787354 | 0.9515625238418579 | 0.0 | 0.5355203151702881 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 30000 | 0.0005722144851461053 | 0.0023229268845170736 | 0.014601501636207104 / 0.6956722140312195 / 2.5657546520233154 | 0.936718761920929 | 0.0 | 0.49126672744750977 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 35000 | 0.0006107845110818744 | 0.002147459425032139 | 0.012206798419356346 / 0.642028272151947 / 1.5204122066497803 | 0.9632812738418579 | 0.0 | 0.4320329427719116 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 40000 | 0.0006500775343738496 | 0.002276450162753463 | 0.014141394756734371 / 0.3115183711051941 / 0.6509215831756592 | 0.934374988079071 | 0.0 | 0.4508028030395508 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 45000 | 0.0006346713635139167 | 0.0015004033921286464 | 0.012437460012733936 / 0.7577172517776489 / 4.202583312988281 | 0.942187488079071 | 0.0 | 0.4563710689544678 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 50000 | 0.000519982713740319 | 0.0018108927179127932 | 0.01175743155181408 / 0.14739073812961578 / 1.0540469884872437 | 0.956250011920929 | 0.0 | 0.24112659692764282 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 55000 | 0.00099360931199044 | 0.0015578976599499583 | 0.012016122229397297 / 0.21657370030879974 / 0.6363161206245422 | 0.9585937857627869 | 0.0 | 0.43609100580215454 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 60000 | 0.0004687740874942392 | 0.001708424068056047 | 0.013576218858361244 / 1.1440179347991943 / 1.8323322534561157 | 0.952343761920929 | 0.0 | 0.36424756050109863 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 65000 | 0.0003840838326141238 | 0.001463580410927534 | 0.016335386782884598 / 0.7373371124267578 / 3.5549635887145996 | 0.9476562738418579 | 0.0 | 0.513191819190979 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 70000 | 0.0006144617800600827 | 0.0014272710541263223 | 0.0096284169703722 / 0.37803003191947937 / 1.1551744937896729 | 0.9609375 | 0.0 | 0.4165768325328827 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 75000 | 0.0004362989275250584 | 0.001535568735562265 | 0.011012922041118145 / 0.9229498505592346 / 5.16467809677124 | 0.9664062857627869 | 0.0 | 0.33026427030563354 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 80000 | 0.0005102109862491488 | 0.0015600702026858926 | 0.01272405032068491 / 0.368754506111145 / 2.7972662448883057 | 0.94140625 | 0.0 | 0.49421244859695435 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 85000 | 0.0006563763599842787 | 0.001089284080080688 | 0.011017651297152042 / 0.26967430114746094 / 4.115486145019531 | 0.946093738079071 | 0.0 | 0.3745075464248657 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 90000 | 0.00048380708904005587 | 0.0012807522434741259 | 0.010923128575086594 / 1.2367066144943237 / 3.5764856338500977 | 0.9585937857627869 | 0.0 | 0.23464155197143555 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 95000 | 0.0002888253366108984 | 0.0011771932477131486 | 0.013071306049823761 / 1.2195590734481812 / 3.802553415298462 | 0.956250011920929 | 0.0 | 0.16265083849430084 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 100000 | 0.0003205010143574327 | 0.0013189816381782293 | 0.013711169362068176 / 0.5077210068702698 / 5.723881244659424 | 0.946093738079071 | 0.0 | 0.15793508291244507 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 105000 | 0.0002752648142632097 | 0.0010600117966532707 | 0.012317853048443794 / 0.4690268337726593 / 1.8821370601654053 | 0.956250011920929 | 0.0 | 0.23357129096984863 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 110000 | 0.0007646786398254335 | 0.0012117086444050074 | 0.012343626469373703 / 1.8409709930419922 / 4.231198310852051 | 0.95703125 | 0.0 | 0.24462822079658508 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 115000 | 0.0002554745296947658 | 0.0008887451258487999 | 0.01355839055031538 / 0.3343890607357025 / 2.8401544094085693 | 0.960156261920929 | 0.0 | 0.3814904987812042 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 120000 | 0.0003348626778461039 | 0.0009796309750527143 | 0.012921331450343132 / 0.5908278226852417 / 1.5310020446777344 | 0.964062511920929 | 0.0 | 0.40626195073127747 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 125000 | 0.0002917641249950975 | 0.0009517619619145989 | 0.011109814047813416 / 0.6228064894676208 / 4.933401107788086 | 0.9296875 | 0.0 | 0.24287208914756775 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 130000 | 0.00034063897328451276 | 0.001055111177265644 | 0.02080105058848858 / 1.2229653596878052 / 4.215267181396484 | 0.9585937857627869 | 0.0 | 0.2854958772659302 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 135000 | 0.0004800183232873678 | 0.0009529913659207523 | 0.014061297290027142 / 0.507989227771759 / 4.911135673522949 | 0.953906238079071 | 0.0 | 0.25293415784835815 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 140000 | 0.0003672735474538058 | 0.0008890128810890019 | 0.014306368306279182 / 0.16926811635494232 / 0.8054385781288147 | 0.96484375 | 0.0 | 0.16276276111602783 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 145000 | 0.0003014102694578469 | 0.0007514807512052357 | 0.009560490027070045 / 0.2968549430370331 / 1.6401926279067993 | 0.9664062857627869 | 0.0 | 0.13681337237358093 |
| [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at update 150000 | 0.00030490776407532394 | 0.0012153421994298697 | 0.016866130754351616 / 1.154054880142212 / 2.4822049140930176 | 0.9625000357627869 | 0.0 | 0.17421238124370575 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 5000 | 0.0018327140714973211 | 0.007115652784705162 | 0.03562670946121216 / 0.22832195460796356 / 1.598148226737976 | 0.92578125 | 0.0 | 0.47221890091896057 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 10000 | 0.0019746627658605576 | 0.004541399423032999 | 0.01618778333067894 / 0.554009199142456 / 3.4632041454315186 | 0.910937488079071 | 0.0 | 0.3952537178993225 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 15000 | 0.0008808554848656058 | 0.0037752860225737095 | 0.019167324528098106 / 0.47284331917762756 / 3.4324898719787598 | 0.949999988079071 | 0.0 | 0.31859859824180603 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 20000 | 0.0005519848200492561 | 0.004198099486529827 | 0.016193801537156105 / 0.8836576342582703 / 1.304893970489502 | 0.946093738079071 | 0.0 | 0.33579960465431213 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 25000 | 0.0005209975643083453 | 0.0022645071148872375 | 0.012966602109372616 / 0.5449880957603455 / 3.6800036430358887 | 0.9476562738418579 | 0.0 | 0.5653760433197021 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 30000 | 0.000510871410369873 | 0.0023287166841328144 | 0.01732531562447548 / 0.6416602730751038 / 2.9445931911468506 | 0.944531261920929 | 0.0 | 0.42893004417419434 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 35000 | 0.0007427497184835374 | 0.0021918462589383125 | 0.01818704977631569 / 0.7830904126167297 / 1.0673401355743408 | 0.9359375238418579 | 0.0 | 0.3240867853164673 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 40000 | 0.0006847578333690763 | 0.002423464087769389 | 0.01362104807049036 / 0.4562643766403198 / 3.7353246212005615 | 0.9296875 | 0.0 | 0.38153237104415894 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 45000 | 0.000705123005900532 | 0.0016848280793055892 | 0.014465435408055782 / 0.3686283230781555 / 2.9851150512695312 | 0.9468750357627869 | 0.0 | 0.4603126645088196 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 50000 | 0.0005177692510187626 | 0.0020186544861644506 | 0.017239397391676903 / 0.14561761915683746 / 1.1794270277023315 | 0.9375 | 0.0 | 0.20224149525165558 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 55000 | 0.0010823007905855775 | 0.0013997730566188693 | 0.01649130880832672 / 0.15686412155628204 / 0.7945988178253174 | 0.9437500238418579 | 0.0 | 0.4755702018737793 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 60000 | 0.00048713095020502806 | 0.0016431850381195545 | 0.019255435094237328 / 0.5633646845817566 / 2.9954469203948975 | 0.9546875357627869 | 0.0 | 0.41250115633010864 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 65000 | 0.0003710133896674961 | 0.0014670375967398286 | 0.015171504579484463 / 0.9562484622001648 / 5.5984930992126465 | 0.95703125 | 0.0 | 0.30471932888031006 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 70000 | 0.0005164775066077709 | 0.0014782958896830678 | 0.011946313083171844 / 0.23398451507091522 / 3.6137123107910156 | 0.9554687738418579 | 0.0 | 0.470630019903183 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 75000 | 0.00042973822564817965 | 0.0014651400269940495 | 0.017485730350017548 / 0.9444679617881775 / 3.2017147541046143 | 0.953906238079071 | 0.0 | 0.5471937656402588 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 80000 | 0.0005246365326456726 | 0.0015921923331916332 | 0.01328810304403305 / 0.7393958568572998 / 2.2800397872924805 | 0.9398437738418579 | 0.0 | 0.3416791260242462 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 85000 | 0.0006969013484194875 | 0.0011657276190817356 | 0.01220267079770565 / 0.3547976016998291 / 3.6110119819641113 | 0.953125 | 0.0 | 0.3980405926704407 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 90000 | 0.0005615801783278584 | 0.001256719813682139 | 0.01151591632515192 / 0.4666518270969391 / 4.148978233337402 | 0.969531238079071 | 0.0 | 0.3325817883014679 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 95000 | 0.0003318057570140809 | 0.0014129981864243746 | 0.016678856685757637 / 0.9279895424842834 / 5.466843128204346 | 0.94921875 | 0.0 | 0.5103560090065002 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 100000 | 0.00033004613942466676 | 0.001442834036424756 | 0.015414941124618053 / 0.7316829562187195 / 2.0587034225463867 | 0.942187488079071 | 0.0 | 0.16174949705600739 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 105000 | 0.00033789323060773313 | 0.0013516173930838704 | 0.011803850531578064 / 0.6005882620811462 / 2.7495782375335693 | 0.960156261920929 | 0.0 | 0.3673930764198303 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 110000 | 0.0009216085309162736 | 0.0013810076052322984 | 0.014646642841398716 / 1.1090757846832275 / 4.705997943878174 | 0.960156261920929 | 0.0 | 0.3918663263320923 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 115000 | 0.00030664188670925796 | 0.0011417074128985405 | 0.009993326850235462 / 0.37704646587371826 / 2.360243082046509 | 0.9710937738418579 | 0.0 | 0.3229515254497528 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 120000 | 0.00028854329138994217 | 0.0011610634392127395 | 0.015433150343596935 / 0.17265522480010986 / 2.294649362564087 | 0.9609375 | 0.0 | 0.45328670740127563 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 125000 | 0.0003214346361346543 | 0.0009695248445495963 | 0.01135602593421936 / 0.6822298169136047 / 3.6404080390930176 | 0.918749988079071 | 0.0 | 0.4294174611568451 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 130000 | 0.0003079035668633878 | 0.0011924810241907835 | 0.014145289547741413 / 0.5738528966903687 / 0.9832648038864136 | 0.95703125 | 0.0 | 0.2687820792198181 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 135000 | 0.0003488358634058386 | 0.0009887272026389837 | 0.01102999784052372 / 1.3505769968032837 / 3.806757926940918 | 0.973437488079071 | 0.0 | 0.38934940099716187 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 140000 | 0.00038339325692504644 | 0.0011228937655687332 | 0.009967008605599403 / 0.13172627985477448 / 0.9882454872131348 | 0.9476562738418579 | 0.0 | 0.46882468461990356 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 145000 | 0.0003515036660246551 | 0.000761401723138988 | 0.010584603995084763 / 0.4101771414279938 / 1.1598714590072632 | 0.946093738079071 | 0.0 | 0.4872848689556122 |
| [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at update 150000 | 0.00030366439023055136 | 0.0012317259097471833 | 0.017296716570854187 / 1.0307143926620483 / 3.713724136352539 | 0.9593750238418579 | 0.0 | 0.3639833927154541 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 5000 | 0.0017445723060518503 | 0.0069442614912986755 | 0.03952350094914436 / 0.20837263762950897 / 0.7232787609100342 | 0.90625 | 0.015625 | 0.5169899463653564 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 10000 | 0.0016780589940026402 | 0.004630533512681723 | 0.019383832812309265 / 0.5185522437095642 / 2.0604236125946045 | 0.905468761920929 | 0.125 | 0.3961801826953888 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 15000 | 0.0008097494719550014 | 0.0037935052532702684 | 0.023305362090468407 / 0.6875130534172058 / 5.253952503204346 | 0.9507812857627869 | 0.140625 | 0.4173538088798523 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 20000 | 0.00048256097943522036 | 0.003927355632185936 | 0.018452543765306473 / 0.5772572159767151 / 0.894970178604126 | 0.926562488079071 | 0.1875 | 0.5259143114089966 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 25000 | 0.0005123653099872172 | 0.002504979493096471 | 0.01679823361337185 / 0.3982682526111603 / 1.2454129457473755 | 0.94921875 | 0.109375 | 0.5307048559188843 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 30000 | 0.0005368067650124431 | 0.002086206106469035 | 0.015083268284797668 / 0.7357338666915894 / 1.2239407300949097 | 0.9546875357627869 | 0.109375 | 0.491281658411026 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 35000 | 0.0006659150822088122 | 0.0021088067442178726 | 0.013156721368432045 / 0.5154979228973389 / 1.170556902885437 | 0.940625011920929 | 0.15625 | 0.44870853424072266 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 40000 | 0.0006512545514851809 | 0.0022187787108123302 | 0.014215374365448952 / 0.487569659948349 / 3.043335199356079 | 0.9398437738418579 | 0.109375 | 0.3950609862804413 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 45000 | 0.0006085237837396562 | 0.0014321650378406048 | 0.014985398389399052 / 0.3222709596157074 / 3.6285336017608643 | 0.9585937857627869 | 0.109375 | 0.4482744038105011 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 50000 | 0.0005301262717694044 | 0.0018131234683096409 | 0.013644280843436718 / 0.1559506058692932 / 0.6887950897216797 | 0.95703125 | 0.078125 | 0.1525491327047348 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 55000 | 0.0010063115041702986 | 0.001236987067386508 | 0.012406201101839542 / 0.4454498291015625 / 1.5038845539093018 | 0.9664062857627869 | 0.09375 | 0.3483823835849762 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 60000 | 0.000437398673966527 | 0.0016419506864622235 | 0.014012881554663181 / 0.753827691078186 / 0.9441606402397156 | 0.9625000357627869 | 0.140625 | 0.40164798498153687 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 65000 | 0.0003491408715490252 | 0.0014728069072589278 | 0.01164707075804472 / 0.7013121247291565 / 2.8881778717041016 | 0.956250011920929 | 0.15625 | 0.21586595475673676 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 70000 | 0.0005410881130956113 | 0.001479375408962369 | 0.01073720958083868 / 0.34856918454170227 / 3.67494797706604 | 0.9507812857627869 | 0.109375 | 0.4657658636569977 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 75000 | 0.0003988835378549993 | 0.0014640343142673373 | 0.012619412504136562 / 0.6766590476036072 / 1.6105196475982666 | 0.9742187857627869 | 0.09375 | 0.4122656583786011 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 80000 | 0.0006063240580260754 | 0.0014589469647035003 | 0.010978331789374352 / 0.31860020756721497 / 5.189794063568115 | 0.922656238079071 | 0.125 | 0.38342246413230896 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 85000 | 0.0005857551004737616 | 0.0011645546182990074 | 0.010738511569797993 / 0.3400847315788269 / 3.3171420097351074 | 0.94921875 | 0.15625 | 0.34899166226387024 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 90000 | 0.000518187356647104 | 0.0011475648498162627 | 0.010053250938653946 / 0.8447470664978027 / 4.041232585906982 | 0.97265625 | 0.109375 | 0.2767716944217682 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 95000 | 0.0003767608432099223 | 0.0015401779673993587 | 0.012999799102544785 / 0.837797999382019 / 4.013319969177246 | 0.9671875238418579 | 0.171875 | 0.5104935169219971 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 100000 | 0.0003134988364763558 | 0.0013153948821127415 | 0.015458895824849606 / 0.293802946805954 / 0.6065746545791626 | 0.9515625238418579 | 0.125 | 0.29156970977783203 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 105000 | 0.00024665455566719174 | 0.0012558095622807741 | 0.010848687961697578 / 0.4180689752101898 / 1.0878238677978516 | 0.9554687738418579 | 0.125 | 0.2690415382385254 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 110000 | 0.0006178870098665357 | 0.001072689308784902 | 0.011971453204751015 / 0.7005592584609985 / 4.682066440582275 | 0.9554687738418579 | 0.15625 | 0.2841815948486328 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 115000 | 0.00031221110839396715 | 0.0009274327894672751 | 0.010481562465429306 / 0.34496012330055237 / 1.1685808897018433 | 0.9632812738418579 | 0.140625 | 0.35560476779937744 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 120000 | 0.0003163634683005512 | 0.0010748497443273664 | 0.016382692381739616 / 0.2810256779193878 / 1.9741498231887817 | 0.9703125357627869 | 0.140625 | 0.458002507686615 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 125000 | 0.00033174382406286895 | 0.0010161177488043904 | 0.00998407881706953 / 1.33159601688385 / 3.09910249710083 | 0.934374988079071 | 0.15625 | 0.24269483983516693 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 130000 | 0.00032292280229739845 | 0.0011685341596603394 | 0.01546021644026041 / 0.26376789808273315 / 3.9403748512268066 | 0.94921875 | 0.140625 | 0.37304073572158813 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 135000 | 0.0004388614615891129 | 0.0010466480161994696 | 0.010562418028712273 / 1.400112271308899 / 3.753262996673584 | 0.964062511920929 | 0.171875 | 0.28758466243743896 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 140000 | 0.0003825495659839362 | 0.000986654544249177 | 0.010309241712093353 / 0.16151148080825806 / 3.996346950531006 | 0.956250011920929 | 0.046875 | 0.2194885015487671 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 145000 | 0.0003197795304004103 | 0.000883562199305743 | 0.011615104041993618 / 1.0728774070739746 / 1.993593692779541 | 0.94921875 | 0.125 | 0.2667359709739685 |
| [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at update 150000 | 0.0002833541657309979 | 0.0011709420941770077 | 0.01630847342312336 / 1.0261962413787842 / 2.924995183944702 | 0.967968761920929 | 0.171875 | 0.377056360244751 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 5000 | 0.0017445723060518503 | 0.0069442614912986755 | 0.03952350094914436 / 0.20837263762950897 / 0.7232787609100342 | 0.90625 | 0.015625 | 0.5169899463653564 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 10000 | 0.0016780589940026402 | 0.004630533512681723 | 0.019383832812309265 / 0.5185522437095642 / 2.0604236125946045 | 0.905468761920929 | 0.125 | 0.3961801826953888 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 15000 | 0.0008097494719550014 | 0.0037935052532702684 | 0.023289985954761505 / 0.688636839389801 / 5.253636360168457 | 0.9507812857627869 | 0.125 | 0.41726750135421753 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 20000 | 0.00048256097943522036 | 0.003927355632185936 | 0.01829051971435547 / 0.592106282711029 / 0.8945931196212769 | 0.926562488079071 | 0.1875 | 0.5262687802314758 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 25000 | 0.0005123653099872172 | 0.002504979493096471 | 0.01654086634516716 / 0.40425047278404236 / 1.2526456117630005 | 0.94921875 | 0.109375 | 0.5253087282180786 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 30000 | 0.0005368067650124431 | 0.002086206106469035 | 0.01500207744538784 / 0.7337515354156494 / 1.2147330045700073 | 0.9546875357627869 | 0.109375 | 0.48580843210220337 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 35000 | 0.0006659150822088122 | 0.0021088067442178726 | 0.01308768056333065 / 0.5105048418045044 / 1.1751115322113037 | 0.940625011920929 | 0.15625 | 0.4474826455116272 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 40000 | 0.0006512545514851809 | 0.0022187787108123302 | 0.014205501414835453 / 0.4868638813495636 / 3.0020666122436523 | 0.9398437738418579 | 0.109375 | 0.3934288024902344 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 45000 | 0.0006085237837396562 | 0.0014321650378406048 | 0.014951498247683048 / 0.31384941935539246 / 3.6245877742767334 | 0.9585937857627869 | 0.109375 | 0.44808250665664673 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 50000 | 0.0005301262717694044 | 0.0018131234683096409 | 0.013512078672647476 / 0.1559293121099472 / 0.6732213497161865 | 0.95703125 | 0.078125 | 0.1520097255706787 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 55000 | 0.0010063115041702986 | 0.001236987067386508 | 0.012317352928221226 / 0.460097998380661 / 1.512298822402954 | 0.96484375 | 0.09375 | 0.34098976850509644 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 60000 | 0.000437398673966527 | 0.0016419506864622235 | 0.014170274138450623 / 0.7536603212356567 / 0.9441260099411011 | 0.961718738079071 | 0.140625 | 0.3984098434448242 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 65000 | 0.0003491408715490252 | 0.0014728069072589278 | 0.011678901500999928 / 0.6993279457092285 / 2.8580896854400635 | 0.956250011920929 | 0.140625 | 0.2144709825515747 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 70000 | 0.0005410881130956113 | 0.001479375408962369 | 0.010742089711129665 / 0.34905606508255005 / 3.6698269844055176 | 0.9507812857627869 | 0.109375 | 0.4641032814979553 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 75000 | 0.0003988835378549993 | 0.0014640343142673373 | 0.012480258010327816 / 0.6355845928192139 / 1.611419916152954 | 0.9742187857627869 | 0.09375 | 0.41319409012794495 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 80000 | 0.0006063240580260754 | 0.0014589469647035003 | 0.011026912368834019 / 0.3193909227848053 / 5.191806316375732 | 0.9234375357627869 | 0.125 | 0.3852676749229431 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 85000 | 0.0005857551004737616 | 0.0011645546182990074 | 0.010606173425912857 / 0.3374994397163391 / 3.3552300930023193 | 0.94921875 | 0.15625 | 0.34531524777412415 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 90000 | 0.000518187356647104 | 0.0011475648498162627 | 0.010168417356908321 / 0.8371344208717346 / 4.118272304534912 | 0.97265625 | 0.109375 | 0.2726988196372986 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 95000 | 0.0003767608432099223 | 0.0015401779673993587 | 0.012088037095963955 / 0.8285936713218689 / 3.9689724445343018 | 0.9671875238418579 | 0.171875 | 0.5050923824310303 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 100000 | 0.0003134988364763558 | 0.0013153948821127415 | 0.01522697415202856 / 0.29255375266075134 / 0.6017146110534668 | 0.9507812857627869 | 0.125 | 0.2935386300086975 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 105000 | 0.00024665455566719174 | 0.0012558095622807741 | 0.010435915552079678 / 0.41591379046440125 / 1.0996465682983398 | 0.9554687738418579 | 0.140625 | 0.2733590602874756 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 110000 | 0.0006178870098665357 | 0.001072689308784902 | 0.012080303393304348 / 0.699729323387146 / 4.6811652183532715 | 0.9554687738418579 | 0.15625 | 0.28367769718170166 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 115000 | 0.00031221110839396715 | 0.0009274327894672751 | 0.010518059134483337 / 0.34539127349853516 / 1.1776270866394043 | 0.9632812738418579 | 0.140625 | 0.35940057039260864 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 120000 | 0.0003163634683005512 | 0.0010748497443273664 | 0.01623467355966568 / 0.2858552038669586 / 1.9163997173309326 | 0.9703125357627869 | 0.140625 | 0.45975160598754883 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 125000 | 0.00033174382406286895 | 0.0010161177488043904 | 0.00989221315830946 / 1.3254774808883667 / 3.1023566722869873 | 0.934374988079071 | 0.15625 | 0.24593965709209442 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 130000 | 0.00032292280229739845 | 0.0011685341596603394 | 0.01503901369869709 / 0.25976839661598206 / 4.106372833251953 | 0.949999988079071 | 0.140625 | 0.3734145164489746 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 135000 | 0.0004388614615891129 | 0.0010466480161994696 | 0.010494905523955822 / 1.4064944982528687 / 3.6588339805603027 | 0.964062511920929 | 0.171875 | 0.2851194143295288 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 140000 | 0.0003825495659839362 | 0.000986654544249177 | 0.010274168103933334 / 0.15757159888744354 / 3.898012161254883 | 0.956250011920929 | 0.0625 | 0.2189578413963318 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 145000 | 0.0003197795304004103 | 0.000883562199305743 | 0.011453916318714619 / 1.0757253170013428 / 1.9924256801605225 | 0.948437511920929 | 0.125 | 0.2637876868247986 |
| [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at update 150000 | 0.0002833541657309979 | 0.0011709420941770077 | 0.01622541807591915 / 1.040193796157837 / 2.9699957370758057 | 0.967968761920929 | 0.171875 | 0.38647931814193726 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 5000 | 0.0017445723060518503 | 0.0069442614912986755 | 0.03952350094914436 / 0.20837263762950897 / 0.7232787609100342 | 0.90625 | 0.125 | 0.5169899463653564 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 10000 | 0.0016780589940026402 | 0.004630533512681723 | 0.019383832812309265 / 0.5185522437095642 / 2.0604236125946045 | 0.905468761920929 | 0.203125 | 0.3961801826953888 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 15000 | 0.0008097494719550014 | 0.0037935052532702684 | 0.023322822526097298 / 0.6878159642219543 / 5.254037857055664 | 0.9507812857627869 | 0.234375 | 0.4173077344894409 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 20000 | 0.00048256097943522036 | 0.003927355632185936 | 0.018365029245615005 / 0.5872225761413574 / 0.8948481678962708 | 0.926562488079071 | 0.28125 | 0.5260536074638367 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 25000 | 0.0005123653099872172 | 0.002504979493096471 | 0.01677549071609974 / 0.4051154851913452 / 1.2510123252868652 | 0.94921875 | 0.203125 | 0.5294555425643921 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 30000 | 0.0005368067650124431 | 0.002086206106469035 | 0.015061342157423496 / 0.734225332736969 / 1.2171403169631958 | 0.9546875357627869 | 0.25 | 0.4861081838607788 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 35000 | 0.0006659150822088122 | 0.0021088067442178726 | 0.013102906756103039 / 0.5114983320236206 / 1.1736741065979004 | 0.940625011920929 | 0.234375 | 0.4485018253326416 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 40000 | 0.0006512545514851809 | 0.0022187787108123302 | 0.014206934720277786 / 0.4865550398826599 / 3.009784698486328 | 0.9398437738418579 | 0.234375 | 0.3964574933052063 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 45000 | 0.0006085237837396562 | 0.0014321650378406048 | 0.01499118097126484 / 0.3161628246307373 / 3.6308600902557373 | 0.9585937857627869 | 0.265625 | 0.4479961395263672 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 50000 | 0.0005301262717694044 | 0.0018131234683096409 | 0.013542868196964264 / 0.156032994389534 / 0.6783491373062134 | 0.956250011920929 | 0.125 | 0.15246406197547913 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 55000 | 0.0010063115041702986 | 0.001236987067386508 | 0.012339663691818714 / 0.457097589969635 / 1.5098376274108887 | 0.965624988079071 | 0.265625 | 0.34476903080940247 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 60000 | 0.000437398673966527 | 0.0016419506864622235 | 0.014078536070883274 / 0.7535871267318726 / 0.9449702501296997 | 0.961718738079071 | 0.234375 | 0.39962533116340637 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 65000 | 0.0003491408715490252 | 0.0014728069072589278 | 0.01166774332523346 / 0.6996175050735474 / 2.8627336025238037 | 0.956250011920929 | 0.234375 | 0.21553078293800354 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 70000 | 0.0005410881130956113 | 0.001479375408962369 | 0.010732716880738735 / 0.34845471382141113 / 3.6731631755828857 | 0.9507812857627869 | 0.171875 | 0.46469688415527344 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 75000 | 0.0003988835378549993 | 0.0014640343142673373 | 0.012521480210125446 / 0.6438892483711243 / 1.6134662628173828 | 0.9742187857627869 | 0.203125 | 0.41275593638420105 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 80000 | 0.0006063240580260754 | 0.0014589469647035003 | 0.010909109376370907 / 0.3190365135669708 / 5.1907854080200195 | 0.9234375357627869 | 0.296875 | 0.3841664791107178 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 85000 | 0.0005857551004737616 | 0.0011645546182990074 | 0.010592096485197544 / 0.3376977741718292 / 3.3477933406829834 | 0.94921875 | 0.203125 | 0.34960538148880005 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 90000 | 0.000518187356647104 | 0.0011475648498162627 | 0.01015580352395773 / 0.8402462601661682 / 4.096896648406982 | 0.97265625 | 0.1875 | 0.27327823638916016 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 95000 | 0.0003767608432099223 | 0.0015401779673993587 | 0.012963280081748962 / 0.8281383514404297 / 3.9817612171173096 | 0.9671875238418579 | 0.25 | 0.5094544887542725 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 100000 | 0.0003134988364763558 | 0.0013153948821127415 | 0.015300791710615158 / 0.28582000732421875 / 0.602978527545929 | 0.9507812857627869 | 0.234375 | 0.29062914848327637 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 105000 | 0.00024665455566719174 | 0.0012558095622807741 | 0.010608622804284096 / 0.41540253162384033 / 1.096379041671753 | 0.9554687738418579 | 0.265625 | 0.2702420949935913 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 110000 | 0.0006178870098665357 | 0.001072689308784902 | 0.011979724280536175 / 0.700411856174469 / 4.681731700897217 | 0.9554687738418579 | 0.265625 | 0.2828783690929413 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 115000 | 0.00031221110839396715 | 0.0009274327894672751 | 0.010378667153418064 / 0.34534358978271484 / 1.168324589729309 | 0.9632812738418579 | 0.203125 | 0.35751819610595703 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 120000 | 0.0003163634683005512 | 0.0010748497443273664 | 0.016288455575704575 / 0.2824137508869171 / 1.9399685859680176 | 0.9703125357627869 | 0.234375 | 0.45919573307037354 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 125000 | 0.00033174382406286895 | 0.0010161177488043904 | 0.009949457831680775 / 1.3274413347244263 / 3.099086046218872 | 0.9351562857627869 | 0.234375 | 0.24550026655197144 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 130000 | 0.00032292280229739845 | 0.0011685341596603394 | 0.015141744166612625 / 0.2595941126346588 / 4.076155662536621 | 0.949999988079071 | 0.1875 | 0.3734338879585266 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 135000 | 0.0004388614615891129 | 0.0010466480161994696 | 0.010502498596906662 / 1.4005097150802612 / 3.683262348175049 | 0.964062511920929 | 0.296875 | 0.28493064641952515 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 140000 | 0.0003825495659839362 | 0.000986654544249177 | 0.010272870771586895 / 0.16242364048957825 / 3.979311227798462 | 0.956250011920929 | 0.203125 | 0.21823322772979736 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 145000 | 0.0003197795304004103 | 0.000883562199305743 | 0.011490954086184502 / 1.0757097005844116 / 1.9938901662826538 | 0.94921875 | 0.203125 | 0.2649192214012146 |
| [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at update 150000 | 0.0002833541657309979 | 0.0011709420941770077 | 0.016259703785181046 / 1.0368341207504272 / 2.957948923110962 | 0.96875 | 0.265625 | 0.3832800090312958 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 5000 | 0.0017445723060518503 | 0.0069442614912986755 | 0.03952350094914436 / 0.20837263762950897 / 0.7232787609100342 | 0.90625 | 0.015625 | 0.5169899463653564 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 10000 | 0.0016780589940026402 | 0.004630533512681723 | 0.019383832812309265 / 0.5185522437095642 / 2.0604236125946045 | 0.905468761920929 | 0.125 | 0.3961801826953888 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 15000 | 0.0008097494719550014 | 0.0037935052532702684 | 0.023308707401156425 / 0.6883561611175537 / 5.2541279792785645 | 0.9507812857627869 | 0.125 | 0.4173690676689148 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 20000 | 0.00048256097943522036 | 0.003927355632185936 | 0.018339382484555244 / 0.5889701247215271 / 0.8948407769203186 | 0.926562488079071 | 0.1875 | 0.5263344645500183 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 25000 | 0.0005123653099872172 | 0.002504979493096471 | 0.0165904238820076 / 0.4050614535808563 / 1.2503674030303955 | 0.94921875 | 0.109375 | 0.5294276475906372 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 30000 | 0.0005368067650124431 | 0.002086206106469035 | 0.01499507762491703 / 0.7344767451286316 / 1.2173271179199219 | 0.9546875357627869 | 0.109375 | 0.48571890592575073 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 35000 | 0.0006659150822088122 | 0.0021088067442178726 | 0.013109750114381313 / 0.5105135440826416 / 1.1734071969985962 | 0.94140625 | 0.15625 | 0.4476098418235779 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 40000 | 0.0006512545514851809 | 0.0022187787108123302 | 0.014202949590981007 / 0.48580244183540344 / 3.012247085571289 | 0.9398437738418579 | 0.109375 | 0.39365506172180176 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 45000 | 0.0006085237837396562 | 0.0014321650378406048 | 0.014972099103033543 / 0.31485024094581604 / 3.627462148666382 | 0.9585937857627869 | 0.109375 | 0.44798600673675537 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 50000 | 0.0005301262717694044 | 0.0018131234683096409 | 0.013531248085200787 / 0.15576410293579102 / 0.6705499291419983 | 0.95703125 | 0.078125 | 0.15233319997787476 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 55000 | 0.0010063115041702986 | 0.001236987067386508 | 0.012329921126365662 / 0.4582410454750061 / 1.5103460550308228 | 0.96484375 | 0.09375 | 0.34411248564720154 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 60000 | 0.000437398673966527 | 0.0016419506864622235 | 0.0141364810988307 / 0.7538986206054688 / 0.9455903768539429 | 0.961718738079071 | 0.140625 | 0.3992910385131836 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 65000 | 0.0003491408715490252 | 0.0014728069072589278 | 0.011663224548101425 / 0.6989225149154663 / 2.8802571296691895 | 0.956250011920929 | 0.15625 | 0.21538233757019043 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 70000 | 0.0005410881130956113 | 0.001479375408962369 | 0.010759775526821613 / 0.3486408293247223 / 3.6672425270080566 | 0.9515625238418579 | 0.109375 | 0.4659830331802368 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 75000 | 0.0003988835378549993 | 0.0014640343142673373 | 0.012512345798313618 / 0.6278342008590698 / 1.608981966972351 | 0.9742187857627869 | 0.09375 | 0.41297435760498047 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 80000 | 0.0006063240580260754 | 0.0014589469647035003 | 0.011049389839172363 / 0.3190735876560211 / 5.187448024749756 | 0.9234375357627869 | 0.125 | 0.38473740220069885 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 85000 | 0.0005857551004737616 | 0.0011645546182990074 | 0.010612829588353634 / 0.33717700839042664 / 3.342951774597168 | 0.94921875 | 0.15625 | 0.3451281189918518 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 90000 | 0.000518187356647104 | 0.0011475648498162627 | 0.010131573304533958 / 0.8398244380950928 / 4.087126731872559 | 0.97265625 | 0.109375 | 0.2747863829135895 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 95000 | 0.0003767608432099223 | 0.0015401779673993587 | 0.012951078824698925 / 0.8258779644966125 / 3.978665351867676 | 0.9671875238418579 | 0.171875 | 0.5091485977172852 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 100000 | 0.0003134988364763558 | 0.0013153948821127415 | 0.015276642516255379 / 0.2891142666339874 / 0.6015679240226746 | 0.9507812857627869 | 0.125 | 0.29184412956237793 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 105000 | 0.00024665455566719174 | 0.0012558095622807741 | 0.010492379777133465 / 0.41658931970596313 / 1.0972603559494019 | 0.9554687738418579 | 0.140625 | 0.2701520323753357 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 110000 | 0.0006178870098665357 | 0.001072689308784902 | 0.011983145959675312 / 0.6995561122894287 / 4.682168006896973 | 0.9554687738418579 | 0.15625 | 0.2833299934864044 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 115000 | 0.00031221110839396715 | 0.0009274327894672751 | 0.010494989342987537 / 0.3468008041381836 / 1.1732431650161743 | 0.9632812738418579 | 0.140625 | 0.35736358165740967 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 120000 | 0.0003163634683005512 | 0.0010748497443273664 | 0.01627984084188938 / 0.28281185030937195 / 1.9206016063690186 | 0.9703125357627869 | 0.140625 | 0.45953601598739624 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 125000 | 0.00033174382406286895 | 0.0010161177488043904 | 0.009946470148861408 / 1.328234076499939 / 3.104196071624756 | 0.934374988079071 | 0.15625 | 0.24461600184440613 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 130000 | 0.00032292280229739845 | 0.0011685341596603394 | 0.015113339759409428 / 0.2587698698043823 / 4.090079307556152 | 0.949999988079071 | 0.140625 | 0.3744727373123169 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 135000 | 0.0004388614615891129 | 0.0010466480161994696 | 0.0105008939281106 / 1.4150711297988892 / 3.6513757705688477 | 0.964062511920929 | 0.171875 | 0.28239041566848755 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 140000 | 0.0003825495659839362 | 0.000986654544249177 | 0.010265380144119263 / 0.15801970660686493 / 3.931710720062256 | 0.956250011920929 | 0.0625 | 0.21878820657730103 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 145000 | 0.0003197795304004103 | 0.000883562199305743 | 0.011503043584525585 / 1.0749900341033936 / 1.992132544517517 | 0.94921875 | 0.125 | 0.26415932178497314 |
| [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at update 150000 | 0.0002833541657309979 | 0.0011709420941770077 | 0.016252577304840088 / 1.0381150245666504 / 2.945366382598877 | 0.9671875238418579 | 0.171875 | 0.38386499881744385 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 5000 | 0.0014858638169243932 | 0.017798593267798424 | 0.044470351189374924 / 0.2996706962585449 / 0.6068429946899414 | 0.8570312857627869 | 0.015625 | 0.3220614790916443 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 10000 | 0.0017710946267470717 | 0.011462071910500526 | 0.017829371616244316 / 1.9839918613433838 / 2.537156343460083 | 0.90234375 | 0.203125 | 0.3469342887401581 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 15000 | 0.0011989435879513621 | 0.008858081884682178 | 0.016805041581392288 / 2.2084097862243652 / 4.099858283996582 | 0.9144531488418579 | 0.109375 | 0.23620453476905823 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 20000 | 0.0007638688548468053 | 0.00780801847577095 | 0.017660068348050117 / 1.2861875295639038 / 4.007119655609131 | 0.89453125 | 0.171875 | 0.25799232721328735 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 25000 | 0.0005455855862237513 | 0.005912459921091795 | 0.015695296227931976 / 0.7282541394233704 / 6.724307060241699 | 0.920703113079071 | 0.125 | 0.12974289059638977 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 30000 | 0.0005711057456210256 | 0.004817464854568243 | 0.014738868921995163 / 0.8437009453773499 / 3.1480536460876465 | 0.932421863079071 | 0.1875 | 0.20545229315757751 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 35000 | 0.0006968796369619668 | 0.0047462088987231255 | 0.014469852671027184 / 1.050514578819275 / 3.147890329360962 | 0.9183593988418579 | 0.125 | 0.07296353578567505 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 40000 | 0.0005875923670828342 | 0.004461473785340786 | 0.019064797088503838 / 1.378899097442627 / 5.281500816345215 | 0.92578125 | 0.09375 | 0.1272621899843216 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 45000 | 0.000447838130639866 | 0.00333803822286427 | 0.015688080340623856 / 2.064802885055542 / 3.7883548736572266 | 0.9390625357627869 | 0.203125 | 0.12523379921913147 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 50000 | 0.000481651775771752 | 0.003950358368456364 | 0.012973237782716751 / 0.5191328525543213 / 2.5024971961975098 | 0.930468738079071 | 0.09375 | 0.05118795484304428 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 55000 | 0.0005360348150134087 | 0.003043015953153372 | 0.013551170006394386 / 0.4639139175415039 / 1.0052696466445923 | 0.919921875 | 0.078125 | -0.017217788845300674 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 60000 | 0.00030214592698030174 | 0.003968978300690651 | 0.01465326827019453 / 1.183588981628418 / 5.91741418838501 | 0.953125 | 0.15625 | 0.0971156433224678 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 65000 | 0.0006033891695551574 | 0.0031737606041133404 | 0.012455963529646397 / 0.6430708169937134 / 7.822996139526367 | 0.9292969107627869 | 0.125 | 0.1465640813112259 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 70000 | 0.00045569363282993436 | 0.004306336864829063 | 0.01016733143478632 / 0.5476746559143066 / 1.9471559524536133 | 0.938671886920929 | 0.125 | 0.11495540291070938 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 75000 | 0.0003470390220172703 | 0.00276081427000463 | 0.013278978876769543 / 1.74867844581604 / 8.364971160888672 | 0.957812488079071 | 0.21875 | 0.2273024171590805 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 80000 | 0.0004442223289515823 | 0.0032947170548141003 | 0.015269983559846878 / 0.7102537155151367 / 5.769894123077393 | 0.9261718988418579 | 0.140625 | 0.21137094497680664 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 85000 | 0.0005772097501903772 | 0.002262287540361285 | 0.014375307597219944 / 0.4621224105358124 / 3.9510245323181152 | 0.9203125238418579 | 0.109375 | 0.03504398465156555 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 90000 | 0.0005814090254716575 | 0.0026744503993541002 | 0.016700105741620064 / 0.23569737374782562 / 1.316771388053894 | 0.940234363079071 | 0.078125 | 0.11352551728487015 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 95000 | 0.0005891366745345294 | 0.002874744823202491 | 0.016563965007662773 / 0.6738245487213135 / 5.053854465484619 | 0.935546875 | 0.09375 | 0.09939947724342346 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 100000 | 0.0004064154054503888 | 0.0032988872844725847 | 0.01722528785467148 / 0.8862015604972839 / 3.925550937652588 | 0.939453125 | 0.1875 | 0.1321077197790146 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 105000 | 0.00024774071061983705 | 0.0025288325268775225 | 0.01200244203209877 / 0.3804318308830261 / 2.799318313598633 | 0.9417968988418579 | 0.109375 | 0.08488303422927856 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 110000 | 0.00041069259168580174 | 0.002916941186413169 | 0.0141533724963665 / 0.5725504755973816 / 7.180427551269531 | 0.936718761920929 | 0.109375 | 0.04464709013700485 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 115000 | 0.0003558651660569012 | 0.0019020804902538657 | 0.01691434159874916 / 0.6575160026550293 / 3.3643667697906494 | 0.9398437738418579 | 0.09375 | 0.00043215416371822357 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 120000 | 0.0006065339548513293 | 0.002785861026495695 | 0.01428756583482027 / 0.4637870490550995 / 1.7306427955627441 | 0.934374988079071 | 0.078125 | 0.12169602513313293 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 125000 | 0.00022503072977997363 | 0.0024211921263486147 | 0.014500313438475132 / 0.9186882376670837 / 3.7870380878448486 | 0.9292969107627869 | 0.140625 | 0.16708393394947052 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 130000 | 0.0003063252370338887 | 0.0028247712180018425 | 0.02058131992816925 / 1.022034764289856 / 5.599080562591553 | 0.928515613079071 | 0.09375 | 0.10043534636497498 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 135000 | 0.00020829802087973803 | 0.002534775994718075 | 0.02020728774368763 / 1.058401107788086 / 3.3157575130462646 | 0.930859386920929 | 0.140625 | 0.012997293844819069 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 140000 | 0.00025478765019215643 | 0.002303282730281353 | 0.013029854744672775 / 0.1981329619884491 / 1.1916133165359497 | 0.957812488079071 | 0.078125 | -0.12121381610631943 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 145000 | 0.0003179952618665993 | 0.0023010089062154293 | 0.01408444531261921 / 0.39268243312835693 / 4.086437225341797 | 0.953906238079071 | 0.125 | 0.06172630935907364 |
| [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at update 150000 | 0.0004162150726187974 | 0.002753024222329259 | 0.01535103190690279 / 1.2270311117172241 / 9.190817832946777 | 0.943359375 | 0.171875 | 0.22392751276493073 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 5000 | 0.0013893808936700225 | 0.017084596678614616 | 0.045865241438150406 / 0.5053662061691284 / 1.6402822732925415 | 0.8812500238418579 | 0.046875 | 0.2028014361858368 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 10000 | 0.0018509456422179937 | 0.011380340903997421 | 0.02121792733669281 / 1.732261061668396 / 3.464813232421875 | 0.864062488079071 | 0.1875 | 0.34281274676322937 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 15000 | 0.0011288471287116408 | 0.00947793573141098 | 0.01658199541270733 / 2.542543411254883 / 3.524423122406006 | 0.90234375 | 0.125 | 0.09965112805366516 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 20000 | 0.000926762237213552 | 0.00854966789484024 | 0.01582167111337185 / 0.949795126914978 / 2.0825226306915283 | 0.897265613079071 | 0.1875 | 0.01288597658276558 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 25000 | 0.0005489623290486634 | 0.00560265826061368 | 0.012351097539067268 / 1.2319248914718628 / 7.093208312988281 | 0.9371094107627869 | 0.140625 | 0.2696370780467987 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 30000 | 0.0006255873595364392 | 0.005165590904653072 | 0.01642269268631935 / 1.47272789478302 / 1.9678510427474976 | 0.917187511920929 | 0.234375 | 0.34217357635498047 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 35000 | 0.0006852209917269647 | 0.00539273489266634 | 0.013913105241954327 / 0.5944108963012695 / 2.0296475887298584 | 0.924609363079071 | 0.109375 | 0.22962439060211182 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 40000 | 0.0005587820196524262 | 0.004006936214864254 | 0.01789703406393528 / 1.3638770580291748 / 5.424847602844238 | 0.942187488079071 | 0.140625 | 0.2140091359615326 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 45000 | 0.00043433267273940146 | 0.0038539643865078688 | 0.017355484887957573 / 1.6882065534591675 / 6.267599582672119 | 0.936718761920929 | 0.203125 | 0.15658646821975708 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 50000 | 0.00046956539154052734 | 0.003993918187916279 | 0.014476870186626911 / 0.19889311492443085 / 2.4567384719848633 | 0.934765636920929 | 0.09375 | 0.13900944590568542 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 55000 | 0.0005167989293113351 | 0.003212691517546773 | 0.01309002935886383 / 0.6807069182395935 / 1.870745301246643 | 0.934374988079071 | 0.15625 | 0.01876632124185562 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 60000 | 0.00031208578730002046 | 0.0037931473925709724 | 0.016680914908647537 / 1.0053941011428833 / 3.024193286895752 | 0.953906238079071 | 0.203125 | 0.007887491956353188 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 65000 | 0.0006669209687970579 | 0.0034625474363565445 | 0.01449703611433506 / 1.062293291091919 / 3.9920976161956787 | 0.936718761920929 | 0.15625 | 0.35134458541870117 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 70000 | 0.0004468302067834884 | 0.003996893763542175 | 0.010211308486759663 / 0.4674735963344574 / 3.558892250061035 | 0.954296886920929 | 0.140625 | 0.07069740444421768 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 75000 | 0.0003144334186799824 | 0.002859467174857855 | 0.013761665672063828 / 2.276966094970703 / 6.317007064819336 | 0.938671886920929 | 0.203125 | 0.1665652096271515 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 80000 | 0.0004158754600211978 | 0.003257611533626914 | 0.013755752705037594 / 0.3907141387462616 / 2.3814308643341064 | 0.924609363079071 | 0.171875 | 0.18564611673355103 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 85000 | 0.0006363408756442368 | 0.0023295895662158728 | 0.019894631579518318 / 1.8881714344024658 / 4.085504531860352 | 0.9410156607627869 | 0.109375 | 0.2915109395980835 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 90000 | 0.0006072839023545384 | 0.002704200567677617 | 0.014652575366199017 / 0.30102449655532837 / 2.4248664379119873 | 0.932812511920929 | 0.09375 | 0.12963099777698517 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 95000 | 0.0005563097074627876 | 0.003118812572211027 | 0.015599113889038563 / 1.5282299518585205 / 4.657601356506348 | 0.9261718988418579 | 0.15625 | 0.13768067955970764 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 100000 | 0.00040123454527929425 | 0.0032643277663737535 | 0.017157891765236855 / 1.0975451469421387 / 5.561676502227783 | 0.9378906488418579 | 0.1875 | -0.004644613713026047 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 105000 | 0.0002343322994420305 | 0.0025219961535185575 | 0.012504816055297852 / 0.5492722988128662 / 2.5446808338165283 | 0.948437511920929 | 0.15625 | 0.24326825141906738 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 110000 | 0.0006887934869155288 | 0.0029797658789902925 | 0.011513158679008484 / 1.1038517951965332 / 2.6338376998901367 | 0.935546875 | 0.140625 | 0.2189876139163971 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 115000 | 0.00033150790841318667 | 0.002074075397104025 | 0.01607951708137989 / 0.5086698532104492 / 7.085574150085449 | 0.947265625 | 0.1875 | 0.17951291799545288 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 120000 | 0.0005730579723604023 | 0.0027189499232918024 | 0.013019528239965439 / 0.1944030374288559 / 2.0652101039886475 | 0.956250011920929 | 0.078125 | 0.2218298316001892 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 125000 | 0.00019567363779060543 | 0.002656209748238325 | 0.012001770548522472 / 1.2204848527908325 / 3.9250640869140625 | 0.9234375357627869 | 0.171875 | 0.21845737099647522 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 130000 | 0.00030052915099076927 | 0.0030699437484145164 | 0.021553700789809227 / 1.1939913034439087 / 4.874001502990723 | 0.9453125 | 0.140625 | 0.10099112242460251 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 135000 | 0.00020930850587319583 | 0.0025715227238833904 | 0.013776421546936035 / 3.0100338459014893 / 7.388192653656006 | 0.934765636920929 | 0.234375 | 0.10067833960056305 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 140000 | 0.00025234930217266083 | 0.0021558727603405714 | 0.017902884632349014 / 0.2653096318244934 / 0.6565850377082825 | 0.9609375 | 0.0625 | -0.017244551330804825 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 145000 | 0.00027505005709826946 | 0.0022142482921481133 | 0.01540268212556839 / 0.6890973448753357 / 5.7659993171691895 | 0.9535156488418579 | 0.109375 | 0.06965422630310059 |
| [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at update 150000 | 0.0004720045253634453 | 0.003407049225643277 | 0.01792997308075428 / 1.4692915678024292 / 5.670604228973389 | 0.9273437857627869 | 0.171875 | 0.09885071218013763 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 5000 | 0.001560614095069468 | 0.018758930265903473 | 0.05743378400802612 / 0.28436920046806335 / 0.5313516855239868 | 0.8734375238418579 | 0.0 | 0.022614220157265663 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 10000 | 0.0018132907571271062 | 0.01181053277105093 | 0.015544199384748936 / 1.0235782861709595 / 3.5139856338500977 | 0.891796886920929 | 0.15625 | 0.14147160947322845 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 15000 | 0.0012055716942995787 | 0.009758328087627888 | 0.017703035846352577 / 0.5851100087165833 / 4.596894264221191 | 0.927734375 | 0.125 | 0.0627502053976059 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 20000 | 0.0007796984282322228 | 0.009006872773170471 | 0.014438867568969727 / 0.5862802267074585 / 1.4947068691253662 | 0.915234386920929 | 0.15625 | 0.1148587092757225 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 25000 | 0.0005825374973937869 | 0.005554902832955122 | 0.012131535448133945 / 2.2066261768341064 / 5.398962497711182 | 0.9144531488418579 | 0.140625 | 0.13546080887317657 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 30000 | 0.0007024632068350911 | 0.005811447277665138 | 0.01392227504402399 / 1.4638121128082275 / 5.239916801452637 | 0.920703113079071 | 0.1875 | 0.3192961513996124 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 35000 | 0.000684883154463023 | 0.005357279442250729 | 0.019154347479343414 / 0.7662323117256165 / 1.1653952598571777 | 0.921875 | 0.171875 | 0.04272046685218811 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 40000 | 0.0005764441448263824 | 0.004479441326111555 | 0.012702707201242447 / 0.6463208794593811 / 5.178761959075928 | 0.9222656488418579 | 0.09375 | 0.18463358283042908 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 45000 | 0.0004783009644597769 | 0.0038659910205751657 | 0.02308996580541134 / 2.53336501121521 / 5.212909698486328 | 0.946093738079071 | 0.21875 | 0.0444953478872776 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 50000 | 0.000544101872947067 | 0.0043195197358727455 | 0.01443044375628233 / 0.6323207020759583 / 3.24904727935791 | 0.9351562857627869 | 0.125 | 0.10126762837171555 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 55000 | 0.0005499901599250734 | 0.003364237956702709 | 0.012176685966551304 / 0.5624409317970276 / 0.7988179922103882 | 0.922656238079071 | 0.140625 | 0.20251747965812683 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 60000 | 0.00033436421654187143 | 0.004093380179256201 | 0.017091961577534676 / 0.9367601275444031 / 4.009707450866699 | 0.943359375 | 0.1875 | 0.2218199372291565 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 65000 | 0.0006479521398432553 | 0.002934587886556983 | 0.012104787863790989 / 1.072180986404419 / 11.788613319396973 | 0.957812488079071 | 0.171875 | 0.296440452337265 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 70000 | 0.00042466382728889585 | 0.003962337970733643 | 0.01174641028046608 / 0.4004886746406555 / 0.8103052973747253 | 0.932812511920929 | 0.0625 | 0.19646474719047546 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 75000 | 0.00035057173226960003 | 0.002726462669670582 | 0.015792496502399445 / 1.3930127620697021 / 6.192689895629883 | 0.938281238079071 | 0.234375 | 0.17194773256778717 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 80000 | 0.00045672463602386415 | 0.003674247534945607 | 0.014210631139576435 / 0.4474707543849945 / 2.1789391040802 | 0.924609363079071 | 0.1875 | 0.09266511350870132 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 85000 | 0.0005791884614154696 | 0.0022452089469879866 | 0.01274949498474598 / 0.4784417152404785 / 1.5382752418518066 | 0.9281250238418579 | 0.125 | 0.14716127514839172 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 90000 | 0.0006203852826729417 | 0.002776730339974165 | 0.011857815086841583 / 0.406491756439209 / 1.1112481355667114 | 0.9593750238418579 | 0.109375 | 0.1531621813774109 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 95000 | 0.0005609169602394104 | 0.0033359969966113567 | 0.013609902933239937 / 1.7441381216049194 / 3.0411770343780518 | 0.939453125 | 0.171875 | 0.31297755241394043 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 100000 | 0.00037545798113569617 | 0.0036951028741896152 | 0.01699897088110447 / 1.0498604774475098 / 1.9644464254379272 | 0.918749988079071 | 0.1875 | 0.04386309161782265 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 105000 | 0.000290820375084877 | 0.0028995077591389418 | 0.011634147725999355 / 0.8837898969650269 / 2.020799160003662 | 0.9496093988418579 | 0.125 | 0.21360410749912262 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 110000 | 0.0005447173025459051 | 0.002939597936347127 | 0.012450945563614368 / 1.2907261848449707 / 2.6257271766662598 | 0.9359375238418579 | 0.171875 | 0.2495039403438568 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 115000 | 0.00038296153070405126 | 0.0020801578648388386 | 0.012081311084330082 / 0.8898003101348877 / 3.8151164054870605 | 0.9593750238418579 | 0.140625 | -0.026201054453849792 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 120000 | 0.000618291087448597 | 0.0028228366281837225 | 0.017164196819067 / 0.3182556629180908 / 3.418519973754883 | 0.942187488079071 | 0.109375 | 0.1064579114317894 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 125000 | 0.00020379365014377981 | 0.0026349839754402637 | 0.012267676182091236 / 1.4290333986282349 / 2.273247480392456 | 0.907031238079071 | 0.1875 | 0.166032075881958 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 130000 | 0.00032120986725203693 | 0.0028449168894439936 | 0.017878448590636253 / 1.1680283546447754 / 4.415456771850586 | 0.939453125 | 0.15625 | 0.08262777328491211 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 135000 | 0.00024297006893903017 | 0.0029719958547502756 | 0.011722992174327374 / 1.7398959398269653 / 7.647849082946777 | 0.926562488079071 | 0.234375 | 0.26003649830818176 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 140000 | 0.00029286352219060063 | 0.0026957872323691845 | 0.012417866848409176 / 0.475777268409729 / 1.1721755266189575 | 0.944531261920929 | 0.09375 | 0.0039674267172813416 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 145000 | 0.00036631367402151227 | 0.0021901328582316637 | 0.013211546465754509 / 0.47214770317077637 / 4.5593485832214355 | 0.960156261920929 | 0.109375 | -0.023985281586647034 |
| [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at update 150000 | 0.00045769711141474545 | 0.0030954082030802965 | 0.009751386940479279 / 0.8766201138496399 / 7.232070446014404 | 0.94140625 | 0.203125 | 0.34748968482017517 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 5000 | 0.0004924214445054531 | 0.0035108362790197134 | 0.03764743357896805 / 0.15298376977443695 / 2.89904522895813 | 0.529296875 | 0.0 | 0.9182339906692505 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 10000 | 0.0002681857149582356 | 0.0033452296629548073 | 0.031218886375427246 / 0.08076129853725433 / 0.5072587132453918 | 0.603515625 | 0.0 | 0.9643883109092712 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 15000 | 0.00018670866847969592 | 0.0020603477023541927 | 0.027218278497457504 / 0.062109582126140594 / 2.038757085800171 | 0.58984375 | 0.0 | 0.9685542583465576 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 20000 | 0.00013156974455341697 | 0.0017838436178863049 | 0.028337322175502777 / 0.06381376832723618 / 1.7448205947875977 | 0.515625 | 0.0 | 0.9562080502510071 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 25000 | 0.00011065957369282842 | 0.0010836347937583923 | 0.02630706876516342 / 0.054569344967603683 / 1.7914706468582153 | 0.576171875 | 0.0 | 0.9329403638839722 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 30000 | 0.00010993531031999737 | 0.0012294250773265958 | 0.025709722191095352 / 0.05548704415559769 / 2.103013515472412 | 0.578125 | 0.0 | 0.9642099142074585 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 35000 | 5.967077231616713e-05 | 0.0007229879265651107 | 0.028120560571551323 / 0.21847093105316162 / 1.6724780797958374 | 0.541015625 | 0.0 | 0.9658005237579346 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 40000 | 9.920503362081945e-05 | 0.000998090486973524 | 0.02716638520359993 / 0.0796060562133789 / 0.3762105405330658 | 0.5390625 | 0.0 | 0.9619630575180054 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 45000 | 0.00010392440890427679 | 0.0011479801032692194 | 0.028340470045804977 / 0.05840033292770386 / 2.349902629852295 | 0.66796875 | 0.0 | 0.9588345289230347 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 50000 | 4.999097654945217e-05 | 0.0005594450049102306 | 0.02567589282989502 / 0.05791114643216133 / 0.26032498478889465 | 0.572265625 | 0.0 | 0.9632998704910278 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 55000 | 5.7869783631758764e-05 | 0.0008460725657641888 | 0.026718642562627792 / 0.07973998039960861 / 2.2027664184570312 | 0.55859375 | 0.0 | 0.9631326198577881 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 60000 | 5.988253542454913e-05 | 0.0007647316670045257 | 0.026595616713166237 / 0.050219591706991196 / 0.11327914148569107 | 0.599609375 | 0.0 | 0.939224123954773 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 65000 | 4.174595233052969e-05 | 0.0005142743466421962 | 0.02612735889852047 / 0.06375893950462341 / 0.10936879366636276 | 0.5859375 | 0.0 | 0.973382830619812 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 70000 | 0.0004040823259856552 | 0.0015392807545140386 | 0.02278260700404644 / 0.0847441554069519 / 2.603470802307129 | 0.55078125 | 0.0 | 0.9642753005027771 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 75000 | 3.7096011510584503e-05 | 0.0011711970437318087 | 0.02636232227087021 / 0.10066913068294525 / 2.9540939331054688 | 0.583984375 | 0.0 | 0.9723429083824158 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 80000 | 4.575946877594106e-05 | 0.0005143997841514647 | 0.026652958244085312 / 0.06731043010950089 / 0.21527212858200073 | 0.537109375 | 0.0 | 0.9736901521682739 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 85000 | 6.349343311740085e-05 | 0.0007036899914965034 | 0.025818385183811188 / 0.10526127368211746 / 0.8136947154998779 | 0.533203125 | 0.0 | 0.9685134887695312 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 90000 | 7.261860446305946e-05 | 0.0007108341669663787 | 0.025153232738375664 / 0.07204046100378036 / 2.1876883506774902 | 0.546875 | 0.0 | 0.9624375104904175 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 95000 | 6.120128091424704e-05 | 0.00039085320895537734 | 0.025299403816461563 / 0.07788994163274765 / 3.337935209274292 | 0.509765625 | 0.0 | 0.974861741065979 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 100000 | 4.003634967375547e-05 | 0.00044973258627578616 | 0.025111274793744087 / 0.10176843404769897 / 1.6507683992385864 | 0.572265625 | 0.0 | 0.9527583122253418 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 105000 | 6.215609755599871e-05 | 0.00048195847193710506 | 0.022411756217479706 / 0.05876285955309868 / 0.12572774291038513 | 0.52734375 | 0.0 | 0.9719958901405334 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 110000 | 2.4604578356957063e-05 | 0.0003653253079392016 | 0.029122408479452133 / 0.4835878014564514 / 3.737929344177246 | 0.578125 | 0.0 | 0.9479171633720398 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 115000 | 3.505549830151722e-05 | 0.00043853759416379035 | 0.02734832465648651 / 0.09297944605350494 / 1.8653597831726074 | 0.529296875 | 0.0 | 0.9579082727432251 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 120000 | 3.677852510008961e-05 | 0.0003878727147821337 | 0.02586386352777481 / 0.15527591109275818 / 2.6303722858428955 | 0.58984375 | 0.0 | 0.9628657102584839 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 125000 | 2.4924167519202456e-05 | 0.0006925561465322971 | 0.028575249016284943 / 0.11211544275283813 / 4.420657157897949 | 0.59375 | 0.0 | 0.9736998081207275 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 130000 | 2.897172271332238e-05 | 0.00037412880919873714 | 0.029525788500905037 / 0.0880836620926857 / 0.15858447551727295 | 0.525390625 | 0.0 | 0.9792185425758362 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 135000 | 2.3250622689374723e-05 | 0.0003191124997101724 | 0.02885434776544571 / 0.09336686879396439 / 0.5893741250038147 | 0.626953125 | 0.0 | 0.9593858122825623 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 140000 | 2.2316187823889777e-05 | 0.00032799618202261627 | 0.024992022663354874 / 0.06333059817552567 / 2.6130480766296387 | 0.560546875 | 0.0 | 0.9637681245803833 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 145000 | 5.365995821193792e-05 | 0.0007142006070353091 | 0.030129320919513702 / 0.10279498994350433 / 0.13387227058410645 | 0.5703125 | 0.0 | 0.9678988456726074 |
| [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at update 150000 | 1.6222904378082603e-05 | 0.000207025179406628 | 0.02704150788486004 / 0.08705992996692657 / 0.7297347784042358 | 0.638671875 | 0.0 | 0.9557744264602661 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 5000 | 0.0005839039804413915 | 0.013670406304299831 | 0.029989274218678474 / 0.13522173464298248 / 3.0870516300201416 | 0.5078125 | 0.015625 | 0.8789185881614685 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 10000 | 0.00023297446023207158 | 0.011903699487447739 | 0.03404664993286133 / 0.1340598165988922 / 1.0456511974334717 | 0.5859375 | 0.046875 | 0.9146154522895813 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 15000 | 0.00021613940771203488 | 0.00859830342233181 | 0.02758941613137722 / 0.0786023959517479 / 2.8099703788757324 | 0.5986328125 | 0.015625 | 0.9443944096565247 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 20000 | 0.00012113868433516473 | 0.005261748097836971 | 0.03071291744709015 / 0.1177239865064621 / 0.21543823182582855 | 0.5 | 0.0 | 0.9197103381156921 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 25000 | 8.872940088622272e-05 | 0.0032059052027761936 | 0.032104600220918655 / 0.1748000979423523 / 3.098924160003662 | 0.5986328125 | 0.046875 | 0.8817958235740662 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 30000 | 0.00013689365005120635 | 0.004756229929625988 | 0.02825714834034443 / 0.12070796638727188 / 0.19896572828292847 | 0.58984375 | 0.0 | 0.9059090614318848 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 35000 | 5.507973401108757e-05 | 0.002625791821628809 | 0.02897581458091736 / 0.10218993574380875 / 0.18339698016643524 | 0.55078125 | 0.0 | 0.9372791647911072 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 40000 | 0.00011033148621208966 | 0.0033577969297766685 | 0.029415864497423172 / 0.17799240350723267 / 2.08225417137146 | 0.5751953125 | 0.015625 | 0.7726781964302063 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 45000 | 8.394040924031287e-05 | 0.0036605317145586014 | 0.03524278476834297 / 0.14982850849628448 / 4.588481426239014 | 0.6630859375 | 0.03125 | 0.9224788546562195 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 50000 | 4.946051194565371e-05 | 0.002060818951576948 | 0.02851659618318081 / 0.12485339492559433 / 0.33622461557388306 | 0.5791015625 | 0.015625 | 0.9191495180130005 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 55000 | 5.8741621614899486e-05 | 0.0026139910332858562 | 0.03102174960076809 / 0.12355827540159225 / 4.405452728271484 | 0.5791015625 | 0.03125 | 0.8598089218139648 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 60000 | 0.00010907324030995369 | 0.002806194592267275 | 0.031405285000801086 / 0.12394065409898758 / 0.8962012529373169 | 0.615234375 | 0.015625 | 0.8601592779159546 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 65000 | 4.336569691076875e-05 | 0.0019171696621924639 | 0.027745937928557396 / 0.1632891148328781 / 3.836374282836914 | 0.5888671875 | 0.03125 | 0.9189054369926453 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 70000 | 0.00021932096569798887 | 0.002713235095143318 | 0.02345866709947586 / 0.07321049273014069 / 0.1938849687576294 | 0.58203125 | 0.0 | 0.9413079023361206 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 75000 | 3.199101411155425e-05 | 0.0023662569001317024 | 0.02784961462020874 / 0.10708138346672058 / 2.781925916671753 | 0.646484375 | 0.015625 | 0.8841583728790283 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 80000 | 5.2534342103172094e-05 | 0.0017039049416780472 | 0.02966688945889473 / 0.08662138134241104 / 0.15931209921836853 | 0.5166015625 | 0.0 | 0.9027029275894165 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 85000 | 6.0942296840948984e-05 | 0.0026414531748741865 | 0.026982381939888 / 0.0865333154797554 / 0.2843824028968811 | 0.56640625 | 0.0 | 0.9509695172309875 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 90000 | 6.750532338628545e-05 | 0.002114520175382495 | 0.028410689905285835 / 0.15698842704296112 / 2.588235855102539 | 0.560546875 | 0.015625 | 0.9097256064414978 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 95000 | 5.654627602780238e-05 | 0.0013355270493775606 | 0.028056032955646515 / 0.13998647034168243 / 2.1052870750427246 | 0.5263671875 | 0.015625 | 0.9439409971237183 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 100000 | 3.272652975283563e-05 | 0.0012656954349949956 | 0.028378093615174294 / 0.18578441441059113 / 7.942872524261475 | 0.5966796875 | 0.046875 | 0.9004572629928589 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 105000 | 2.823753129632678e-05 | 0.0015200187917798758 | 0.023620227351784706 / 0.08977773785591125 / 0.3960437774658203 | 0.5712890625 | 0.015625 | 0.904105544090271 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 110000 | 5.6126926210708916e-05 | 0.0016802875325083733 | 0.029853923246264458 / 0.16280174255371094 / 6.359747886657715 | 0.599609375 | 0.03125 | 0.8788189888000488 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 115000 | 2.1733721951022744e-05 | 0.0013739893911406398 | 0.029101205989718437 / 0.14302946627140045 / 5.186556339263916 | 0.56640625 | 0.03125 | 0.9382342100143433 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 120000 | 3.287062281742692e-05 | 0.0013648273888975382 | 0.030106205493211746 / 0.21033179759979248 / 4.1940016746521 | 0.61328125 | 0.046875 | 0.8972406983375549 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 125000 | 2.6002589947893284e-05 | 0.0023314543068408966 | 0.028010759502649307 / 0.1984681934118271 / 10.288817405700684 | 0.5869140625 | 0.046875 | 0.902899980545044 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 130000 | 2.228522498626262e-05 | 0.0009991006227210164 | 0.035152073949575424 / 0.11845462769269943 / 4.8577165603637695 | 0.5634765625 | 0.015625 | 0.821260929107666 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 135000 | 2.3031880118651316e-05 | 0.0008427610155194998 | 0.03261407092213631 / 0.17037402093410492 / 5.1246867179870605 | 0.6279296875 | 0.015625 | 0.7293994426727295 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 140000 | 2.15110103454208e-05 | 0.001046536024659872 | 0.028266290202736855 / 0.11469364911317825 / 13.537623405456543 | 0.576171875 | 0.046875 | 0.9346390962600708 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 145000 | 2.3250977392308414e-05 | 0.0012686892878264189 | 0.028241142630577087 / 0.11498777568340302 / 2.425293207168579 | 0.60546875 | 0.015625 | 0.8866826295852661 |
| [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at update 150000 | 1.5106143109733239e-05 | 0.0006829093908891082 | 0.03398673236370087 / 0.08885066956281662 / 0.4993937611579895 | 0.6533203125 | 0.0 | 0.8442749977111816 |

`grad_sim_agreement` in the new matrix reports the cosine between the world-model and critic gradients over the full action chunk. The archived runs used first-action gradients. Norms are measured before filtering. Cap triggers are measured after proximity masking and before the flow-time gate.

##### Paired simulator perturbations

| Checkpoint | Probe Git Hash | Task | Exact pairs | Supported reward denominators | Nonzero realized reward contrasts | Median reward ratio | Median critic-tail ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [cube-E04-s0](results/direct-probes/cube-E04-s0.json) | 2e8b1c6 | cube-single-play-v0 | 32 | 32 | 0 | 0.0 | 0.49468239112696205 |
| [cube-E05-s0](results/direct-probes/cube-E05-s0.json) | 2e8b1c6 | cube-single-play-v0 | 32 | 32 | 0 | 0.0 | 0.5428640876987532 |
| [cube-E07-s0](results/direct-probes/cube-E07-s0.json) | 2e8b1c6 | cube-single-play-v0 | 32 | 32 | 0 | 0.0 | 0.5078663908390424 |
| [cube-E08-s0](results/direct-probes/cube-E08-s0.json) | 2e8b1c6 | cube-single-play-v0 | 32 | 32 | 0 | 0.0 | 0.008279042973831007 |
| [pointmaze-E04-s0](results/direct-probes/pointmaze-E04-s0.json) | ef95873 | pointmaze-medium-navigate-v0 | 32 | 32 | 0 | 0.0 | 1.1222557949613892 |
| [pointmaze-E08-s0](results/direct-probes/pointmaze-E08-s0.json) | ef95873 | pointmaze-medium-navigate-v0 | 32 | 32 | 0 | 0.0 | 1.1282968547213832 |

These checkpoint probes use independent simulator reset seeds and exact replayed initial states. The primary ratio compares the sparse reward contrast between the WM direction and a random direction with the model-predicted contrast. The critic-tail ratio adds learned continuation values. A zero sparse contrast can reflect limited reward support over the chunk.
The observed sparse reward contrast was zero for all 192 paired states. These perturbations provide no direct evidence about the gradient's effect on success.

#### 4. Key Observations & Anomalies

- `cube-single-play-v0` completed seed-zero configurations E01, E01-chunk, E02, E02-chunk, E03, E04, E05, E06, E07, E08.
- `cube-single-play-v0` H1A. `E05` minus `E01-chunk` final `success_rate` has paired mean difference -0.54 (seed 0 -0.54). `E05` minus `E02-chunk` final `success_rate` has paired mean difference -0.16 (seed 0 -0.16).
- `cube-single-play-v0` H1B. `E07` minus `E05` final `success_rate` has paired mean difference +0.0 (seed 0 +0.0).
- `pointmaze-medium-navigate-v0` completed seed-zero configurations E01-chunk, E02-chunk, E04, E08.
- `pointmaze-medium-navigate-v0` H1A. `E05` vs `E01-chunk` has no configuration-matched completed seed pair. `E05` vs `E02-chunk` has no configuration-matched completed seed pair.
- `pointmaze-medium-navigate-v0` H1B. `E07` vs `E05` has no configuration-matched completed seed pair.
- The sanity gate uses primitive FQL and QF3. The new H1A comparison uses the H=4 baselines and matches the policy and critic horizon with E05.
- FQL uses the shared PyTorch backbone and minimum target Q. [FQL paper](https://arxiv.org/abs/2502.02538)
- E02 follows Gemini's endpoint-mask QF3 formula. Its critic receives the raw predicted endpoint, and the original paper queries a velocity-residual-clipped action. [QF3 paper, §3](https://qf3-rl.github.io/data/qf3.pdf#page=5)
- The flow-time comparison changes both the time window and total guidance strength. It measures the effect of applying the gate in this implementation. A test of mode selection would require an action-diversity measurement.
- WM-QF3 acts on the first action of each sampled chunk and replans at every environment step. The world model rolls out primitive transitions and the return tail uses a target critic with the terminal action held fixed. [MAC chunk model](https://openreview.net/forum?id=WXGb9unEHo)

##### Saved evaluation checkpoints

- `cube-single-play-v0` [E01-s0](results/offline/cube-single-play-v0/E01-s0.json) at environment steps (return / success) 25000 → 0.02 / 0.02, 50000 → 0.22 / 0.22, 75000 → 0.4 / 0.4, 100000 → 0.76 / 0.76, 125000 → 0.64 / 0.64, 150000 → 0.68 / 0.68.
- `cube-single-play-v0` [E01-chunk-s0](results/offline/cube-single-play-v0/E01-chunk-s0.json) at environment steps (return / success) 25000 → 0.02 / 0.02, 50000 → 0.42 / 0.42, 75000 → 0.66 / 0.66, 100000 → 0.64 / 0.64, 125000 → 0.7 / 0.7, 150000 → 0.6 / 0.6.
- `cube-single-play-v0` [E01-chunk-s1](results/offline/cube-single-play-v0/E01-chunk-s1.json) at environment steps (return / success) 25000 → 0.08 / 0.08, 50000 → 0.54 / 0.54, 75000 → 0.6 / 0.6, 100000 → 0.62 / 0.62, 125000 → 0.66 / 0.66, 150000 → 0.74 / 0.74.
- `cube-single-play-v0` [E01-chunk-s2](results/offline/cube-single-play-v0/E01-chunk-s2.json) at environment steps (return / success) 25000 → 0.02 / 0.02, 50000 → 0.3 / 0.3, 75000 → 0.42 / 0.42, 100000 → 0.66 / 0.66, 125000 → 0.52 / 0.52, 150000 → 0.7 / 0.7.
- `cube-single-play-v0` [E02-s0](results/offline/cube-single-play-v0/E02-s0.json) at environment steps (return / success) 25000 → 0.04 / 0.04, 50000 → 0.12 / 0.12, 75000 → 0.2 / 0.2, 100000 → 0.34 / 0.34, 125000 → 0.46 / 0.46, 150000 → 0.6 / 0.6.
- `cube-single-play-v0` [E02-chunk-s0](results/offline/cube-single-play-v0/E02-chunk-s0.json) at environment steps (return / success) 25000 → 0.08 / 0.08, 50000 → 0.04 / 0.04, 75000 → 0.22 / 0.22, 100000 → 0.2 / 0.2, 125000 → 0.2 / 0.2, 150000 → 0.22 / 0.22.
- `cube-single-play-v0` [E02-chunk-s1](results/offline/cube-single-play-v0/E02-chunk-s1.json) at environment steps (return / success) 25000 → 0.02 / 0.02, 50000 → 0.04 / 0.04, 75000 → 0.14 / 0.14, 100000 → 0.12 / 0.12, 125000 → 0.18 / 0.18, 150000 → 0.22 / 0.22.
- `cube-single-play-v0` [E02-chunk-s2](results/offline/cube-single-play-v0/E02-chunk-s2.json) at environment steps (return / success) 25000 → 0.1 / 0.1, 50000 → 0.14 / 0.14, 75000 → 0.12 / 0.12, 100000 → 0.26 / 0.26, 125000 → 0.3 / 0.3, 150000 → 0.46 / 0.46.
- `cube-single-play-v0` [E03-s0](results/offline/cube-single-play-v0/E03-s0.json) at environment steps (return / success) 25000 → 0.06 / 0.06, 50000 → 0.2 / 0.2, 75000 → 0.16 / 0.16, 100000 → 0.1 / 0.1, 125000 → 0.1 / 0.1, 150000 → 0.06 / 0.06.
- `cube-single-play-v0` [E04-s0](results/offline/cube-single-play-v0/E04-s0.json) at environment steps (return / success) 25000 → 0.04 / 0.04, 50000 → 0.2 / 0.2, 75000 → 0.24 / 0.24, 100000 → 0.1 / 0.1, 125000 → 0.12 / 0.12, 150000 → 0.08 / 0.08.
- `cube-single-play-v0` [E04-s1](results/offline/cube-single-play-v0/E04-s1.json) at environment steps (return / success) 25000 → 0.16 / 0.16, 50000 → 0.08 / 0.08, 75000 → 0.18 / 0.18, 100000 → 0.08 / 0.08, 125000 → 0.18 / 0.18, 150000 → 0.08 / 0.08.
- `cube-single-play-v0` [E04-s2](results/offline/cube-single-play-v0/E04-s2.json) at environment steps (return / success) 25000 → 0.08 / 0.08, 50000 → 0.06 / 0.06, 75000 → 0.06 / 0.06, 100000 → 0.3 / 0.3, 125000 → 0.18 / 0.18, 150000 → 0.2 / 0.2.
- `cube-single-play-v0` [E05-s0](results/offline/cube-single-play-v0/E05-s0.json) at environment steps (return / success) 25000 → 0.06 / 0.06, 50000 → 0.22 / 0.22, 75000 → 0.2 / 0.2, 100000 → 0.08 / 0.08, 125000 → 0.2 / 0.2, 150000 → 0.06 / 0.06.
- `cube-single-play-v0` [E05-s0-lambda01](results/offline/cube-single-play-v0/E05-s0-lambda01.json) at environment steps (return / success) 25000 → 0.08 / 0.08, 50000 → 0.2 / 0.2, 75000 → 0.14 / 0.14, 100000 → 0.08 / 0.08, 125000 → 0.16 / 0.16, 150000 → 0.04 / 0.04.
- `cube-single-play-v0` [E06-s0](results/offline/cube-single-play-v0/E06-s0.json) at environment steps (return / success) 25000 → 0.06 / 0.06, 50000 → 0.2 / 0.2, 75000 → 0.16 / 0.16, 100000 → 0.1 / 0.1, 125000 → 0.14 / 0.14, 150000 → 0.02 / 0.02.
- `cube-single-play-v0` [E07-s0](results/offline/cube-single-play-v0/E07-s0.json) at environment steps (return / success) 25000 → 0.12 / 0.12, 50000 → 0.2 / 0.2, 75000 → 0.18 / 0.18, 100000 → 0.08 / 0.08, 125000 → 0.16 / 0.16, 150000 → 0.06 / 0.06.
- `cube-single-play-v0` [E08-s0](results/offline/cube-single-play-v0/E08-s0.json) at environment steps (return / success) 25000 → 0.12 / 0.12, 50000 → 0.06 / 0.06, 75000 → 0.06 / 0.06, 100000 → 0.08 / 0.08, 125000 → 0.1 / 0.1, 150000 → 0.14 / 0.14.
- `cube-single-play-v0` [E08-s1](results/offline/cube-single-play-v0/E08-s1.json) at environment steps (return / success) 25000 → 0.14 / 0.14, 50000 → 0.16 / 0.16, 75000 → 0.08 / 0.08, 100000 → 0.18 / 0.18, 125000 → 0.2 / 0.2, 150000 → 0.2 / 0.2.
- `cube-single-play-v0` [E08-s2](results/offline/cube-single-play-v0/E08-s2.json) at environment steps (return / success) 25000 → 0.0 / 0.0, 50000 → 0.18 / 0.18, 75000 → 0.08 / 0.08, 100000 → 0.18 / 0.18, 125000 → 0.12 / 0.12, 150000 → 0.16 / 0.16.
- `pointmaze-medium-navigate-v0` [E01-chunk-s0](results/offline/pointmaze-medium-navigate-v0/E01-chunk-s0.json) at environment steps (return / success) 25000 → 0.64 / 0.64, 50000 → 0.88 / 0.88, 75000 → 0.7 / 0.7, 100000 → 0.68 / 0.68, 125000 → 0.76 / 0.76, 150000 → 0.8 / 0.8.
- `pointmaze-medium-navigate-v0` [E02-chunk-s0](results/offline/pointmaze-medium-navigate-v0/E02-chunk-s0.json) at environment steps (return / success) 25000 → 0.56 / 0.56, 50000 → 0.62 / 0.62, 75000 → 0.72 / 0.72, 100000 → 0.8 / 0.8, 125000 → 0.48 / 0.48, 150000 → 0.68 / 0.68.
- `pointmaze-medium-navigate-v0` [E04-s0](results/offline/pointmaze-medium-navigate-v0/E04-s0.json) at environment steps (return / success) 25000 → 0.72 / 0.72, 50000 → 0.94 / 0.94, 75000 → 0.88 / 0.88, 100000 → 0.86 / 0.86, 125000 → 0.8 / 0.8, 150000 → 0.78 / 0.78.
- `pointmaze-medium-navigate-v0` [E08-s0](results/offline/pointmaze-medium-navigate-v0/E08-s0.json) at environment steps (return / success) 25000 → 0.7 / 0.7, 50000 → 0.64 / 0.64, 75000 → 0.72 / 0.72, 100000 → 0.8 / 0.8, 125000 → 0.74 / 0.74, 150000 → 0.84 / 0.84.

#### 5. Recommended Next Actions for Tomorrow Morning

- For Cube, compare a horizon-matched CFM-only actor with the reported WM variants and the paper's clipped-query QF3. Use near-goal simulator states to obtain measurable sparse-reward contrasts before tuning the guidance.
- For PointMaze, repeat the E04 early-checkpoint behavior and the E08 final result with paired training seeds. Include H=8 FQL and QF3 controls before attributing the E08 difference to WM gradients.
- For the flow-time hypothesis, match guidance strength across time windows and measure action-mode coverage directly.
- Expand the two chunk baselines and top two WM configurations to seeds 1 and 2 after clear seed-zero separation. A dense fallback provides a control task with a learning signal.
- Before attributing a positive WM result to guidance, add the paper's clipped-query QF3 baseline. Match guidance strength when comparing flow-time gates and measure action-mode coverage directly.

#### Archive

Cube pure-online screening with a 20,000-environment-step budget.

##### Archived pure-online results

| Run ID | Git Hash | Task | Algo & Key Config | Seed | Final Return / Success | Best Return | Wall Time (min) | Peak VRAM (GB) | Status (OK/NaN/Timeout) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [E01-s0](results/cube-single-play-v0/E01-s0.json) | 5dc5f66 | cube-single-play-v0 | FQL (H=1) | 0 | 0.0 / 0.0 | 0.0 | 1.922 | 0.038185472 | OK |
| [E02-s0](results/cube-single-play-v0/E02-s0.json) | 9040e84 | cube-single-play-v0 | QF3 (H=1, δ=0.3) | 0 | 0.0 / 0.0 | 0.0 | 2.015 | 0.033327104 | OK |
| [E03-s0](results/cube-single-play-v0/E03-s0.json) | 8f3964a | cube-single-play-v0 | WM-QF3 (H=4, δ=—, c=—, τ min=0.0, λ=1.0, WM warmup=0) | 0 | 0.0 / 0.0 | 0.0 | 3.123 | 0.066329088 | OK |
| [E04-s0](results/cube-single-play-v0/E04-s0.json) | f7eaada | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=—, τ min=0.0, λ=1.0, WM warmup=0) | 0 | 0.0 / 0.0 | 0.0 | 3.102 | 0.066329088 | OK |
| [E05-s0](results/cube-single-play-v0/E05-s0.json) | 851cb8b | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=10.0, τ min=0.0, λ=1.0, WM warmup=0) | 0 | 0.0 / 0.0 | 0.0 | 3.164 | 0.066329088 | OK |
| [E06-s0](results/cube-single-play-v0/E06-s0.json) | e09c41d | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=3.0, τ min=0.0, λ=1.0, WM warmup=0) | 0 | 0.0 / 0.0 | 0.0 | 3.154 | 0.066329088 | OK |
| [E07-s0](results/cube-single-play-v0/E07-s0.json) | 9410727 | cube-single-play-v0 | WM-QF3 (H=4, δ=0.3, c=10.0, τ min=0.5, λ=1.0, WM warmup=0) | 0 | — / — | — | — | — | Interrupted: protocol pivot |

Wall time is converted from saved seconds and truncated to three decimal places. Peak VRAM is PyTorch peak allocated memory in decimal GB. Missing measurements are shown as `—`. Run links contain the raw values.

##### Archived observations and failures

- The protocol pivot closed the archived `cube-single-play-v0` screen before completion of E07, E08.
- Every saved checkpoint from completed `cube-single-play-v0` runs is at the zero-return and zero-success floor, leaving learning performance inconclusive on that task.
- Completed `cube-single-play-v0` runs recorded 0 training episode successes across 600 completed training episodes.
- `cube-single-play-v0` H1A. `E05` minus `E01` final `success_rate` has paired mean difference +0.0 (seed 0 +0.0). `E05` minus `E02` final `success_rate` has paired mean difference +0.0 (seed 0 +0.0).
- `cube-single-play-v0` H1B. `E07` vs `E05` has no configuration-matched completed seed pair.
- Archived E01 and E02 use primitive-action policies, so H1A changed both gradient source and action representation in the previous protocol.
- FQL uses the shared PyTorch backbone and minimum target Q. [FQL paper](https://arxiv.org/abs/2502.02538)
- E02 follows Gemini's endpoint-mask QF3 formula. Its critic receives the raw predicted endpoint, and the original paper queries a velocity-residual-clipped action. [QF3 paper, §3](https://qf3-rl.github.io/data/qf3.pdf#page=5)
- The flow-time comparison changes both the time window and total guidance strength. It measures the effect of applying the gate in this implementation. A test of mode selection would require an action-diversity measurement.
- WM-QF3 acts on the first action of each sampled chunk and replans at every environment step. The world model rolls out primitive transitions and the return tail uses a target critic with the terminal action held fixed. [MAC chunk model](https://openreview.net/forum?id=WXGb9unEHo)

##### Failed or interrupted runs

- `cube-single-play-v0` [E07-s0](results/cube-single-play-v0/E07-s0.json) recorded `Interrupted: protocol pivot`.

~~~
Coordinator and in-flight worker were terminated on the user's offline-protocol pivot.
~~~


##### Saved evaluation checkpoints

- `cube-single-play-v0` [E01-s0](results/cube-single-play-v0/E01-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.
- `cube-single-play-v0` [E02-s0](results/cube-single-play-v0/E02-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.
- `cube-single-play-v0` [E03-s0](results/cube-single-play-v0/E03-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.
- `cube-single-play-v0` [E04-s0](results/cube-single-play-v0/E04-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.
- `cube-single-play-v0` [E05-s0](results/cube-single-play-v0/E05-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.
- `cube-single-play-v0` [E06-s0](results/cube-single-play-v0/E06-s0.json) at environment steps (return / success) 10000 → 0.0 / 0.0, 20000 → 0.0 / 0.0.
