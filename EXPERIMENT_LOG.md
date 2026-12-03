# WM-QF3 experiment log

## 1. System & Environment Summary

Running on the SSH alias `5090-edge-11` in `/home/agiuser/wm-flow-rl`. The primary benchmark is OGBench and the planned regime is pure online off-policy learning with original simulator rewards and no offline dataset. See the environment probe and evaluation JSON under `results/` for measured settings.

## 2. Master Results Table

| Run ID | Git Hash | Task | Algo & Key Config | Seed | Final Return / Success | Best Return | Wall Time (min) | Peak VRAM (GB) | Status (OK/NaN/Timeout) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## 3. Diagnostic Signals Table

| Run ID | wm_mse_1step | wm_mse_Hstep | grad_norm_p50 / p95 / max | prox_keep_ratio | cap_trigger_ratio | grad_sim_agreement |
| --- | --- | --- | --- | --- | --- | --- |

## 4. Key Observations & Anomalies

- Repository initialized. H1A and H1B have yet to be evaluated.

## 5. Recommended Next Actions for Tomorrow Morning

- Update after the seed-zero screening.
