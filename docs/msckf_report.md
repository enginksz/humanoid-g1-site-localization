# MSCKF vs. IMU/leg baselines, and the OpenVINS comparison (status)

Reproduce: `python3 tools/vio_bench.py --seeds 0 1 2 3 4 --out results/vio` (about 15 min on 2 cores with
`OMP_NUM_THREADS=1`; set it, otherwise BLAS threads oversubscribe the cores and it is ~3× slower).
Design: [`msckf_design.md`](msckf_design.md).

## Setup (synthetic, numpy only)

60 s humanoid walk on an ellipse (28 m path, ~0.6 m/s) with gait bob/sway/head scan, 200 Hz MEMS IMU with bias
random walk, 20 Hz head camera (640×480, 1 px noise), tracker model with finite tracks, 3 % per-frame drop-outs and
1 % gross outliers, body-frame leg velocity (σ 0.03 m/s, foot-slip bursts). Scenarios: **rich** (150 tracked
features), **sparse** (bare walls, 20 features), **blackout** (rich, camera blind 25–35 s). 5 seeds each. Start pose
and heading are given (static init estimates roll/pitch and gyro bias). Metrics from `tools/evaluate.py`.

## Results (mean [95 % bootstrap CI over 5 seeds])

ATE RMSE [m], SE(3)-aligned:

| method | rich | sparse | blackout |
|---|---|---|---|
| IMU dead reckoning | 20.874 [10.391, 31.358] | 20.874 [10.391, 31.358] | 20.874 [10.391, 31.358] |
| IMU + leg velocity | 0.193 [0.100, 0.349] | 0.256 [0.199, 0.316] | 0.126 [0.087, 0.174] |
| MSCKF (no FEJ) | 0.059 [0.039, 0.082] | 0.212 [0.162, 0.260] | 0.164 [0.124, 0.203] |
| MSCKF + FEJ | 0.058 [0.040, 0.081] | 0.268 [0.177, 0.396] | 0.612 [0.318, 0.921] |
| **MSCKF + FEJ + leg velocity** | **0.047 [0.038, 0.056]** | **0.049 [0.037, 0.062]** | **0.050 [0.040, 0.059]** |

End-point error [m], first pose aligned (what the robot experiences without loop closure):

| method | rich | sparse | blackout |
|---|---|---|---|
| IMU + leg velocity | 0.586 [0.161, 1.344] | 1.000 [0.554, 1.447] | 0.477 [0.243, 0.711] |
| MSCKF (no FEJ) | 0.145 [0.094, 0.222] | 0.486 [0.356, 0.616] | 0.234 [0.155, 0.314] |
| MSCKF + FEJ | 0.154 [0.119, 0.215] | 0.683 [0.420, 0.946] | 1.323 [0.610, 2.048] |
| **MSCKF + FEJ + leg velocity** | **0.090 [0.053, 0.127]** | **0.136 [0.076, 0.205]** | **0.130 [0.087, 0.172]** |

Position NEES (ideal 3): MSCKF 4.1–4.4, MSCKF+FEJ 5.3 / 6.8 / **59** (rich / sparse / blackout),
MSCKF+FEJ+leg 3.2–4.6, IMU+leg 2.0–2.7. Runtime (python, 1 core, 60 s sequence): 24 s rich, 4 s sparse.

## Findings

1. **Vision beats leg+IMU where features are plentiful** (rich: 0.06 vs 0.19 m ATE) and **leg velocity beats vision
   where they are not** (sparse and blackout: 0.05 vs 0.21 / 0.16). The fusion is best or tied everywhere and is
   the only configuration that is stable across all three scenarios. Camera-only MSCKF is not enough for a humanoid
   whose view can be empty; the leg channel (with its χ² slip gate: 20 % of leg updates were rejected, close to the share of
   frames inside injected slip bursts (~20–25 %, estimated, not measured per frame)) is what keeps it bounded.
2. **FEJ did not help in this implementation, and hurt badly after the blackout** (NEES 59). Only the clone
   Jacobians use first estimates; IMU propagation Jacobians (`R`, `v` in `F`) and the feature linearisation point do
   not, so the linearisation is mixed rather than consistently frozen. This is a limitation of my FEJ, not evidence
   against FEJ in general (OpenVINS applies it to the full propagation). Use `fej=False` until that is fixed.
3. **All MSCKF variants are mildly over-confident** (NEES 3–7 against an ideal 3). A `noise_inflation` of
   1.5–2 or `chi2_scale` tuning is the first thing to try; it was not tuned here.
4. Absolute numbers are optimistic: perfect extrinsics/time sync, no lens distortion, no occlusion or photometric
   failures, tracker noise is white Gaussian. The ranking, not the centimetres, is the result.

## OpenVINS: not done

OpenVINS could not be built or run in the environment used for this work (no ROS/OpenCV/Ceres; installing
system packages and cloning it was not permitted). **No OpenVINS numbers exist in this report.** The harness is in
[`tools/openvins/README.md`](../tools/openvins/README.md): `tools/vio_sim.py` exports a 200 Hz trajectory
(`traj_200hz.txt`) for OpenVINS' own simulator, and `tools/vio_bench.py --report-only` automatically adds an
"openvins (external)" row for TUM files placed in `results/vio/external/openvins/<scenario>_s<seed>.txt`. The
harness is untested and OpenVINS' simulator generates its own measurements, so the comparison will be
trajectory-matched, not measurement-matched. The blackout scenario and the leg update cannot be reproduced in it.
