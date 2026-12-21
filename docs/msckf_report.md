# MSCKF vs. IMU/leg baselines, image front end, calibration sensitivity, OpenVINS (status)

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

## Update: FEJ in IMU propagation, real image front end, calibration sensitivity

All numbers below: 5 seeds (sensitivity: 3 seeds × 40 s), mean [95 % bootstrap CI]; full tables from
`tools/vio_bench.py` (`docs/results/vio_table.md`) and `tools/vio_sensitivity.py`.

**FEJ extended to IMU propagation: no effect, so FEJ stays off by default.** The propagation Jacobian now uses the
pre-update rotation (`Config.fej`); results were identical to the clone-only FEJ (blackout seed 2/3: NEES 50 / 150
against 2.8 / 4.8 without FEJ). A variant that also triangulated and evaluated residuals at the first-estimate poses
diverged (ATE > 200 m) and was removed: residuals must use current estimates. The cause of the post-blackout
inconsistency is therefore still unknown (not the propagation Jacobian). `MSCKF + leg velocity (no FEJ)` is the
best or tied configuration: ATE 0.042 / 0.049 / 0.044 m (rich / sparse / blackout).

**Real image front end** (`tools/vio_frontend.py`, numpy only): landmarks are rendered into 640×480 images
(Gaussian blobs with per-landmark texture, background and pixel noise), features are detected (Shi-Tomasi, grid) and tracked
from pixels only with pyramidal Lucas-Kanade and a forward-backward check; no ground-truth ids. This replaces the
assumed tracker model (`sparse` keeps 12 % of landmarks). It is still synthetic imagery: no lighting change, blur, rolling shutter or
repeated texture, and blobs are easier than real corners.

| ATE [m] | rich | sparse | blackout |
|---|---|---|---|
| MSCKF, synthetic tracks | 0.059 [0.039, 0.082] | 0.212 [0.162, 0.260] | 0.164 [0.124, 0.203] |
| MSCKF, image front end | 0.051 [0.040, 0.062] | 0.156 [0.090, 0.259] | 0.267 [0.184, 0.349] |
| MSCKF + leg, synthetic tracks | 0.042 [0.033, 0.051] | 0.049 [0.038, 0.061] | 0.044 [0.035, 0.053] |
| MSCKF + leg, image front end | 0.045 [0.039, 0.050] | 0.040 [0.034, 0.046] | 0.041 [0.032, 0.051] |

The conclusions of the first section hold with a real tracker: fusion with leg velocity is stable (0.04–0.045 m) in all
scenes, vision alone is not (blackout 0.27 m). The front end has no gross outliers and sub-pixel accuracy, so NEES is
below 3 for vision-only on `rich` (0.9): the 1 px noise assumption is conservative there. Front-end runtime in this python code is
about 2 min per 60 s sequence.

**Camera-IMU calibration sensitivity** (rich scene; `tools/vio_sensitivity.py`; ATE [m]):

| error | MSCKF | MSCKF + leg |
|---|---|---|
| none | 0.031 | 0.040 |
| rotation 1° / 2° | 0.108 / 0.233 | 0.055 / 0.092 |
| translation 2 cm / 5 cm | 0.097 / 0.209 | 0.060 / 0.101 |
| camera time offset 10 ms | 2.49 | 0.65 |
| camera time offset 30 ms | 102 (diverged) | 13 (diverged on some seeds) |

Take-aways: 1° / 2 cm of extrinsic error already doubles to triples the error and makes the filter strongly
over-confident (NEES 10–70); the leg channel halves the damage. A few ms of time offset is catastrophic for the
vision-only filter. **Caveat:** the size of the 5–10 ms effect (e.g. +0.6 m after 15 s at 5 ms, estimated speed 8 %
too high) is larger than a first-order argument predicts (a pure delay should only shift the trajectory by about
v·d = 3 mm); I could not explain it in the time available, so a defect in the offset handling in `msckf.run` cannot be excluded. Treat
the time-offset row as a flag for further investigation rather than a measured sensitivity; the rotation/translation rows are straightforward.
Online calibration (OpenVINS-style) is not implemented.

**Still open:** a C++ port of the MSCKF update into the FMCW-LIO iESKF, and real G1 / FMCW recordings.

## Local verification after the review fixes

The items below were re-run on this machine after the covariance reset, timestamp, leg-RNG and
front-end mask fixes. They are shorter than the original 60 s / 5 seed tables, so they check
correctness rather than replace those tables.

- Unit tests: `pytest -q tests` → 12 passed.
- 20 s synthetic seed 0, ATE [m]: rich MSCKF+leg 0.015, sparse MSCKF+leg 0.023, image-front-end+leg 0.019 / 0.024.
- 40 s blackout seed 0 (the 25–35 s camera outage is inside this duration): MSCKF 0.186, MSCKF+leg 0.024,
  image front end 0.254, image front end+leg 0.030. Vision alone still fails the outage; the leg channel keeps it bounded.
- Time offset: after stamping the estimate at the filter time, 10 ms still raises 12 s ATE from 0.025 m to 0.45 m.
  The error is the image being fused at the wrong pose, not a v·Δt labelling shift. `tools/vio_timecalib.py`
  recovers **0.0 ms** on a synchronised sequence.
- MuJoCo `slab`, 22 s, head camera + OpenCV KLT (`tools/vio_mujoco.py`): MSCKF ATE 0.142 m, MSCKF+leg 0.051 m.
  FMCW-LIO + legs on the same sequence: 0.013 m.
- Optional leg gates, 22 s, ATE [m]: `slab` default/Huber/adaptive = 0.013 / 0.013 / 0.013;
  `roof_boards` default/Huber/adaptive/both = 0.017 / 0.016 / 0.017 / 0.016.
- Closed loop `slab` 20 s, `4d_leg`: no fall, max pose error 0.092 m.

## Follow-up: OpenVINS, MuJoCo, fusion, calibration, roof constraints

- OpenVINS ROS-free `run_simulation` on the same 20 s synthetic trajectory: ATE 0.235 m (seed 0) and 0.264 m (seed 1), end error 1.075 / 1.717 m. Same-seed rich and sparse dumps were identical; changing `num_pts` from 5 to 80 changed the feature count and left the pose file unchanged in this build.
- MuJoCo head camera: `slab` 22 s MSCKF 0.125 m, MSCKF+leg 0.047 m; `roof_boards` 0.096 / 0.110 m; `slab` 40 s 0.181 / 0.097 m.
- `tools/lvk_fuse.py` applies the FMCW-LIO pose as a 6-DoF update on the MSCKF state: `slab` 22 s 0.014 m, `roof_boards` 0.016–0.019 m, `slab` 40 s 0.023 m.
- Injected 10 ms camera delay is recovered as −10 ms; ATE 0.453 → 0.025 m.
- Five-seed MSCKF+leg raw RMSE: rich 0.059 [0.033, 0.108], sparse 0.218 [0.036, 0.569], blackout 0.069 [0.041, 0.104]. Sparse seed 4 diverged (max raw error 260 m).
- 40 s slab leg gates: default/Huber/adaptive ATE 0.0227 / 0.0224 / 0.0227 m.
- Roof baro/RTK/UWB: 22 s LIO stays 0.017 m with the updates disarmed; 0.04 m/s injected drift falls from 0.252 m to 0.040 m.
- MSCKF side-car on the FMCW-LIO state, ATE [m]: `slab` 22 s 0.0130, `roof_boards` 0.0177, `slab` 40 s 0.0226. FMCW-LIO + legs: 0.0130, 0.0169, 0.0227.
- Extrinsic search on a 12 s synthetic walk: injected 2° and 3 cm, recovered 2° and 4 cm, end error 0.195 → 0.029 m.
- Seed-1 22 s `slab` adaptive leg gate: ATE 0.0131 m.
- Real G1 clip (Open-IO test sequence, no FMCW LiDAR): leg+reference-attitude RMSE 0.013 m at 5 s and 0.045 m at 20 s; full-clip ATE 0.917 m. IMU end error 8.4 m at 10 s.
