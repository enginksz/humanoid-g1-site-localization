# MSCKF design for the G1 head camera

Goal: add a monocular visual-inertial channel to the existing estimators (FMCW-LIO + leg velocity), usable where
geometry is weak (open roof) and as an independent baseline. Implementation: `tools/msckf.py`; synthetic
benchmark: `tools/vio_sim.py`, `tools/vio_bench.py`.

## Why MSCKF (and not UKF / optimisation / a feature-state EKF-SLAM)

| Option | Cost | Fit here |
|---|---|---|
| **MSCKF (EKF, features marginalised)** | O(N_clones³), constant | Same filter family as FMCW-LIO's iESKF and the leg update; extra sensors are just more measurement models |
| EKF-SLAM (features in state) | grows with map | too slow with 100+ tracks |
| UKF | ~2× EKF | no clear VIO gain in the literature; consistency is fixed by FEJ / invariant EKF, not by sigma points |
| Sliding-window optimisation (VINS-Mono, OKVIS, ORB-SLAM3) | iterative, heavier | typically slightly more accurate; harder to fuse with the existing filter |

## State

```
IMU    x_I = [ dtheta  dbg  dv  dba  dp ]            15   (R = R_hat Exp(dtheta), body-frame rotation error)
clones x_Ci = [ dtheta_i  dp_i ]  i = 1..N (N = 11)  6N   (IMU pose at the last N camera times)
```
Gravity `g = (0,0,-9.81)`, camera extrinsics `(R_BC, p_BC)` known. Features are not in the state.

## Algorithm

1. **Static init** (first 2.5 s): roll/pitch from mean accelerometer, `bg` = mean gyro, `v = 0`, yaw/position = gauge.
2. **Propagate** at IMU rate: `R <- R Exp(w dt)`, `v <- v + (R_mid a + g) dt`, `p <- p + v dt + a dt²/2`;
   `Phi = I + F dt + F² dt²/2`, `Q = G Qc G' dt`, with
   `F: dtheta' = -[w]x dtheta - dbg;  dv' = -R[a]x dtheta - R dba;  dp' = dv`.
   Clone cross-covariance is propagated as `Phi P_IC`.
3. **Clone** at each camera time (`J = [I at dtheta, I at dp]`), keep also the *first estimate* `(R_f, p_f)`.
4. **Track bookkeeping**: observations `(clone_uid, normalised uv)` per track id.
5. **A track is ready** when it is lost in the current frame, or it was observed by the clone about to leave the
   window. Needs `>= 3` observations and `>= 3 cm` camera baseline.
6. **Triangulate** (current estimates): linear solve in the world frame, then Levenberg-Marquardt on the normalised
   reprojection error. Reject if depth outside `[0.3, 40] m`, ill-conditioned, or reprojection RMS > 4 px (tracker outlier).
7. **Linearise** per observation (`pB = R_i' (pf - p_i)`, `qc = R_BC' (pB - p_BC)`):
   `H_theta = J_pi [pB]x`, `H_p = -J_pi R_i'`, `H_f = J_pi R_i'`, `J_pi` = projection Jacobian (incl. `R_BC'`).
   With **FEJ**, `R_i, p_i` in the Jacobians are the clone's first estimates (meant to keep the unobservable
   yaw/position gauge unobservable; plain EKF linearisation makes it spuriously observable).
8. **Null-space projection**: `U = svd(H_f)`, `N = U[:, 3:]`, `r_o = N' r`, `H_o = N' H_x` (feature eliminated).
9. **Chi² gate** `r_o' S⁻¹ r_o < chi2_95(2m - 3)`, with `S = H_o P H_o' + sigma² I`.
10. **Stack, QR-compress, EKF update** (Joseph form), inject `dx` into state and clones.
11. **Optional leg update** each frame: `z = v_body_leg`, `h = R' v`, `H_theta = [h]x`, `H_v = R'`,
    chi² 99 % gate (rejects foot slip). Where the FMCW LiDAR is present the same gate should compare against
    Doppler ego-velocity (as in `fmcw_lio_leg.patch`).
12. **Marginalise** the oldest clone (delete its rows/columns).

## What is simplified (and the next step)

- Extrinsics and time offset are known/perfect (no online calibration; OpenVINS has both).
- No camera-LiDAR coupling yet. The real integration is to add steps 3-10 to `FMCWLIO` as another measurement
  update on the same iESKF state, sharing the leg gate.
- Synthetic tracks (no image front end, no occlusion): KLT/descriptor failures are only modelled as 1 % gross
  outliers, 3 % per-frame drop-outs and finite track length.

## Shared-state fusion used here

`tools/lvk_fuse.py` keeps the MSCKF IMU state and applies the FMCW-LIO pose as a gated 6-DoF measurement, together with the camera and leg updates. On the MuJoCo sequences this matches the LiDAR ATE (about 0.014–0.023 m). The scan-to-map itself still runs in FMCW-LIO; the C++ side-car below is the remaining in-filter port.

## Integration into FMCWLIO (C++ port still open)

Not implemented because the C++ side could not be built or tested where this was written (no PCL/Eigen/cmake), and
untested filter code is worse than none. Plan:

1. `FMCWLIO` uses an iterated ESKF with a fixed-size covariance. A sliding window needs a growing one. Keep the existing
   filter untouched and hold the window in a side-car: clone poses `(R_i, p_i)` plus a joint covariance
   `[P_xx  P_xc; P_cx  P_cc]` where `P_xx` is the filter's own covariance (read through `filter_ptr_->getCovariance()`).
   Cloning at scan end copies the pose block of `P_xx` (`dtheta`, `dp` are the first and fourth 3-blocks of the
   FMCW-LIO state; check `StateBase` ordering).
2. After each LiDAR iteration the filter's correction `dx` must be mapped to the cross-covariance
   (`P_xc <- (I - K H) P_xc`). Easiest: expose `K` and `H` of the last `updateByLidar`/`updateByVelocity` and apply them to
   the side-car. This is the invasive part.
3. The feature update (`tools/msckf.py: _update_features`) is filter-agnostic: triangulate, null-space project, gate,
   and apply as one `updateByVelocity`-style update with a custom `H` that spans `[state | clones]`. Port it to
   Eigen as `msckf_update.hpp` (~150 lines: triangulate with LM, `Eigen::JacobiSVD` for `N`, chi² gate).
4. Share the Doppler slip gate: the camera update should be skipped (or R inflated) on frames where the leg/Doppler
   χ² test flags slip, since camera and legs are then in conflict.
5. Validate first on `sim.record` sequences with the head camera of `sim/render_cam.py`, replacing
   `tools/vio_frontend.py` tracks with a real KLT front end (OpenCV `calcOpticalFlowPyrLK`).
   This path is implemented in `tools/vio_mujoco.py`. On a 22 s `slab` recording the MuJoCo
   extrinsics (`P_BC = (0.08, 0, 0.46) m`) must be passed into the filter; using the synthetic
   lever arm `(0.07, 0, 0.12)` made the same run diverge.
