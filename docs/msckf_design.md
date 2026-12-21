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

`tools/lvk_fuse.py` keeps a separate MSCKF state and applies the FMCW-LIO pose as a gated 6-DoF measurement. `tools/run_lvk_tight.py` runs the side-car below: clones and the visual update sit on the FMCW-LIO covariance, and the IMU correction is written back before the pose is published. On the MuJoCo sequences the side-car ATE stays within 1 mm of FMCW-LIO + legs (`slab` 22 s 0.0130 m, `roof_boards` 0.0177 m, `slab` 40 s 0.0226 m).

## Integration into FMCWLIO

The side-car is `fmcw_lio_standalone/src/msckf_sidecar.cpp`. The FMCW-LIO state is 18-dimensional
`[dtheta, dv, dp, dbg, dba, dg]`. Each clone is `[dtheta, dp]`. The side-car stores `P_xc` and `P_cc`.
Propagator and updater copies apply the same left maps to `P_xc` that the filter applies to `P_xx`.
After the plane update, lost tracks are triangulated, null-space projected and gated, then the IMU
block of the correction is written back with `applyErrorState` and `setFilterCovariance`.
A rejected Doppler leg update skips that scan's visual update. Tracks are produced by
`tools/dump_cam_tracks.py` from the MuJoCo head camera. On a 22 s `slab` recording the camera
lever arm is `P_BC = (0.08, 0, 0.46) m`.
