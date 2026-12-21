# Running OpenVINS on the same trajectories

OpenVINS (https://github.com/rpng/open_vins, MSCKF) could **not** be built or run in the environment where this
benchmark was written (no ROS/OpenCV/Ceres, no permission to install). Everything below is therefore a harness
written from memory of the OpenVINS docs and is **untested**; check parameter names against your OpenVINS version
(`ov_msckf/config/rpng_sim/estimator_config.yaml` is the reference).

## Fairness caveat

OpenVINS' built-in simulator fits a B-spline to a trajectory file and generates **its own** IMU and feature
measurements. It cannot ingest the measurements of `tools/vio_sim.py`. What is matched is the trajectory, the camera
model, the extrinsics, the IMU noise, the pixel noise and the frame rates. Feature layout, track lengths and
outliers differ, so differences of a few percent are not meaningful. Use more seeds (`sim_seed_measurements`).

## Steps

```bash
# 1. trajectories (one dir per scenario/seed)
for s in 0 1 2 3 4; do python3 tools/vio_sim.py --scenario rich --seed $s --out data/vio/rich_s$s; done
# 2. build OpenVINS (ROS1/ROS2 per its docs), then per sequence:
#    ros2 run ov_msckf run_simulation tools/openvins/estimator_config.yaml     (set sim_traj_path and path_est inside)
# 3. copy OpenVINS' output (TUM: t x y z qx qy qz qw) to
#    results/vio/external/openvins/rich_s0.txt   (name = <scenario>_s<seed>.txt)
python3 tools/vio_bench.py --report-only --out results/vio     # adds an "openvins (external)" row
```

OpenVINS simulation timestamps may be offset from the trajectory time by a constant; if the report shows `–` for the
external row, shift the file's first column so the first pose has the same time as `gt.txt`.

## Parameters to match (`tools/vio_sim.py`)

| Item | Value |
|---|---|
| camera | 640×480, fx=fy=400, cx=320, cy=240, pinhole, no distortion, 20 Hz |
| T_imu_cam | R_BC = Ry(8°)·[[0,0,1],[-1,0,0],[0,-1,0]], p_BC = (0.07, 0, 0.12) m |
| IMU | 200 Hz, gyro 1.7e-4 rad/s/√Hz, acc 2.0e-3 m/s²/√Hz, gyro RW 1.9e-5, acc RW 3.0e-3 |
| pixel noise | 1 px |
| features | `num_pts: 150` (rich), `20` (sparse); `max_clones: 11`; `use_fej: true`; `calib_cam_extrinsics/intrinsics/timeoffset: false` |
| not reproducible | the `blackout` scenario (OpenVINS sim has no camera outage) and the leg-velocity update |
