# Running OpenVINS on the same trajectories

OpenVINS (https://github.com/rpng/open_vins, MSCKF) is built ROS-free:

```bash
./scripts/build_openvins.sh
OMP_NUM_THREADS=1 python3 tools/openvins/run_compare.py --seeds 0 1 2 --duration 20 --out results/vio
python3 tools/vio_bench.py --report-only --out results/vio
```

`scripts/build_openvins.sh` applies `tools/openvins/run_simulation_dump.patch` so the ROS-free
`run_simulation` binary writes TUM poses (`OV_TUM_EST` / `OV_TUM_GT`). OpenVINS is GPL-3.0 and stays
in gitignored `third_party/`.

## Fairness caveat

OpenVINS' built-in simulator fits a B-spline to a trajectory file and generates **its own** IMU and feature
measurements. It cannot ingest the measurements of `tools/vio_sim.py`. What is matched is the trajectory, the camera
model, the extrinsics, the IMU noise, the pixel noise and the frame rates. Feature layout, track lengths and
outliers differ, so differences of a few percent are not meaningful.

The `blackout` scenario (camera outage) and the leg-velocity update cannot be reproduced in OpenVINS' simulator.

## Parameters matched to `tools/vio_sim.py`

| Item | Value |
|---|---|
| camera | 640×480, fx=fy=400, cx=320, cy=240, pinhole, no distortion, 20 Hz |
| T_imu_cam | R_BC = Ry(8°)·[[0,0,1],[-1,0,0],[0,-1,0]], p_BC = (0.07, 0, 0.12) m |
| IMU | 200 Hz, gyro 1.7e-4 rad/s/√Hz, acc 2.0e-3 m/s²/√Hz, gyro RW 1.9e-5, acc RW 3.0e-3 |
| pixel noise | 1 px |
| features | `num_pts: 150` (rich), `20` (sparse); `max_clones: 11`; online calib off |
