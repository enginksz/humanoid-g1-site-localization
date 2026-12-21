"""Run OpenVINS on the same synthetic humanoid trajectories as tools/vio_bench.py.

OpenVINS' simulator fits a B-spline to the exported 200 Hz pose file and
generates its own IMU / feature measurements. The comparison is therefore
trajectory-matched, not measurement-matched.

  ./scripts/build_openvins.sh
  OMP_NUM_THREADS=1 python3 tools/openvins/run_compare.py --seeds 0 1 2 --duration 20 --out results/vio
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import msckf as M  # noqa: E402
import vio_sim as V  # noqa: E402
from tools.evaluate import evaluate  # noqa: E402
from tools.seqio import read_tum  # noqa: E402

BIN = ROOT / "third_party" / "open_vins_build" / "run_simulation"
CFG_DIR = Path(__file__).resolve().parent / "g1_sim"


def _T_imu_cam():
    R, p = V.R_BC, V.P_BC
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def write_configs(num_pts: int, traj: Path, out_est: Path, seed: int = 0, cfg_dir: Path | None = None):
    cfg_dir = CFG_DIR if cfg_dir is None else Path(cfg_dir)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    T = _T_imu_cam()
    rows = "\n    ".join("- [" + ", ".join(f"{x:.10f}" for x in T[i]) + "]" for i in range(4))
    (cfg_dir / "kalibr_imu_chain.yaml").write_text(
        """%YAML:1.0
imu0:
  T_i_b:
    - [1.0, 0.0, 0.0, 0.0]
    - [0.0, 1.0, 0.0, 0.0]
    - [0.0, 0.0, 1.0, 0.0]
    - [0.0, 0.0, 0.0, 1.0]
  accelerometer_noise_density: 2.0000e-3
  accelerometer_random_walk: 3.0000e-3
  gyroscope_noise_density: 1.7000e-4
  gyroscope_random_walk: 1.9000e-5
  rostopic: /imu0
  time_offset: 0.0
  update_rate: 200.0
  model: "kalibr"
  Tw:
    - [1.0, 0.0, 0.0]
    - [0.0, 1.0, 0.0]
    - [0.0, 0.0, 1.0]
  R_IMUtoGYRO:
    - [1.0, 0.0, 0.0]
    - [0.0, 1.0, 0.0]
    - [0.0, 0.0, 1.0]
  Ta:
    - [1.0, 0.0, 0.0]
    - [0.0, 1.0, 0.0]
    - [0.0, 0.0, 1.0]
  R_IMUtoACC:
    - [1.0, 0.0, 0.0]
    - [0.0, 1.0, 0.0]
    - [0.0, 0.0, 1.0]
  Tg:
    - [0.0, 0.0, 0.0]
    - [0.0, 0.0, 0.0]
    - [0.0, 0.0, 0.0]
"""
    )
    (cfg_dir / "kalibr_imucam_chain.yaml").write_text(
        f"""%YAML:1.0
cam0:
  T_imu_cam:
    - {rows}
  cam_overlaps: []
  camera_model: pinhole
  distortion_coeffs: [0.0, 0.0, 0.0, 0.0]
  distortion_model: radtan
  intrinsics: [400.0, 400.0, 320.0, 240.0]
  resolution: [640, 480]
  rostopic: /cam0/image_raw
"""
    )
    (cfg_dir / "estimator_config.yaml").write_text(
        f"""%YAML:1.0
verbosity: "WARNING"
use_fej: true
integration: "rk4"
use_stereo: false
max_cameras: 1
calib_cam_extrinsics: false
calib_cam_intrinsics: false
calib_cam_timeoffset: false
calib_imu_intrinsics: false
calib_imu_g_sensitivity: false
max_clones: 11
max_slam: 50
max_slam_in_update: 25
max_msckf_in_update: 10
dt_slam_delay: 2
gravity_mag: 9.81
feat_rep_msckf: "GLOBAL_3D"
feat_rep_slam: "GLOBAL_3D"
feat_rep_aruco: "GLOBAL_3D"
try_zupt: false
zupt_chi2_multipler: 0
zupt_max_velocity: 0.1
zupt_noise_multiplier: 1
zupt_max_disparity: 0
zupt_only_at_beginning: false
init_window_time: 2.0
init_imu_thresh: 1.0
init_max_disparity: 1.5
init_max_features: 15
init_dyn_use: true
init_dyn_mle_opt_calib: false
init_dyn_mle_max_iter: 20
init_dyn_mle_max_time: 0.5
init_dyn_mle_max_threads: 1
init_dyn_num_pose: 6
init_dyn_min_deg: 10.0
init_dyn_inflation_ori: 10
init_dyn_inflation_vel: 100
init_dyn_inflation_bg: 10
init_dyn_inflation_ba: 100
init_dyn_min_rec_cond: 1e-15
init_dyn_bias_g: [0.0, 0.0, 0.0]
init_dyn_bias_a: [0.0, 0.0, 0.0]
record_timing_information: false
record_timing_filepath: "/tmp/ov_traj_timing.txt"
save_total_state: false
filepath_est: "{out_est}"
use_klt: true
num_pts: {int(num_pts)}
fast_threshold: 15
grid_x: 8
grid_y: 6
min_px_dist: 12
knn_ratio: 0.70
track_frequency: 21.0
downsample_cameras: false
num_opencv_threads: 1
histogram_method: "HISTOGRAM"
use_aruco: false
num_aruco: 1024
downsize_aruco: false
up_aruco_sigma_px: 1
up_aruco_chi2_multipler: 1
up_msckf_sigma_px: 1
up_msckf_chi2_multipler: 1
up_slam_sigma_px: 1
up_slam_chi2_multipler: 1
use_mask: false
relative_config_imu: "kalibr_imu_chain.yaml"
relative_config_imucam: "kalibr_imucam_chain.yaml"
sim_seed_state_init: 0
sim_seed_preturb: 0
sim_seed_measurements: {int(seed)}
sim_do_perturbation: false
sim_traj_path: "{traj}"
sim_distance_threshold: 0.4
sim_freq_cam: 20
sim_freq_imu: 200
sim_min_feature_gen_dist: 1.5
sim_max_feature_gen_dist: 8.0
"""
    )
    return cfg_dir / "estimator_config.yaml"


def jpl_to_tum(src: Path, dst: Path):
    """Convert an OpenVINS pose dump to TUM (t x y z qx qy qz qw)."""
    rows = []
    if not src.exists() or src.stat().st_size == 0:
        dst.write_text("")
        return 0
    a = np.loadtxt(src)
    if a.ndim == 1:
        a = a[None]
    for r in a:
        t, p, q = r[0], r[1:4], r[4:8]
        # Dump is JPL q_GtoI xyzw. OpenVINS' own note: that xyzw is Hamilton R_ItoG.
        rows.append((t, p, q))
    with open(dst, "w") as f:
        for t, p, q in rows:
            f.write(f"{t:.6f} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")
    return len(rows)


def run_one(scen, seed, duration, out):
    if not BIN.exists():
        raise SystemExit(f"missing {BIN}; run ./scripts/build_openvins.sh")
    d = V.generate(scen, seed, duration)
    out = Path(out)
    ext = out / "external" / "openvins"
    ext.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        traj = tmp / "traj.txt"
        V.write_tum(traj, d["gt_all_t"], d["gt_all_p"], d["gt_all_R"])
        npts = 20 if scen == "sparse" else 150
        raw_est, raw_gt = tmp / "est_jpl.txt", tmp / "gt_jpl.txt"
        cfg_dir = tmp / "cfg"
        cfg = write_configs(npts, traj.resolve(), raw_est, seed=seed, cfg_dir=cfg_dir)
        env = os.environ.copy()
        env["OV_TUM_EST"] = str(raw_est)
        env["OV_TUM_GT"] = str(raw_gt)
        env["OMP_NUM_THREADS"] = "1"
        r = subprocess.run([str(BIN), str(cfg)], cwd=str(cfg_dir), env=env, capture_output=True, text=True)
        (ext / f"{scen}_s{seed}.log").write_text(r.stdout[-8000:] + "\n--- stderr\n" + r.stderr[-8000:])
        if r.returncode != 0:
            return dict(failed=True, reason=f"openvins exit {r.returncode}: {(r.stderr or r.stdout)[-200:]}")
        est = ext / f"{scen}_s{seed}.txt"
        gt = tmp / "gt_tum.txt"
        n = jpl_to_tum(raw_est, est)
        jpl_to_tum(raw_gt, gt)
        if n < 10:
            return dict(failed=True, reason=f"only {n} OpenVINS poses")
        ev_ov = evaluate(str(est), str(gt)) if Path(gt).stat().st_size else dict(failed=True)
        our_gt = tmp / "our_gt.txt"
        te, _, _ = read_tum(est)
        ps, Rs = [], []
        for t in te:
            p, Rm = M.interp_pose(t, d["gt_all_t"], d["gt_all_p"], d["gt_all_R"])
            ps.append(p); Rs.append(Rm)
        V.write_tum(our_gt, te, np.asarray(ps), np.asarray(Rs))
        ev_our = evaluate(str(est), str(our_gt))
        ev = ev_our if not ev_our.get("failed") else ev_ov
        ev["ate_vs_openvins_gt"] = None if ev_ov.get("failed") else ev_ov["ate_rmse"]
        ev["n_poses"] = n
        return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--scenarios", nargs="+", default=["rich", "sparse"])
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--out", default="results/vio")
    a = ap.parse_args()
    summary = {}
    for scen in a.scenarios:
        for seed in a.seeds:
            ev = run_one(scen, seed, a.duration, a.out)
            summary.setdefault(scen, {})[str(seed)] = ev
            if ev.get("failed"):
                print(f"{scen} s{seed}: FAILED {ev.get('reason')}", flush=True)
            else:
                extra = ev.get("ate_vs_openvins_gt")
                extra_s = "" if extra is None else f"  ovGT {extra:.3f}"
                print(f"{scen} s{seed}: ATE {ev['ate_rmse']:.3f} m  end {ev['final_err']:.3f} m{extra_s}", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "openvins_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
