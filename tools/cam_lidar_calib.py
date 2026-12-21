"""Camera-IMU and camera-LiDAR time-offset search, with delay compensation.

Synthetic path uses tools/vio_sim.py. MuJoCo path renders the head camera once,
runs the MSCKF, and scores a LiDAR timestamp shift against the LIO trajectory.

  OMP_NUM_THREADS=1 python3 tools/cam_lidar_calib.py --duration 16 --inject-ms 10
  MUJOCO_GL=egl python3 tools/cam_lidar_calib.py --seq data/slab --lio results/slab/fmcw4d_leg/poses_tum.txt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import msckf as M  # noqa: E402
import vio_sim as V  # noqa: E402
import vio_timecalib as TC  # noqa: E402
from evaluate import evaluate  # noqa: E402
from traj import first_pose_align, tum_to_Rp  # noqa: E402


def search_lidar_shift(lio_path, gt_t, gt_p, gt_R, offsets):
    t, p, R = tum_to_Rp(lio_path)
    p0, R0 = M.interp_pose(float(t[0]), gt_t, gt_p, gt_R)
    p_al, R_al = first_pose_align(t, p, R, float(t[0]), p0, R0)
    rows = []
    for off in offsets:
        err = []
        for ti, pi in zip(t, p_al):
            pg, _ = M.interp_pose(ti + float(off), gt_t, gt_p, gt_R)
            err.append(np.linalg.norm(pi - pg))
        ate = float(np.sqrt(np.mean(np.square(err)))) if err else float("inf")
        rows.append(dict(offset=float(off), ate=ate))
    best = min(rows, key=lambda r: r["ate"])
    return best, rows


def run_synth(duration, seed, inject_ms, max_ms, step_ms, use_leg):
    data = V.generate("rich", seed, duration)
    if abs(inject_ms) > 1e-9:
        data = TC.inject_delay(data, inject_ms * 1e-3)
    offs = np.arange(-max_ms, max_ms + 0.5 * step_ms, step_ms) * 1e-3
    best, rows = TC.search(data, offs, use_leg=use_leg)
    raw = TC.score(data, 0.0, use_leg=use_leg)
    cal = TC.score(data, best["offset"], use_leg=use_leg)
    return dict(best_ms=best["offset"] * 1e3, inject_ms=inject_ms,
                ate_raw=raw["ate"], ate_cal=cal["ate"], rows=rows)


def run_mujoco(seq, lio, out, t_max, inject_ms, max_ms, step_ms):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import vio_mujoco as VM
    from lvk_fuse import attach_lidar

    times, images, poses, meta = VM.render_sequence(seq, t_max=t_max)
    frames = VM.track_images(images)
    frames = [(float(t), ids, uv) for t, (_, ids, uv) in zip(times, frames)]
    data = VM.pack_dataset(seq, times, frames, poses)
    if abs(inject_ms) > 1e-9:
        data = TC.inject_delay(data, inject_ms * 1e-3)
    offs = np.arange(-max_ms, max_ms + 0.5 * step_ms, step_ms) * 1e-3
    best, rows = TC.search(data, offs, use_leg=True)
    raw = TC.score(data, 0.0, use_leg=True)
    cal = TC.score(data, best["offset"], use_leg=True)
    lidar = None
    if lio:
        data_l = attach_lidar(data, lio)
        # camera-LiDAR: shift the LIO clock and keep the camera offset at the recovered value
        lidar_rows = []
        for off in offs:
            d = dict(data_l)
            d["lidar_t"] = np.asarray(data_l["lidar_t"], float) + float(off)
            r = M.run(d, M.Config(use_leg=True, use_lidar=True, time_offset=best["offset"]))
            tmp_est = Path(out) / "_lvk.txt"
            tmp_gt = Path(out) / "_gt.txt"
            Path(out).mkdir(parents=True, exist_ok=True)
            V.write_tum(tmp_est, r["t"], r["p"], r["R"])
            ps, Rs = [], []
            for t in r["t"]:
                p, Rm = M.interp_pose(t, data["gt_all_t"], data["gt_all_p"], data["gt_all_R"])
                ps.append(p); Rs.append(Rm)
            V.write_tum(tmp_gt, r["t"], np.asarray(ps), np.asarray(Rs))
            ev = evaluate(str(tmp_est), str(tmp_gt))
            ate = float("inf") if ev.get("failed") else float(ev["ate_rmse"])
            lidar_rows.append(dict(offset=float(off), ate=ate))
        lidar = dict(best=min(lidar_rows, key=lambda r: r["ate"]), rows=lidar_rows)
        lidar_gt = search_lidar_shift(lio, data["gt_all_t"], data["gt_all_p"], data["gt_all_R"], offs)
    else:
        lidar_gt = None
    payload = dict(scene=meta["scene"], cam_best_ms=best["offset"] * 1e3, inject_ms=inject_ms,
                   ate_raw=raw["ate"], ate_cal=cal["ate"], cam_rows=rows,
                   lidar=lidar, lidar_gt=None if lidar_gt is None else
                   dict(best_ms=lidar_gt[0]["offset"] * 1e3, ate=lidar_gt[0]["ate"], rows=lidar_gt[1]))
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "metrics.json").write_text(json.dumps(payload, indent=2))
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq")
    ap.add_argument("--lio")
    ap.add_argument("--out", default="results/calib")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=16.0)
    ap.add_argument("--t-max", type=float, default=None)
    ap.add_argument("--inject-ms", type=float, default=0.0)
    ap.add_argument("--max-ms", type=float, default=20.0)
    ap.add_argument("--step-ms", type=float, default=5.0)
    ap.add_argument("--use-leg", action="store_true")
    a = ap.parse_args()
    if a.seq:
        r = run_mujoco(a.seq, a.lio, a.out, a.t_max, a.inject_ms, a.max_ms, a.step_ms)
        print(f"camera best {r['cam_best_ms']:.1f} ms  raw ATE {r['ate_raw']:.3f} -> {r['ate_cal']:.3f} m")
        if r.get("lidar"):
            print(f"camera-LiDAR best {r['lidar']['best']['offset']*1e3:.1f} ms  ATE {r['lidar']['best']['ate']:.3f} m")
        if r.get("lidar_gt"):
            print(f"LiDAR vs GT best {r['lidar_gt']['best_ms']:.1f} ms  RMSE {r['lidar_gt']['ate']:.3f} m")
    else:
        r = run_synth(a.duration, a.seed, a.inject_ms, a.max_ms, a.step_ms, a.use_leg)
        print(f"best {r['best_ms']:.1f} ms  injected {a.inject_ms:.1f} ms  "
              f"ATE {r['ate_raw']:.3f} -> {r['ate_cal']:.3f} m")


if __name__ == "__main__":
    main()
