"""Shared-state LiDAR-visual-kinematic fusion on a MuJoCo sequence.

FMCW-LIO poses, MSCKF visual updates and leg velocity correct one IMU-centric
filter. This is state-level coupling: the LiDAR scan-to-map still runs in
FMCW-LIO, then its pose is a 6-DoF measurement on the MSCKF state.

  MUJOCO_GL=egl python3 tools/lvk_fuse.py --seq data/slab --lio results/slab/fmcw4d_leg/poses_tum.txt --out results/slab/lvk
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
import vio_mujoco as VM  # noqa: E402
import vio_sim as V  # noqa: E402
from evaluate import evaluate  # noqa: E402
from traj import first_pose_align, tum_to_Rp  # noqa: E402


def attach_lidar(data, lio_path):
    t, p, R = tum_to_Rp(lio_path)
    p_al, R_al = first_pose_align(t, p, R, float(data["gt_t"][0]), data["gt_p"][0], data["R_gt0"])
    data = dict(data)
    data["lidar_t"], data["lidar_p"], data["lidar_R"] = t, p_al, R_al
    return data


def run_seq(seq, lio_path, out, t_max=None, use_leg=True):
    os.environ.setdefault("MUJOCO_GL", "egl")
    times, images, poses, meta = VM.render_sequence(seq, t_max=t_max)
    frames = VM.track_images(images)
    frames = [(float(t), ids, uv) for t, (_, ids, uv) in zip(times, frames)]
    data = VM.pack_dataset(seq, times, frames, poses)
    data = attach_lidar(data, lio_path)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    configs = [
        ("msckf_leg", M.Config(use_leg=use_leg)),
        ("lvk", M.Config(use_leg=use_leg, use_lidar=True)),
        ("lvk_noleg", M.Config(use_leg=False, use_lidar=True)),
    ]
    results = {}
    for name, cfg in configs:
        r = M.run(data, cfg)
        V.write_tum(out / f"{name}.txt", r["t"], r["p"], r["R"])
        ps, Rs = [], []
        for t in r["t"]:
            p, Rm = M.interp_pose(t, data["gt_all_t"], data["gt_all_p"], data["gt_all_R"])
            ps.append(p); Rs.append(Rm)
        V.write_tum(out / "gt.txt", r["t"], np.asarray(ps), np.asarray(Rs))
        ev = evaluate(str(out / f"{name}.txt"), str(out / "gt.txt"))
        ev.update(runtime=r["runtime"], nees_p=r["nees_p"], stats=r["stats"])
        results[name] = ev
        print(f"{name}: " + ("FAILED " + ev.get("reason", "") if ev.get("failed")
                             else f"ATE {ev['ate_rmse']:.3f} m  end {ev['final_err']:.3f} m"),
              flush=True)
    (out / "metrics.json").write_text(json.dumps(dict(scene=meta["scene"], results=results), indent=2))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--lio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t-max", type=float, default=None)
    a = ap.parse_args()
    run_seq(a.seq, a.lio, a.out, t_max=a.t_max)


if __name__ == "__main__":
    main()
