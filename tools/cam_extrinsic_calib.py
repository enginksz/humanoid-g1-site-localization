"""Recover a camera-IMU extrinsic error by scoring MSCKF trajectories.

The head camera and the FMCW LiDAR share the head mount, so the camera-IMU
extrinsic is the camera-LiDAR extrinsic composed with the known LiDAR-IMU pose.

  OMP_NUM_THREADS=1 python3 tools/cam_extrinsic_calib.py --duration 16 --rot-deg 2 --trans 0.03
  MUJOCO_GL=egl python3 tools/cam_extrinsic_calib.py --seq data/slab --t-max 10 --rot-deg 2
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
from evaluate import evaluate  # noqa: E402


def score(data, rot_deg, trans):
    r = M.run(data, M.Config(use_leg=True, ext_rot_err_deg=rot_deg, ext_trans_err=trans))
    tmp = Path("/tmp/cam_ext_score")
    tmp.mkdir(exist_ok=True)
    V.write_tum(tmp / "est.txt", r["t"], r["p"], r["R"])
    gt_t = data.get("gt_all_t", data["gt_t"])
    gt_p = data.get("gt_all_p", data["gt_p"])
    gt_R = data.get("gt_all_R", data["gt_R"])
    ps, Rs = [], []
    for t in r["t"]:
        p, Rm = M.interp_pose(t, gt_t, gt_p, gt_R)
        ps.append(p)
        Rs.append(Rm)
    V.write_tum(tmp / "gt.txt", r["t"], np.asarray(ps), np.asarray(Rs))
    ev = evaluate(str(tmp / "est.txt"), str(tmp / "gt.txt"))
    if ev.get("failed"):
        return float("inf")
    # SE(3) ATE can prefer a wrong extrinsic; the first-pose end error cannot realign it away
    return float(ev["final_err"])


def search(data, rot_inject, trans_inject, rot_max, trans_max, rot_step, trans_step):
    # The filter is given the nominal extrinsic plus the injected error.
    # Search subtracts a candidate correction from that error.
    # Rotation and translation errors interact, so the search is a joint grid.
    rows = []
    best = None
    for rot in np.arange(-rot_max, rot_max + 0.5 * rot_step, rot_step):
        for trans in np.arange(-trans_max, trans_max + 0.5 * trans_step, trans_step):
            ate = score(data, rot_inject - float(rot), trans_inject - float(trans))
            row = dict(rot_deg=float(rot), trans_m=float(trans), ate=ate)
            rows.append(row)
            if best is None or ate < best["ate"]:
                best = row
    raw = score(data, rot_inject, trans_inject)
    cal = best["ate"]
    return dict(inject_rot_deg=rot_inject, inject_trans_m=trans_inject,
                best_rot_deg=best["rot_deg"], best_trans_m=best["trans_m"],
                end_raw=raw, end_cal=cal, rows=rows)


def load_mujoco(seq, t_max):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import vio_mujoco as VM
    times, images, poses, meta = VM.render_sequence(seq, t_max=t_max)
    frames = VM.track_images(images)
    frames = [(float(t), ids, uv) for t, (_, ids, uv) in zip(times, frames)]
    return VM.pack_dataset(seq, times, frames, poses), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq")
    ap.add_argument("--out", default="results/calib_ext")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=16.0)
    ap.add_argument("--t-max", type=float, default=10.0)
    ap.add_argument("--rot-deg", type=float, default=2.0)
    ap.add_argument("--trans", type=float, default=0.03)
    ap.add_argument("--rot-max", type=float, default=3.0)
    ap.add_argument("--trans-max", type=float, default=0.05)
    ap.add_argument("--rot-step", type=float, default=0.5)
    ap.add_argument("--trans-step", type=float, default=0.01)
    a = ap.parse_args()
    if a.seq:
        data, meta = load_mujoco(a.seq, a.t_max)
        scene = meta["scene"]
    else:
        data = V.generate("rich", a.seed, a.duration)
        scene = "synth_rich"
    result = search(data, a.rot_deg, a.trans, a.rot_max, a.trans_max, a.rot_step, a.trans_step)
    result["scene"] = scene
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"{scene}: recovered rot {result['best_rot_deg']:.2f} deg "
          f"(injected {a.rot_deg:.2f}), trans {result['best_trans_m']*100:.1f} cm "
          f"(injected {a.trans*100:.1f}), end error {result['end_raw']:.3f} -> {result['end_cal']:.3f} m")


if __name__ == "__main__":
    main()
