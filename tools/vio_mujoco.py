"""Run the MSCKF on a MuJoCo G1 sequence using the head camera.

Renders the same OpenCV camera as sim/render_cam.py (LiDAR pose, 8 deg down),
tracks Shi-Tomasi corners with pyramidal Lucas-Kanade, and feeds the tracks
plus the recorded IMU (and optional leg velocity) to tools/msckf.py.

  MUJOCO_GL=egl python3 tools/vio_mujoco.py --seq data/slab --out results/slab/msckf
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from sim.render_cam import P_BC, R_BCV, build_render_model, cam_c2w  # noqa: E402
from tools.evaluate import evaluate  # noqa: E402
from tools.legodo import leg_velocity  # noqa: E402
from tools.seqio import read_gt, read_imu, read_meta  # noqa: E402
import msckf as M  # noqa: E402
import vio_sim as V  # noqa: E402

W, H = 640, 480
# fy = 0.5 * H / tan(fovy/2) = 400  ->  fovy = 2 atan(240/400)
FOVY = float(np.degrees(2.0 * np.arctan(0.5 * H / 400.0)))


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def track_images(images):
    """KLT tracks. Returns frames [(t_unused, ids, uv), ...] aligned with images."""
    pts = np.zeros((0, 1, 2), np.float32)
    ids = np.zeros(0, int)
    nid = 0
    prev = None
    frames = []
    feat_params = dict(maxCorners=180, qualityLevel=0.01, minDistance=12, blockSize=7)
    lk = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    for img in images:
        g = _gray(img)
        if prev is not None and len(pts):
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev, nxt, None, **lk)
            fb = np.linalg.norm(pts.reshape(-1, 2) - back.reshape(-1, 2), axis=1)
            keep = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.8)
            uv = nxt.reshape(-1, 2)
            keep &= (uv[:, 0] > 8) & (uv[:, 0] < W - 8) & (uv[:, 1] > 8) & (uv[:, 1] < H - 8)
            pts = uv[keep].reshape(-1, 1, 2).astype(np.float32)
            ids = ids[keep]
        if len(pts) < 150:
            mask = np.full((H, W), 255, np.uint8)
            for x, y in pts.reshape(-1, 2):
                cv2.circle(mask, (int(x), int(y)), 12, 0, -1)
            new = cv2.goodFeaturesToTrack(g, mask=mask, **feat_params)
            if new is not None:
                need = 150 - len(pts)
                add = new[:need]
                pts = add if len(pts) == 0 else np.vstack([pts, add])
                ids = np.concatenate([ids, np.arange(nid, nid + len(add))])
                nid += len(add)
        frames.append((0.0, ids.copy(), pts.reshape(-1, 2).copy()))
        prev = g
    return frames


def render_sequence(seq, hz=20.0, t_max=None):
    meta = read_meta(seq)
    gt = read_gt(seq)
    t, p, q = gt["t"], gt["p"], gt["q"]
    t0 = float(t[0] + meta.get("t_stand", 2.5))
    t1 = float(t[-1] if t_max is None else min(t[-1], t[0] + t_max))
    times = np.arange(t0, t1 - 1e-3, 1.0 / hz)
    model = build_render_model(meta["scene"], seed=0)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head")
    model.cam_fovy[cam_id] = FOVY
    data = mujoco.MjData(model)
    mocap = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cam_rig")]
    renderer = mujoco.Renderer(model, H, W)
    images, poses = [], []
    for tq in times:
        k = int(np.clip(np.searchsorted(t, tq), 1, len(t) - 1))
        k = k - 1 if abs(t[k - 1] - tq) < abs(t[k] - tq) else k
        T = cam_c2w(p[k], q[k])
        data.mocap_pos[mocap] = T[:3, 3]
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, T[:3, :3].reshape(-1).copy())
        data.mocap_quat[mocap] = quat
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam_id)
        images.append(renderer.render().copy())
        poses.append((float(t[k]), p[k].copy(), q[k].copy()))
    renderer.close()
    return times, images, poses, meta


def pack_dataset(seq, times, frames, poses):
    imu = read_imu(seq)
    gt = read_gt(seq)
    t_imu = imu[:, 0]
    # drop the last sample so gyro[k] always has a following timestamp
    n = len(t_imu) - 1
    t_imu, gyro, acc = t_imu[:n + 1], imu[:n, 1:4], imu[:n, 4:7]
    cam_k = np.array([int(np.clip(np.searchsorted(t_imu, tq), 1, n)) for tq in times], int)
    # body-frame GT at camera times
    gt_p, gt_R = [], []
    for _, pw, qw in poses:
        gt_p.append(pw)
        gt_R.append(V.quat_to_R_wxyz(qw) if hasattr(V, "quat_to_R_wxyz") else _R_wxyz(qw))
    gt_R = np.stack(gt_R)
    gt_all_R = np.stack([_R_wxyz(q) for q in gt["q"]])
    lv = None
    seq = Path(seq)
    if not (seq / "legvel.bin").exists():
        try:
            leg_velocity(seq)
        except Exception:
            lv = None
    if (seq / "legvel.bin").exists():
        raw = np.fromfile(seq / "legvel.bin", dtype=np.float64).reshape(-1, 6)
        lv = np.zeros((len(times), 3))
        for i, tq in enumerate(times):
            j = int(np.clip(np.searchsorted(raw[:, 0], tq), 0, len(raw) - 1))
            lv[i] = raw[j, 1:4]
    data = dict(
        t_imu=t_imu, gyro=gyro, acc=acc, cam_k=cam_k, frames=frames,
        legv=lv if lv is not None else np.zeros((len(times), 3)),
        gt_t=np.array([p[0] for p in poses]), gt_p=np.asarray(gt_p), gt_R=gt_R,
        R_gt0=gt_R[0], gt_all_t=gt["t"], gt_all_p=gt["p"], gt_all_R=gt_all_R,
        t_init=float(times[0]), scenario="mujoco", seed=0,
        cam=dict(fx=400.0, fy=400.0, cx=W / 2, cy=H / 2, w=W, h=H),
        R_BC=R_BCV, P_BC=P_BC,
    )
    return data


def _R_wxyz(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def run_seq(seq, out, t_max=None, use_leg=True):
    os.environ.setdefault("MUJOCO_GL", "egl")
    times, images, poses, meta = render_sequence(seq, t_max=t_max)
    frames = track_images(images)
    frames = [(float(t), ids, uv) for t, (_, ids, uv) in zip(times, frames)]
    data = pack_dataset(seq, times, frames, poses)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, cfg in [("msckf", M.Config(use_leg=False)),
                      ("msckf_leg", M.Config(use_leg=use_leg and data["legv"] is not None))]:
        r = M.run(data, cfg)
        V.write_tum(out / f"{name}.txt", r["t"], r["p"], r["R"])
        gt_path = out / "gt.txt"
        ps, Rs = [], []
        for t in r["t"]:
            p, R = M.interp_pose(t, data["gt_all_t"], data["gt_all_p"], data["gt_all_R"])
            ps.append(p); Rs.append(R)
        V.write_tum(gt_path, r["t"], np.asarray(ps), np.asarray(Rs))
        ev = evaluate(str(out / f"{name}.txt"), str(gt_path))
        ev.update(runtime=r["runtime"], nees_p=r["nees_p"], stats=r["stats"],
                  mean_tracks=float(np.mean([len(f[1]) for f in frames])))
        results[name] = ev
        print(f"{name}: " + ("FAILED " + ev.get("reason", "") if ev.get("failed")
                             else f"ATE {ev['ate_rmse']:.3f} m  end {ev['final_err']:.3f} m  "
                                  f"NEES {r['nees_p']:.2f}  tracks {ev['mean_tracks']:.0f}"),
              flush=True)
    (out / "metrics.json").write_text(json.dumps(dict(scene=meta["scene"], results=results), indent=2))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t-max", type=float, default=None)
    a = ap.parse_args()
    run_seq(a.seq, a.out, t_max=a.t_max)


if __name__ == "__main__":
    main()
