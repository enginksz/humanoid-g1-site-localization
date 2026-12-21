"""IMU and leg-velocity check on a real Unitree G1 clip.

The clip is the public Open-IO/humanoid-g1-odometry test sequence. It has the
pelvis IMU, 29 joint states and a SuperOdom pose. It has no FMCW LiDAR and no
foot contact force, so stance is taken from the lower sole.

  python3 tools/eval_real_g1.py --clip /home/eng/g1_real/clip --out results/real_g1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from evaluate import evaluate  # noqa: E402

G1_29 = ROOT / "third_party/unitree_rl_gym/resources/robots/g1_description/g1_29dof.xml"
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
SOLE_OFFSET = np.array([0.035, 0.0, -0.03])
G_W = np.array([0.0, 0.0, -9.81])


def quat_xyzw_to_R(q):
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def write_tum(path, t, p, R):
    with open(path, "w") as f:
        for ti, pi, Ri in zip(t, p, R):
            # rotation matrix to xyzw
            q = np.empty(4)
            tr = np.trace(Ri)
            if tr > 0:
                s = 0.5 / np.sqrt(tr + 1.0)
                q[3] = 0.25 / s
                q[0] = (Ri[2, 1] - Ri[1, 2]) * s
                q[1] = (Ri[0, 2] - Ri[2, 0]) * s
                q[2] = (Ri[1, 0] - Ri[0, 1]) * s
            else:
                q[:] = [1, 0, 0, 0]
            f.write(f"{ti:.6f} {pi[0]:.6f} {pi[1]:.6f} {pi[2]:.6f} "
                    f"{q[0]:.7f} {q[1]:.7f} {q[2]:.7f} {q[3]:.7f}\n")


class Leg29:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(G1_29))
        self.d = mujoco.MjData(self.m)
        self.feet = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n) for n in FOOT_BODIES]
        self.jacp = np.zeros((3, self.m.nv))

    def sole(self, q29, k):
        d = self.d
        d.qpos[:3] = 0.0
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[7:] = q29
        mujoco.mj_fwdPosition(self.m, d)
        bid = self.feet[k]
        R = d.xmat[bid].reshape(3, 3)
        p = d.xpos[bid] + R @ SOLE_OFFSET
        mujoco.mj_jac(self.m, d, self.jacp, None, p, bid)
        # pelvis is the free joint; body-frame sole uses identity base
        return p.copy(), self.jacp[:, 6:].copy()


def leg_body_velocity(clip, t, gyro, q, dq):
    kin = Leg29()
    v = np.zeros((len(t), 3))
    used = np.zeros(len(t), dtype=int)
    prev_z = None
    for i in range(len(t)):
        soles = []
        for k in range(2):
            p, J = kin.sole(q[i], k)
            vk = -(np.cross(gyro[i], p) + J @ dq[i])
            soles.append((p[2], vk))
        z = np.array([s[0] for s in soles])
        # lower sole is the stance candidate; both if they are within 1.5 cm
        stance = z <= (z.min() + 0.015)
        if stance.any():
            v[i] = np.mean([soles[k][1] for k in range(2) if stance[k]], axis=0)
            used[i] = int(stance.sum())
        prev_z = z
    return v, used


def integrate_leg(t, gyro, v_b, used, R_gt, p0):
    p = p0.copy()
    ps = [p.copy()]
    Rs = [R_gt[0].copy()]
    for i in range(1, len(t)):
        dt = float(t[i] - t[i - 1])
        R = R_gt[i - 1]
        vb = v_b[i - 1] if used[i - 1] else np.zeros(3)
        p = p + R @ vb * dt
        ps.append(p.copy())
        Rs.append(R_gt[i].copy())
    return np.asarray(ps), Rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", default="results/real_g1")
    a = ap.parse_args()
    clip = Path(a.clip)
    t = np.load(clip / "time_ns.npy").astype(np.float64) * 1e-9
    t = t - t[0]
    imu = np.load(clip / "imus.npy")[0].astype(np.float64)
    pose = np.load(clip / "pose.npy")[0].astype(np.float64)
    joints = np.load(clip / "joints.npy").astype(np.float64)
    acc, gyro, gt_vel = imu[:, 0:3], imu[:, 3:6], imu[:, 6:9]
    q, dq = joints[:, :, 0], joints[:, :, 1]
    R_gt = np.stack([quat_xyzw_to_R(pq[3:]) for pq in pose])
    p_gt = pose[:, :3]

    # 20 Hz is enough for the trajectory metrics and keeps the leg FK tractable
    step = max(1, int(round(0.05 / np.median(np.diff(t)))))
    sl = slice(None, None, step)
    t_s, acc_s, gyro_s = t[sl], acc[sl], gyro[sl]
    q_s, dq_s, R_s, p_s = q[sl], dq[sl], R_gt[sl], p_gt[sl]
    gt_vel_s = gt_vel[sl]

    v_leg, used = leg_body_velocity(clip, t_s, gyro_s, q_s, dq_s)
    mask = used > 0
    leg_rmse = float(np.sqrt(np.mean(np.sum((v_leg[mask] - gt_vel_s[mask]) ** 2, axis=1)))) if mask.any() else float("nan")

    # seed velocity from the first reference body velocity so the IMU check
    # measures drift after the start, not an unknown initial speed
    R = R_s[0].copy()
    v = R_s[0] @ gt_vel_s[0]
    p = p_s[0].copy()
    p_imu = [p.copy()]
    R_imu = [R.copy()]
    for i in range(1, len(t_s)):
        dt = float(t_s[i] - t_s[i - 1])
        w = gyro_s[i - 1]
        ang = np.linalg.norm(w) * dt
        if ang < 1e-9:
            dR = np.eye(3)
        else:
            k = w / np.linalg.norm(w)
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            dR = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)
        acc_w = R @ acc_s[i - 1] + G_W
        p = p + v * dt + 0.5 * acc_w * dt * dt
        v = v + acc_w * dt
        R = R @ dR
        p_imu.append(p.copy())
        R_imu.append(R.copy())
    p_imu, R_imu = np.asarray(p_imu), R_imu

    p_leg, R_leg = integrate_leg(t_s, gyro_s, v_leg, used, R_s, p_s[0])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_tum(out / "gt.txt", t_s, p_s, R_s)
    write_tum(out / "imu.txt", t_s, p_imu, R_imu)
    write_tum(out / "leg.txt", t_s, p_leg, R_leg)
    ev_imu = evaluate(str(out / "imu.txt"), str(out / "gt.txt"))
    ev_leg = evaluate(str(out / "leg.txt"), str(out / "gt.txt"))
    payload = dict(
        clip=str(clip),
        duration_s=float(t_s[-1]),
        path_m=float(np.linalg.norm(np.diff(p_s, axis=0), axis=1).sum()),
        samples=int(len(t_s)),
        leg_stance_frac=float(mask.mean()),
        leg_vel_rmse_mps=leg_rmse,
        imu=ev_imu,
        leg=ev_leg,
        note="SuperOdom pose is the reference. No FMCW LiDAR in this clip.",
    )
    (out / "metrics.json").write_text(json.dumps(payload, indent=2))
    print(f"clip {payload['duration_s']:.1f} s  path {payload['path_m']:.1f} m")
    print(f"leg velocity RMSE {leg_rmse:.3f} m/s  stance {payload['leg_stance_frac']:.2f}")
    print(f"IMU ATE {ev_imu.get('ate_rmse')}  leg ATE {ev_leg.get('ate_rmse')}")


if __name__ == "__main__":
    main()
