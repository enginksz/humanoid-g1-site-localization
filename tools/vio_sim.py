"""Synthetic humanoid head-camera dataset for visual-inertial estimators (numpy only).

Generates a walking-gait trajectory (bob, sway, head scan), a 200 Hz MEMS IMU with bias random walk, a 20 Hz
pinhole camera with a feature tracker model (finite track length, drop-outs, gross outliers) and a body-frame leg
velocity measurement with foot-slip episodes. Ground truth is exact, so estimator errors are not confounded by
rendering or by the tracker front end. Occlusion is not modelled.

  python3 tools/vio_sim.py --scenario rich --seed 0 --out /tmp/seq     # writes gt.txt (TUM) for external tools
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

G_W = np.array([0.0, 0.0, -9.81])
IMU_HZ, CAM_HZ = 200, 20
T_STAND = 3.0
T_INIT = 2.5            # static initialisation window [s]

# camera intrinsics (pinhole, no distortion) and extrinsics body<-camera (OpenCV axes)
CAM = dict(fx=400.0, fy=400.0, cx=320.0, cy=240.0, w=640, h=480)
PITCH_DOWN = np.radians(8.0)
R_BC = np.array([[np.cos(PITCH_DOWN), 0, np.sin(PITCH_DOWN)], [0, 1, 0],
                 [-np.sin(PITCH_DOWN), 0, np.cos(PITCH_DOWN)]]) @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.]])
P_BC = np.array([0.07, 0.0, 0.12])

# IMU noise (continuous-time densities, EuRoC-class MEMS)
IMU_NOISE = dict(gyro=1.7e-4, acc=2.0e-3, gyro_rw=1.9e-5, acc_rw=3.0e-3)

SCENARIOS = {
    "rich": dict(max_feats=150, clutter=True, blackout=None, desc="textured room, 150 tracked features"),
    "sparse": dict(max_feats=20, clutter=False, blackout=None, desc="bare walls only, 20 tracked features"),
    "blackout": dict(max_feats=150, clutter=True, blackout=(25.0, 35.0), desc="rich, camera blind for 10 s"),
}


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def so3_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-9:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def so3_log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-7:
        return 0.5 * v
    return th / (2 * np.sin(th)) * v


def quat_xyzw(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(R[i, i] - R[j, j] - R[k, k] + 1) * 2
        q = [0.0] * 4
        q[i] = s / 4
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def make_trajectory(duration, gait=1.0, dt=1e-3):
    """Dense ground truth on a 1 kHz grid: ellipse walk at ~0.6 m/s with humanoid gait motion."""
    t = np.arange(0, duration + 5 * dt, dt)
    ramp = _smooth((t - T_STAND) / 2.0)
    a, b, v0 = 7.0, 4.5, 0.6
    # constant-speed-ish parametrisation along the ellipse
    phi_dense = np.linspace(0, 2 * np.pi, 20001)
    sp = np.hypot(a * np.sin(phi_dense), b * np.cos(phi_dense))
    arc = np.concatenate([[0], np.cumsum(0.5 * (sp[1:] + sp[:-1]) * np.diff(phi_dense))])
    s = np.cumsum(v0 * ramp) * dt
    phi = np.interp(s % arc[-1], arc, phi_dense)
    base = np.stack([a * np.cos(phi), b * np.sin(phi)], 1)
    tang = np.stack([-a * np.sin(phi), b * np.cos(phi)], 1)
    yaw_path = np.arctan2(tang[:, 1], tang[:, 0])
    f_step = 1.8
    w = 2 * np.pi * f_step * t
    yaw = np.unwrap(yaw_path) + ramp * 0.35 * np.sin(2 * np.pi * 0.1 * t)
    roll = ramp * gait * np.radians(2.5) * np.sin(0.5 * w)
    pitch = ramp * gait * np.radians(1.5) * np.sin(w + 0.6)
    z = 1.2 + ramp * gait * 0.015 * np.sin(w)
    sway = ramp * gait * 0.025 * np.sin(0.5 * w)
    p = np.zeros((len(t), 3))
    p[:, 0] = base[:, 0] - sway * np.sin(yaw_path)
    p[:, 1] = base[:, 1] + sway * np.cos(yaw_path)
    p[:, 2] = z
    R = np.stack([rz(y) @ ry(pi) @ rx(r) for y, pi, r in zip(yaw, pitch, roll)])
    return t, p, R


def make_landmarks(rng, clutter):
    pts = []
    X, Y, Z = 12.0, 8.0, 3.5
    def face(n, fixed, lo, hi):
        u = np.zeros((n, 3))
        for ax in range(3):
            u[:, ax] = rng.uniform(lo[ax], hi[ax], n)
        for ax, val in fixed.items():
            u[:, ax] = val
        return u
    lo, hi = np.array([-X, -Y, 0.0]), np.array([X, Y, Z])
    n = 700
    pts += [face(n, {0: X}, lo, hi), face(n, {0: -X}, lo, hi), face(n, {1: Y}, lo, hi), face(n, {1: -Y}, lo, hi)]
    if clutter:
        pts += [face(1500, {2: 0.0}, lo, hi), face(600, {2: Z}, lo, hi)]
        for _ in range(40):
            c = np.array([rng.uniform(-10, 10), rng.uniform(-6, 6), 0.0])
            if abs((c[0] / 7.0) ** 2 + (c[1] / 4.5) ** 2 - 1) < 0.08:
                continue    # keep the walking line free
            sz = rng.uniform(0.4, 1.0, 3)
            for ax in range(3):
                for sgn in (0, 1):
                    f = np.zeros((40, 3))
                    f[:] = c + np.array([0, 0, sz[2] / 2])
                    f += rng.uniform(-0.5, 0.5, (40, 3)) * sz
                    f[:, ax] = c[ax] + (0 if ax < 2 else sz[2] / 2) + (sgn - 0.5) * sz[ax]
                    pts.append(f)
    return np.vstack(pts)


def generate(scenario="rich", seed=0, duration=60.0, gait=1.0, px_sigma=1.0, outlier_p=0.01, leg_sigma=0.03):
    sc = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    rng_leg = np.random.default_rng(seed + 9173)   # legs independent of feature/blackout draws
    tg, pg, Rg = make_trajectory(duration, gait)
    step = int(round(1000 / IMU_HZ))
    idx = np.arange(0, len(tg), step)
    n = len(idx) - 1
    t_imu = tg[idx]
    dt = 1.0 / IMU_HZ
    # specular body-frame truth on the 1 kHz grid: central second difference
    acc_w = np.zeros_like(pg)
    acc_w[1:-1] = (pg[2:] - 2 * pg[1:-1] + pg[:-2]) / 1e-6
    acc_w[0], acc_w[-1] = acc_w[1], acc_w[-2]
    gyro = np.zeros((n, 3))
    acc = np.zeros((n, 3))
    for k in range(n):
        i, j = idx[k], idx[k + 1]
        gyro[k] = so3_log(Rg[i].T @ Rg[j]) / dt
        m = (i + j) // 2
        acc[k] = Rg[m].T @ (acc_w[m] - G_W)
    bg0, ba0 = rng.normal(0, 0.003, 3), rng.normal(0, 0.02, 3)
    bg = bg0 + np.cumsum(rng.normal(0, IMU_NOISE["gyro_rw"] * np.sqrt(dt), (n, 3)), 0)
    ba = ba0 + np.cumsum(rng.normal(0, IMU_NOISE["acc_rw"] * np.sqrt(dt), (n, 3)), 0)
    gyro_m = gyro + bg + rng.normal(0, IMU_NOISE["gyro"] / np.sqrt(dt), (n, 3))
    acc_m = acc + ba + rng.normal(0, IMU_NOISE["acc"] / np.sqrt(dt), (n, 3))

    # camera frames
    lm = make_landmarks(rng, sc["clutter"])
    cam_k = np.arange(int(T_INIT * IMU_HZ), n + 1, IMU_HZ // CAM_HZ)
    active: dict[int, int] = {}       # track id -> landmark index
    next_tid = 0
    frames = []
    legv = []
    slip_left, slip_bias = 0, np.zeros(3)
    for k in cam_k:
        Rwb, pwb = Rg[idx[k]], pg[idx[k]]
        Rwc = Rwb @ R_BC
        pwc = pwb + Rwb @ P_BC
        pc = (lm - pwc) @ Rwc
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.stack([CAM["fx"] * pc[:, 0] / z + CAM["cx"], CAM["fy"] * pc[:, 1] / z + CAM["cy"]], 1)
        vis = (z > 0.4) & (z < 14.0) & (uv[:, 0] > 5) & (uv[:, 0] < CAM["w"] - 5) & (uv[:, 1] > 5) & (uv[:, 1] < CAM["h"] - 5)
        blind = sc["blackout"] is not None and sc["blackout"][0] <= t_imu[k] < sc["blackout"][1]
        if blind:
            vis[:] = False
        keep = {tid: li for tid, li in active.items() if vis[li] and rng.random() > 0.03}
        used = set(keep.values())
        free = [i for i in np.nonzero(vis)[0] if i not in used]
        rng.shuffle(free)
        for li in free[:max(0, sc["max_feats"] - len(keep))]:
            keep[next_tid] = int(li)
            next_tid += 1
        active = keep
        ids = np.array(list(active.keys()), int)
        li = np.array(list(active.values()), int)
        meas = uv[li] + rng.normal(0, px_sigma, (len(li), 2)) if len(li) else np.zeros((0, 2))
        bad = rng.random(len(li)) < outlier_p
        meas[bad] += rng.choice([-1, 1], (bad.sum(), 2)) * rng.uniform(10, 30, (bad.sum(), 2))
        frames.append((t_imu[k], ids, meas))
        # leg velocity: body frame velocity of the head, noisy, with slip episodes
        i_mid = int(idx[k])
        i0, i1 = max(i_mid - 10, 0), min(i_mid + 10, len(pg) - 1)
        dt_leg = max((i1 - i0) * 1e-3, 1e-6)          # trajectory grid is 1 kHz
        vb = Rwb.T @ ((pg[i1] - pg[i0]) / dt_leg)
        if slip_left > 0:
            slip_left -= 1
        elif rng_leg.random() < 0.03:
            slip_left, slip_bias = 10, np.append(rng_leg.uniform(-0.4, 0.4, 2), 0.0)
        legv.append(vb + rng_leg.normal(0, leg_sigma, 3) + (slip_bias if slip_left > 0 else 0))
    return dict(t_imu=t_imu, gyro=gyro_m, acc=acc_m, cam_k=cam_k, frames=frames, legv=np.array(legv),
                gt_t=t_imu[cam_k], gt_p=pg[idx[cam_k]], gt_R=Rg[idx[cam_k]], gt_v=None,
                bg0=bg0, ba0=ba0, R_gt0=Rg[idx[cam_k[0]]], gt_all_t=t_imu, gt_all_p=pg[idx], gt_all_R=Rg[idx], landmarks=lm, scenario=scenario, seed=seed)


def write_tum(path, t, p, R):
    with open(path, "w") as f:
        for ti, pi, Ri in zip(t, p, R):
            q = quat_xyzw(Ri)
            f.write(f"{ti:.6f} {pi[0]:.6f} {pi[1]:.6f} {pi[2]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="rich", choices=SCENARIOS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = generate(a.scenario, a.seed, a.duration)
    write_tum(out / "gt.txt", d["gt_t"], d["gt_p"], d["gt_R"])
    write_tum(out / "traj_200hz.txt", d["gt_all_t"], d["gt_all_p"], d["gt_all_R"])   # OpenVINS sim_traj_path
    print(f"{len(d['frames'])} frames, mean tracked {np.mean([len(f[1]) for f in d['frames']]):.1f}")


if __name__ == "__main__":
    main()
