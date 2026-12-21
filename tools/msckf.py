"""Multi-State Constraint Kalman Filter (MSCKF) with optional leg-velocity update, numpy only.

Design: docs/msckf_design.md. Error state (right/local rotation error, R = R_hat Exp(dtheta)):

    IMU   [dtheta(3) dbg(3) dv(3) dba(3) dp(3)]            15
    clone [dtheta(3) dp(3)] x N  (IMU pose at camera times)  6N

Camera extrinsics (R_BC, p_BC) are known. Features are never kept in the state: each lost (or window-exiting)
track is triangulated, linearised, projected onto the left null space of its feature Jacobian, chi2-gated and
used for one EKF update.

  from msckf import MSCKF, Config; est = run(data, Config(use_cam=True, fej=True))
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vio_sim import (CAM, G_W, IMU_HZ, IMU_NOISE, P_BC, R_BC, T_INIT, rx, ry, rz, skew, so3_exp,  # noqa: E402
                     so3_log)


def chi2_95(k):
    """Wilson-Hilferty approximation of the 95 % chi-square quantile."""
    return k * (1 - 2 / (9 * k) + 1.645 * np.sqrt(2 / (9 * k))) ** 3


@dataclass
class Config:
    use_cam: bool = True
    use_leg: bool = False
    fej: bool = False            # linearise clone Jacobians at the first estimate (observability consistency)
    window: int = 11             # sliding window of pose clones
    px_sigma: float = 1.0        # measurement noise [px]; inflated by `noise_inflation`
    noise_inflation: float = 1.0
    chi2_scale: float = 1.0
    min_obs: int = 3
    min_baseline: float = 0.03   # [m] between camera centres of a track
    leg_sigma: float = 0.05      # [m/s]
    leg_gate: float = 11.34      # chi2 99 %, 3 dof
    outlier_resid_px: float = 4.0
    ext_rot_err_deg: float = 0.0   # sensitivity study: wrong camera-IMU rotation (about y axis)
    ext_trans_err: float = 0.0     # [m] wrong camera-IMU translation along x
    time_offset: float = 0.0       # [s] camera timestamps late by this much
    use_lidar: bool = False        # FMCW-LIO pose measurement on the same IMU state
    lidar_pos_sigma: float = 0.03  # [m]
    lidar_rot_sigma: float = 0.017 # [rad] ~1 deg
    lidar_gate: float = 16.81      # chi2 99 %, 6 dof
    use_abs: bool = False          # baro / RTK / UWB
    rtk_sigma: float = 0.03
    baro_sigma: float = 0.25
    uwb_sigma: float = 0.12
    abs_gate: float = 16.81


class MSCKF:
    def __init__(self, cfg: Config, cam=None, R_bc=None, P_bc=None):
        self.c = cfg
        self.cam = CAM if cam is None else dict(cam)
        R0 = R_BC if R_bc is None else np.asarray(R_bc, float)
        P0 = P_BC if P_bc is None else np.asarray(P_bc, float)
        self.R_BC = R0 @ ry(np.radians(cfg.ext_rot_err_deg))
        self.P_BC = P0 + np.array([cfg.ext_trans_err, 0, 0])
        self.sig = cfg.px_sigma * cfg.noise_inflation / self.cam["fx"]      # normalised-plane noise
        self.tracks: dict[int, list] = {}      # tid -> [(clone_uid, uv_normalised)]
        self.clones: list[dict] = []
        self.uid = 0
        self.stats = dict(n_updates=0, n_feat=0, n_rej_tri=0, n_rej_chi=0, leg_acc=0, leg_rej=0,
                          lidar_acc=0, lidar_rej=0, abs_acc=0, abs_rej=0)

    # ---------------------------------------------------------------- init
    def init_static(self, gyro, acc, R_gt0_yaw, p0):
        u = np.median(acc, axis=0)
        u /= np.linalg.norm(u)
        pitch, roll = np.arcsin(-u[0]), np.arctan2(u[1], u[2])
        self.R = rz(R_gt0_yaw) @ ry(pitch) @ rx(roll)
        self.p = np.array(p0, float)
        self.v = np.zeros(3)
        self.bg = gyro.mean(0)
        self.ba = np.zeros(3)
        P = np.zeros((15, 15))
        P[0:3, 0:3] = np.eye(3) * 0.01 ** 2
        P[3:6, 3:6] = np.eye(3) * 0.003 ** 2
        P[6:9, 6:9] = np.eye(3) * 0.01 ** 2
        P[9:12, 9:12] = np.eye(3) * 0.1 ** 2
        P[12:15, 12:15] = np.eye(3) * 1e-6
        self.P = P
        self.Rfej = self.R.copy()

    # ---------------------------------------------------------------- propagation
    def propagate(self, w_m, a_m, dt):
        w = w_m - self.bg
        a = a_m - self.ba
        R = self.R
        # FEJ: the Jacobian uses the pre-update propagated rotation, not the one corrected by updates
        Rj = self.Rfej if self.c.fej else R
        F = np.zeros((15, 15))
        F[0:3, 0:3] = -skew(w)
        F[0:3, 3:6] = -np.eye(3)
        F[6:9, 0:3] = -Rj @ skew(a)
        F[6:9, 9:12] = -Rj
        F[12:15, 6:9] = np.eye(3)
        Phi = np.eye(15) + F * dt + 0.5 * (F @ F) * dt * dt
        G = np.zeros((15, 12))
        G[0:3, 0:3] = -np.eye(3)
        G[3:6, 3:6] = np.eye(3)
        G[6:9, 6:9] = -Rj
        G[9:12, 9:12] = np.eye(3)
        qc = np.diag([IMU_NOISE["gyro"] ** 2] * 3 + [IMU_NOISE["gyro_rw"] ** 2] * 3 +
                     [IMU_NOISE["acc"] ** 2] * 3 + [IMU_NOISE["acc_rw"] ** 2] * 3)
        Q = G @ qc @ G.T * dt
        Rm = R @ so3_exp(0.5 * w * dt)
        acc_w = Rm @ a + G_W
        self.p = self.p + self.v * dt + 0.5 * acc_w * dt * dt
        self.v = self.v + acc_w * dt
        self.R = R @ so3_exp(w * dt)
        self.Rfej = self.R.copy()
        P = self.P
        P[:15, :15] = Phi @ P[:15, :15] @ Phi.T + Q
        if P.shape[0] > 15:
            P[:15, 15:] = Phi @ P[:15, 15:]
            P[15:, :15] = P[:15, 15:].T

    # ---------------------------------------------------------------- stochastic cloning
    def augment(self, t):
        n = self.P.shape[0]
        J = np.zeros((6, n))
        J[0:3, 0:3] = np.eye(3)
        J[3:6, 12:15] = np.eye(3)
        P = np.zeros((n + 6, n + 6))
        P[:n, :n] = self.P
        JP = J @ self.P
        P[n:, :n] = JP
        P[:n, n:] = JP.T
        P[n:, n:] = JP @ J.T
        self.P = P
        self.clones.append(dict(uid=self.uid, t=t, R=self.R.copy(), p=self.p.copy(), Rf=self.R.copy(), pf=self.p.copy()))
        self.uid += 1

    def _remove_clone(self, i):
        s = 15 + 6 * i
        keep = np.r_[0:s, s + 6:self.P.shape[0]]
        self.P = self.P[np.ix_(keep, keep)]
        uid = self.clones[i]["uid"]
        self.clones.pop(i)
        for tid in list(self.tracks):
            self.tracks[tid] = [o for o in self.tracks[tid] if o[0] != uid]
            if not self.tracks[tid]:
                del self.tracks[tid]

    # ---------------------------------------------------------------- camera
    def _cam_pose(self, cl, fej=False):
        R, p = (cl["Rf"], cl["pf"]) if fej else (cl["R"], cl["p"])
        return R @ self.R_BC, p + R @ self.P_BC

    def _triangulate(self, obs):
        idx = {c["uid"]: i for i, c in enumerate(self.clones)}
        poses = [self._cam_pose(self.clones[idx[u]]) for u, _ in obs]
        RA, pA = poses[0]
        A, b = [], []
        for (Rc, pc), (_, z) in zip(poses, obs):
            bj = np.array([z[0], z[1], 1.0])
            M = skew(bj / np.linalg.norm(bj)) @ Rc.T
            A.append(M)
            b.append(M @ pc)
        A, b = np.vstack(A), np.concatenate(b)
        N = A.T @ A
        if np.linalg.cond(N) > 1e9:
            return None
        pf = np.linalg.solve(N, A.T @ b)
        lam = 1e-3
        for _ in range(8):             # Levenberg-Marquardt on the normalised reprojection error
            r, J = self._reproj(pf, poses, obs)
            if r is None:
                return None
            H = J.T @ J
            step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -J.T @ r)
            pf_new = pf + step
            r_new, _ = self._reproj(pf_new, poses, obs)
            if r_new is not None and r_new @ r_new < r @ r:
                pf, lam = pf_new, lam * 0.3
                if np.linalg.norm(step) < 1e-6:
                    break
            else:
                lam *= 10
        r, _ = self._reproj(pf, poses, obs)
        if r is None:
            return None
        depths = [(Rc.T @ (pf - pc))[2] for Rc, pc in poses]
        if min(depths) < 0.3 or max(depths) > 40:
            return None
        rms_px = np.sqrt(np.mean(r ** 2)) * self.cam["fx"]
        if rms_px > self.c.outlier_resid_px:
            return None
        return pf

    @staticmethod
    def _reproj(pf, poses, obs):
        r, J = [], []
        for (Rc, pc), (_, z) in zip(poses, obs):
            q = Rc.T @ (pf - pc)
            if q[2] < 1e-3:
                return None, None
            r.extend([q[0] / q[2] - z[0], q[1] / q[2] - z[1]])
            Jp = np.array([[1 / q[2], 0, -q[0] / q[2] ** 2], [0, 1 / q[2], -q[1] / q[2] ** 2]])
            J.append(Jp @ Rc.T)
        return np.array(r), np.vstack(J)

    def _feature_system(self, obs, pf):
        """Residual and Jacobians (wrt state, wrt feature) of one triangulated track."""
        n = self.P.shape[0]
        idx = {c["uid"]: i for i, c in enumerate(self.clones)}
        m = len(obs)
        r = np.zeros(2 * m)
        Hx = np.zeros((2 * m, n))
        Hf = np.zeros((2 * m, 3))
        for j, (u, z) in enumerate(obs):
            i = idx[u]
            cl = self.clones[i]
            Rc, pc = self._cam_pose(cl)
            q = Rc.T @ (pf - pc)
            r[2 * j:2 * j + 2] = z - q[:2] / q[2]
            Rl, pl = (cl["Rf"], cl["pf"]) if self.c.fej else (cl["R"], cl["p"])
            pB = Rl.T @ (pf - pl)
            qc = self.R_BC.T @ (pB - self.P_BC)
            Jp = np.array([[1 / qc[2], 0, -qc[0] / qc[2] ** 2], [0, 1 / qc[2], -qc[1] / qc[2] ** 2]]) @ self.R_BC.T
            s = 15 + 6 * i
            Hx[2 * j:2 * j + 2, s:s + 3] = Jp @ skew(pB)
            Hx[2 * j:2 * j + 2, s + 3:s + 6] = -Jp @ Rl.T
            Hf[2 * j:2 * j + 2] = Jp @ Rl.T
        return r, Hx, Hf

    def _update_features(self, tids):
        rows_H, rows_r = [], []
        for tid in tids:
            obs = self.tracks[tid]
            if len(obs) < self.c.min_obs:
                continue
            cams = [self._cam_pose(c)[1] for c in self.clones if c["uid"] in {o[0] for o in obs}]
            if np.max(np.linalg.norm(np.array(cams) - cams[0], axis=1)) < self.c.min_baseline:
                continue
            pf = self._triangulate(obs)
            if pf is None:
                self.stats["n_rej_tri"] += 1
                continue
            r, Hx, Hf = self._feature_system(obs, pf)
            U, _, _ = np.linalg.svd(Hf, full_matrices=True)
            Nn = U[:, 3:]
            ro, Ho = Nn.T @ r, Nn.T @ Hx
            S = Ho @ self.P @ Ho.T + np.eye(len(ro)) * self.sig ** 2
            if ro @ np.linalg.solve(S, ro) > self.c.chi2_scale * chi2_95(len(ro)):
                self.stats["n_rej_chi"] += 1
                continue
            rows_H.append(Ho)
            rows_r.append(ro)
            self.stats["n_feat"] += 1
        if rows_H:
            self._ekf_update(np.vstack(rows_H), np.concatenate(rows_r), self.sig ** 2)

    def _ekf_update(self, H, r, var):
        scalar = np.isscalar(var) or (isinstance(var, np.ndarray) and var.ndim == 0)
        Rm = np.eye(H.shape[0]) * float(var) if scalar else np.asarray(var, float)
        if H.shape[0] > H.shape[1]:       # QR compression
            Q, Rr = np.linalg.qr(H)
            H, r = Rr, Q.T @ r
            # QR mixes residual rows, so R must follow the compressed measurement
            Rm = np.eye(H.shape[0]) * float(var) if scalar else Q.T @ Rm @ Q
        S = H @ self.P @ H.T + Rm
        K = np.linalg.solve(S, H @ self.P).T
        dx = K @ r
        IKH = np.eye(self.P.shape[0]) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ Rm @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self._inject(dx)
        self._reset_covariance(dx)
        self.stats["n_updates"] += 1

    def _inject(self, dx):
        self.R = self.R @ so3_exp(dx[0:3])
        self.bg += dx[3:6]
        self.v += dx[6:9]
        self.ba += dx[9:12]
        self.p += dx[12:15]
        for i, c in enumerate(self.clones):
            s = 15 + 6 * i
            c["R"] = c["R"] @ so3_exp(dx[s:s + 3])
            c["p"] = c["p"] + dx[s + 3:s + 6]

    def _reset_covariance(self, dx):
        """Re-express local rotation errors after R <- R Exp(dtheta).

        Right-multiplied attitude updates change the tangent coordinates of every
        rotation block. Skipping this reset leaves gains, chi2 gates and NEES in
        the pre-update frame (OpenVINS / Mourikis MSCKF both apply it).
        """
        n = self.P.shape[0]
        G = np.eye(n)
        G[0:3, 0:3] = np.eye(3) - skew(dx[0:3])
        for i in range(len(self.clones)):
            s = 15 + 6 * i
            G[s:s + 3, s:s + 3] = np.eye(3) - skew(dx[s:s + 3])
        self.P = G @ self.P @ G.T
        self.P = 0.5 * (self.P + self.P.T)

    # ---------------------------------------------------------------- leg velocity
    def update_leg(self, v_b):
        R = self.R
        h = R.T @ self.v
        H = np.zeros((3, self.P.shape[0]))
        H[:, 0:3] = skew(h)
        H[:, 6:9] = R.T
        var = self.c.leg_sigma ** 2
        r = v_b - h
        S = H @ self.P @ H.T + np.eye(3) * var
        if r @ np.linalg.solve(S, r) > self.c.leg_gate:
            self.stats["leg_rej"] += 1
            return
        self.stats["leg_acc"] += 1
        self._ekf_update(H, r, var)

    def _gated_update(self, H, r, Rm, gate, acc_key, rej_key):
        S = H @ self.P @ H.T + Rm
        try:
            chi = float(r @ np.linalg.solve(S, r))
        except np.linalg.LinAlgError:
            self.stats[rej_key] += 1
            return False
        if chi > gate:
            self.stats[rej_key] += 1
            return False
        self.stats[acc_key] += 1
        self._ekf_update(H, r, Rm)
        return True

    def update_pose(self, p_m, R_m):
        """LiDAR (or other) 6-DoF pose of the IMU, already in the filter world frame."""
        n = self.P.shape[0]
        r = np.concatenate([so3_log(self.R.T @ np.asarray(R_m, float)),
                            np.asarray(p_m, float) - self.p])
        H = np.zeros((6, n))
        H[0:3, 0:3] = np.eye(3)
        H[3:6, 12:15] = np.eye(3)
        Rm = np.diag([self.c.lidar_rot_sigma ** 2] * 3 + [self.c.lidar_pos_sigma ** 2] * 3)
        return self._gated_update(H, r, Rm, self.c.lidar_gate, "lidar_acc", "lidar_rej")

    def update_rtk(self, p_m):
        n = self.P.shape[0]
        r = np.asarray(p_m, float) - self.p
        H = np.zeros((3, n))
        H[:, 12:15] = np.eye(3)
        return self._gated_update(H, r, np.eye(3) * self.c.rtk_sigma ** 2, 11.34, "abs_acc", "abs_rej")

    def update_baro(self, z_m, bias=0.0):
        n = self.P.shape[0]
        r = np.array([float(z_m) - float(bias) - self.p[2]])
        H = np.zeros((1, n))
        H[0, 14] = 1.0
        return self._gated_update(H, r, np.array([[self.c.baro_sigma ** 2]]), 6.63, "abs_acc", "abs_rej")

    def update_uwb(self, ranges, anchors):
        ranges = np.asarray(ranges, float)
        anchors = np.asarray(anchors, float)
        rows_H, rows_r = [], []
        n = self.P.shape[0]
        for rng, a in zip(ranges, anchors):
            if not np.isfinite(rng):
                continue
            d = self.p - a
            dist = float(np.linalg.norm(d))
            if dist < 1e-3:
                continue
            H = np.zeros((1, n))
            H[0, 12:15] = d / dist
            rows_H.append(H)
            rows_r.append(float(rng - dist))
        if not rows_H:
            return False
        H = np.vstack(rows_H)
        r = np.asarray(rows_r, float)
        Rm = np.eye(len(r)) * self.c.uwb_sigma ** 2
        gate = chi2_95(max(len(r), 1)) * (self.c.abs_gate / 12.59)
        return self._gated_update(H, r, Rm, gate, "abs_acc", "abs_rej")

    # ---------------------------------------------------------------- per camera frame
    def process_frame(self, t, ids, uv_px):
        self.augment(t)
        cur = self.clones[-1]["uid"]
        z = np.stack([(uv_px[:, 0] - self.cam["cx"]) / self.cam["fx"],
                      (uv_px[:, 1] - self.cam["cy"]) / self.cam["fy"]], 1) if len(ids) else []
        seen = set()
        for tid, zi in zip(ids, z):
            self.tracks.setdefault(int(tid), []).append((cur, zi))
            seen.add(int(tid))
        if not self.c.use_cam:
            if len(self.clones) > 1:
                self._remove_clone(0)
            return
        lost = [tid for tid in self.tracks if tid not in seen]
        ready = list(lost)
        marg = len(self.clones) > self.c.window
        if marg:
            old = self.clones[0]["uid"]
            ready += [tid for tid, o in self.tracks.items() if tid in seen and o[0][0] == old]
        self._update_features(ready)
        for tid in ready:
            self.tracks.pop(tid, None)
        if marg:
            self._remove_clone(0)


def _nearest(t_query, t, tol):
    t = np.asarray(t, float)
    if t.size == 0:
        return None
    k = int(np.clip(np.searchsorted(t, t_query), 1, len(t) - 1))
    k = k - 1 if abs(t[k - 1] - t_query) < abs(t[k] - t_query) else k
    return k if abs(t[k] - t_query) <= tol else None


def _apply_abs(f, t_now, data):
    if data.get("rtk_t") is not None:
        k = _nearest(t_now, data["rtk_t"], 0.06)
        if k is not None:
            f.update_rtk(data["rtk_p"][k])
    if data.get("baro_t") is not None:
        k = _nearest(t_now, data["baro_t"], 0.06)
        if k is not None:
            f.update_baro(data["baro_z"][k], data.get("baro_bias", 0.0))
    if data.get("uwb_t") is not None:
        k = _nearest(t_now, data["uwb_t"], 0.06)
        if k is not None:
            f.update_uwb(data["uwb_r"][k], data["uwb_anchors"])


def interp_pose(t_query, t, p, R):
    """Linear pose interpolation on a timestamped trajectory. Returns (p, R) at t_query."""
    t = np.asarray(t, float)
    t_query = float(np.clip(t_query, t[0], t[-1]))
    k = int(np.clip(np.searchsorted(t, t_query), 1, len(t) - 1))
    t0, t1 = t[k - 1], t[k]
    a = 0.0 if t1 <= t0 else float(np.clip((t_query - t0) / (t1 - t0), 0.0, 1.0))
    pi = (1.0 - a) * p[k - 1] + a * p[k]
    Ri = R[k - 1] @ so3_exp(a * so3_log(R[k - 1].T @ R[k]))
    return pi, Ri


def run(data, cfg: Config, verbose=False):
    """Run the filter over a vio_sim (or MuJoCo) dataset.

    Camera timestamps that are late by `cfg.time_offset` are processed at
    t_cam + offset. Leg updates stay on the original camera/leg clock so a
    calibration study isolates the camera delay. Outputs are stamped at the
    actual filter time and compared with ground truth interpolated to that time.
    """
    t_imu, gyro, acc = data["t_imu"], data["gyro"], data["acc"]
    t_init = float(data.get("t_init", T_INIT))
    k0 = int(np.searchsorted(t_imu, t_init - 1e-12))
    k0 = max(k0, 1)
    f = MSCKF(cfg, cam=data.get("cam"), R_bc=data.get("R_BC"), P_bc=data.get("P_BC"))
    yaw0 = np.arctan2(data["R_gt0"][1, 0], data["R_gt0"][0, 0])
    f.init_static(gyro[:k0], acc[:k0], yaw0, data["gt_p"][0])
    cam_k = np.asarray(data["cam_k"], int)
    frames = data["frames"]
    gt_t = data.get("gt_all_t", data["gt_t"])
    gt_p = data.get("gt_all_p", data["gt_p"])
    gt_R = data.get("gt_all_R", data["gt_R"])
    out_t, out_p, out_R, nees_p, nees_r = [], [], [], [], []
    t0 = time.time()
    events = []
    last_imu_t = float(t_imu[min(len(gyro), len(t_imu) - 1)])
    for ci, ck in enumerate(cam_k):
        t_cam = float(t_imu[min(int(ck), len(t_imu) - 1)])
        events.append((t_cam, 1, "leg", ci))
        t_proc = min(t_cam + float(cfg.time_offset), last_imu_t)
        events.append((t_proc, 0, "cam", ci))
    events.sort()
    k = k0
    n_cam_done = 0
    for t_ev, _, kind, ci in events:
        # first sample strictly after t_ev; pose is then at that IMU time (matches the old index loop)
        target = int(np.searchsorted(t_imu, t_ev - 1e-9, side="right"))
        while k < min(target, len(gyro)):
            dt = float(t_imu[k + 1] - t_imu[k]) if k + 1 < len(t_imu) else float(t_imu[k] - t_imu[k - 1])
            f.propagate(gyro[k], acc[k], max(dt, 1e-6))
            k += 1
        t_now = float(t_imu[min(k, len(t_imu) - 1)])
        same_time = abs(float(cfg.time_offset)) < 1e-12
        if kind == "leg":
            # With a camera delay the leg sample stays on the original clock.
            # With zero delay the original order is camera update, then leg.
            if cfg.use_leg and not same_time:
                f.update_leg(data["legv"][ci])
            continue
        _, ids, uv = frames[ci]
        f.process_frame(t_now, ids, uv)
        if cfg.use_leg and same_time:
            f.update_leg(data["legv"][ci])
        if cfg.use_lidar and data.get("lidar_t") is not None:
            p_l, R_l = interp_pose(t_now, data["lidar_t"], data["lidar_p"], data["lidar_R"])
            f.update_pose(p_l, R_l)
        if cfg.use_abs:
            _apply_abs(f, t_now, data)
        pg, Rg = interp_pose(t_now, gt_t, gt_p, gt_R)
        out_t.append(t_now); out_p.append(f.p.copy()); out_R.append(f.R.copy())
        ep = f.p - pg
        er = so3_log(f.R.T @ Rg)
        try:
            nees_p.append(ep @ np.linalg.solve(f.P[12:15, 12:15], ep))
            nees_r.append(er @ np.linalg.solve(f.P[0:3, 0:3], er))
        except np.linalg.LinAlgError:
            pass
        n_cam_done += 1
        if verbose and n_cam_done % 100 == 0:
            print(f"  frame {n_cam_done}/{len(cam_k)}  err={np.linalg.norm(ep):.3f} m", flush=True)
    return dict(t=np.array(out_t), p=np.array(out_p), R=np.array(out_R), runtime=time.time() - t0,
                nees_p=float(np.mean(nees_p) if nees_p else np.nan),
                nees_r=float(np.mean(nees_r) if nees_r else np.nan), stats=f.stats)
