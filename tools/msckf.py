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


class MSCKF:
    def __init__(self, cfg: Config):
        self.c = cfg
        self.R_BC = R_BC @ ry(np.radians(cfg.ext_rot_err_deg))
        self.P_BC = P_BC + np.array([cfg.ext_trans_err, 0, 0])
        self.sig = cfg.px_sigma * cfg.noise_inflation / CAM["fx"]      # normalised-plane noise
        self.tracks: dict[int, list] = {}      # tid -> [(clone_uid, uv_normalised)]
        self.clones: list[dict] = []
        self.uid = 0
        self.stats = dict(n_updates=0, n_feat=0, n_rej_tri=0, n_rej_chi=0, leg_acc=0, leg_rej=0)

    # ---------------------------------------------------------------- init
    def init_static(self, gyro, acc, R_gt0_yaw, p0):
        u = acc.mean(0)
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
        rms_px = np.sqrt(np.mean(r ** 2)) * CAM["fx"]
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
        if H.shape[0] > H.shape[1]:       # QR compression
            Q, Rr = np.linalg.qr(H)
            H, r = Rr, Q.T @ r
        S = H @ self.P @ H.T + np.eye(H.shape[0]) * var
        K = np.linalg.solve(S, H @ self.P).T
        dx = K @ r
        IKH = np.eye(self.P.shape[0]) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ K.T * var
        self.P = 0.5 * (self.P + self.P.T)
        self._inject(dx)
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

    # ---------------------------------------------------------------- per camera frame
    def process_frame(self, t, ids, uv_px):
        self.augment(t)
        cur = self.clones[-1]["uid"]
        z = np.stack([(uv_px[:, 0] - CAM["cx"]) / CAM["fx"], (uv_px[:, 1] - CAM["cy"]) / CAM["fy"]], 1) if len(ids) else []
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


def run(data, cfg: Config, verbose=False):
    """Run the filter over a vio_sim dataset. Returns dict with TUM-ready arrays and diagnostics."""
    t_imu, gyro, acc = data["t_imu"], data["gyro"], data["acc"]
    k0 = int(T_INIT * IMU_HZ)
    dt = 1.0 / IMU_HZ
    f = MSCKF(cfg)
    yaw0 = np.arctan2(data["R_gt0"][1, 0], data["R_gt0"][0, 0])
    f.init_static(gyro[:k0], acc[:k0], yaw0, data["gt_p"][0])
    cam_k = list(data["cam_k"])
    frames = data["frames"]
    out_t, out_p, out_R, nees_p, nees_r = [], [], [], [], []
    t0 = time.time()
    ci = 0
    k = k0
    while ci < len(cam_k):
        while k < min(cam_k[ci] + int(round(cfg.time_offset * IMU_HZ)), len(gyro)):
            f.propagate(gyro[k], acc[k], dt)
            k += 1
        _, ids, uv = frames[ci]
        f.process_frame(t_imu[k], ids, uv)
        if cfg.use_leg:
            f.update_leg(data["legv"][ci])
        out_t.append(t_imu[cam_k[ci]]); out_p.append(f.p.copy()); out_R.append(f.R.copy())
        ep = f.p - data["gt_p"][ci]
        er = so3_log(f.R.T @ data["gt_R"][ci])
        try:
            nees_p.append(ep @ np.linalg.solve(f.P[12:15, 12:15], ep))
            nees_r.append(er @ np.linalg.solve(f.P[0:3, 0:3], er))
        except np.linalg.LinAlgError:
            pass
        ci += 1
        if verbose and ci % 100 == 0:
            print(f"  frame {ci}/{len(cam_k)}  err={np.linalg.norm(ep):.3f} m", flush=True)
    return dict(t=np.array(out_t), p=np.array(out_p), R=np.array(out_R), runtime=time.time() - t0,
                nees_p=float(np.mean(nees_p)), nees_r=float(np.mean(nees_r)), stats=f.stats)
