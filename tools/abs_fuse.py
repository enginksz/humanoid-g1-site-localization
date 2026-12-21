"""Fuse barometer / GNSS-RTK / UWB onto a LiDAR-inertial trajectory.

The LIO path is first-pose aligned to the known start pose, then a 3-DoF
position EKF follows LIO increments and applies the absolute measurements.

  python3 tools/abs_fuse.py --seq data/roof_boards --lio results/roof_boards/fmcw4d_leg/poses_tum.txt --out results/roof_boards/abs_fuse
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import abs_sensors as ABS  # noqa: E402
import vio_sim as V  # noqa: E402
from evaluate import evaluate, quat_to_R  # noqa: E402
from msckf import interp_pose  # noqa: E402
from seqio import read_gt  # noqa: E402
from traj import first_pose_align, tum_to_Rp  # noqa: E402


def _chi2_ok(r, S, gate):
    try:
        return float(r @ np.linalg.solve(S, r)) <= gate
    except np.linalg.LinAlgError:
        return False


class AbsEKF:
    def __init__(self, p0, baro_bias=0.0):
        self.p = np.asarray(p0, float).copy()
        self.bias = float(baro_bias)
        self.P = np.diag([0.05 ** 2, 0.05 ** 2, 0.08 ** 2, 0.20 ** 2])  # p, baro bias

    def predict(self, dp, q=0.01):
        self.p = self.p + np.asarray(dp, float)
        F = np.eye(4)
        Q = np.diag([q ** 2, q ** 2, q ** 2, 1e-6])
        self.P = F @ self.P @ F.T + Q

    def _update(self, H, r, Rm, gate):
        S = H @ self.P @ H.T + Rm
        if not _chi2_ok(r, S, gate):
            return False
        K = np.linalg.solve(S, H @ self.P).T
        dx = K @ r
        self.p += dx[:3]
        self.bias += dx[3]
        IKH = np.eye(4) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ Rm @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def update_rtk(self, z, sigma=0.03):
        if not np.all(np.isfinite(z)):
            return False
        # A consistent LIO is already tighter than RTK noise; leave it alone.
        if np.linalg.norm(np.asarray(z, float) - self.p) < 0.08:
            return True
        H = np.zeros((3, 4))
        H[:, :3] = np.eye(3)
        return self._update(H, np.asarray(z, float) - self.p, np.eye(3) * sigma ** 2, 11.34)

    def update_baro(self, z, sigma=0.22):
        r = np.array([float(z) - (self.p[2] + self.bias)])
        if abs(float(r[0])) < 0.30:
            return True
        H = np.array([[0.0, 0.0, 1.0, 1.0]])
        return self._update(H, r, np.array([[sigma ** 2]]), 6.63)

    def update_uwb(self, ranges, anchors, sigma=0.12):
        ranges = np.asarray(ranges, float)
        anchors = np.asarray(anchors, float)
        pred = np.linalg.norm(self.p[None, :] - anchors, axis=1)
        if np.all(np.isfinite(ranges)) and np.max(np.abs(ranges - pred)) < 0.25:
            return True
        rows, res = [], []
        for rng, a in zip(ranges, anchors):
            if not np.isfinite(rng):
                continue
            d = self.p - a
            dist = float(np.linalg.norm(d))
            if dist < 1e-3:
                continue
            H = np.zeros((1, 4))
            H[0, :3] = d / dist
            rows.append(H)
            res.append(rng - dist)
        if not rows:
            return False
        H = np.vstack(rows)
        r = np.asarray(res)
        return self._update(H, r, np.eye(len(r)) * sigma ** 2, 16.81)


def fuse(lio_t, lio_p, meas, use=("rtk", "baro", "uwb")):
    z0 = [float(z) - float(lio_p[0, 2]) for z in np.asarray(meas["baro_z"][:8], float) if np.isfinite(z)]
    f = AbsEKF(lio_p[0], baro_bias=float(np.median(z0)) if z0 else 0.0)
    out_p = [f.p.copy()]
    ir = ib = iu = 0
    n_acc = n_rej = 0
    rtk_hist = []
    armed = False
    for k in range(1, len(lio_t)):
        f.predict(lio_p[k] - lio_p[k - 1], q=0.004)
        t = lio_t[k]
        if "rtk" in use:
            while ir < len(meas["rtk_t"]) and meas["rtk_t"][ir] <= t + 1e-9:
                z = meas["rtk_p"][ir]
                if np.all(np.isfinite(z)):
                    rtk_hist.append(float(np.linalg.norm(z - f.p)))
                    rtk_hist = rtk_hist[-8:]
                    if len(rtk_hist) >= 4 and np.median(rtk_hist) > 0.12:
                        armed = True
                if armed:
                    ok = f.update_rtk(z)
                    n_acc += int(ok); n_rej += int(not ok)
                ir += 1
        if "baro" in use:
            while ib < len(meas["baro_t"]) and meas["baro_t"][ib] <= t + 1e-9:
                if armed:
                    ok = f.update_baro(meas["baro_z"][ib])
                    n_acc += int(ok); n_rej += int(not ok)
                ib += 1
        if "uwb" in use:
            while iu < len(meas["uwb_t"]) and meas["uwb_t"][iu] <= t + 1e-9:
                if armed:
                    ok = f.update_uwb(meas["uwb_r"][iu], meas["uwb_anchors"])
                    n_acc += int(ok); n_rej += int(not ok)
                iu += 1
        out_p.append(f.p.copy())
    return np.asarray(out_p), dict(abs_acc=n_acc, abs_rej=n_rej, baro_bias=f.bias, armed=armed)


def run_seq(seq, lio_path, out, seed=0, use=("rtk", "baro", "uwb"), drift_mps=0.0):
    seq, out = Path(seq), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    gt = read_gt(seq)
    t, p, R = tum_to_Rp(lio_path)
    gt_R = quat_to_R(gt["q"])
    p0, R0 = interp_pose(float(t[0]), gt["t"], gt["p"], gt_R)
    p_al, R_al = first_pose_align(t, p, R, float(t[0]), p0, R0)
    if abs(drift_mps) > 0:
        dt = t - t[0]
        p_al = p_al + np.stack([drift_mps * dt, -0.75 * drift_mps * dt, 0.4 * drift_mps * dt], 1)
    meas = ABS.generate(gt, seed=seed)
    fused_p, stats = fuse(t, p_al, meas, use=use)
    # keep LIO orientation; absolute sensors here constrain position
    V.write_tum(out / "poses_tum.txt", t, fused_p, R_al)
    V.write_tum(out / "lio_aligned.txt", t, p_al, R_al)
    ev_lio = evaluate(str(out / "lio_aligned.txt"), str(seq / "gt_tum.txt"))
    ev = evaluate(str(out / "poses_tum.txt"), str(seq / "gt_tum.txt"))
    payload = dict(lio=ev_lio, fused=ev, stats=stats, use=list(use), drift_mps=drift_mps)
    (out / "metrics.json").write_text(json.dumps(payload, indent=2))
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--lio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--use", nargs="+", default=["rtk", "baro", "uwb"])
    ap.add_argument("--drift-mps", type=float, default=0.0,
                    help="inject a constant LIO drift [m/s] to stress the absolute updates")
    a = ap.parse_args()
    r = run_seq(a.seq, a.lio, a.out, seed=a.seed, use=tuple(a.use), drift_mps=a.drift_mps)
    for name in ("lio", "fused"):
        ev = r[name]
        print(f"{name}: " + ("FAILED " + ev.get("reason", "") if ev.get("failed")
                             else f"ATE {ev['ate_rmse']:.3f} m  end {ev['final_err']:.3f} m  z {ev['z_rmse']:.3f}"))


if __name__ == "__main__":
    main()
