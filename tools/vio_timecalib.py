"""Grid-search camera time offset for the MSCKF (first calibration step).

The filter processes a camera frame at t_stamp + offset. On a synchronised
sequence the best offset is ~0. `--inject-ms` delays the camera stream so the
search must recover that injected delay. `--apply` re-runs the filter at the
best offset (the compensation step).

  OMP_NUM_THREADS=1 python3 tools/vio_timecalib.py --duration 20 --seed 0
  OMP_NUM_THREADS=1 python3 tools/vio_timecalib.py --duration 20 --inject-ms 10 --apply
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import msckf as M  # noqa: E402
import vio_sim as V  # noqa: E402
from tools.evaluate import evaluate  # noqa: E402


def inject_delay(data, delay_s):
    """Stamp camera frames late by `delay_s` without moving the IMU clock."""
    data = dict(data)
    t_imu = np.asarray(data["t_imu"], float)
    cam_k = []
    for ck in data["cam_k"]:
        t_late = float(t_imu[min(int(ck), len(t_imu) - 1)]) + float(delay_s)
        k = int(np.clip(np.searchsorted(t_imu, t_late), 1, len(t_imu) - 1))
        cam_k.append(k)
    data["cam_k"] = np.asarray(cam_k, int)
    return data


def score(data, offset, use_leg=False):
    r = M.run(data, M.Config(use_leg=use_leg, time_offset=float(offset)))
    with tempfile.TemporaryDirectory() as tmp:
        est = Path(tmp) / "e.txt"
        gt = Path(tmp) / "gt.txt"
        V.write_tum(est, r["t"], r["p"], r["R"])
        ps, Rs = [], []
        for t in r["t"]:
            p, R = M.interp_pose(t, data["gt_all_t"], data["gt_all_p"], data["gt_all_R"])
            ps.append(p); Rs.append(R)
        V.write_tum(gt, r["t"], np.asarray(ps), np.asarray(Rs))
        ev = evaluate(str(est), str(gt))
    ate = float("inf") if ev.get("failed") else float(ev["ate_rmse"])
    rejected = r["stats"]["n_rej_chi"] + r["stats"]["n_rej_tri"]
    return dict(offset=float(offset), ate=ate, nees=r["nees_p"], rejected=rejected,
                n_feat=r["stats"]["n_feat"], failed=bool(ev.get("failed")))


def search(data, offsets, use_leg=False):
    rows = [score(data, off, use_leg=use_leg) for off in offsets]
    best = min(rows, key=lambda r: (r["ate"], r["rejected"]))
    return best, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--use-leg", action="store_true")
    ap.add_argument("--max-ms", type=float, default=20.0)
    ap.add_argument("--step-ms", type=float, default=2.5)
    ap.add_argument("--inject-ms", type=float, default=0.0)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    data = V.generate("rich", a.seed, a.duration)
    if abs(a.inject_ms) > 1e-9:
        data = inject_delay(data, a.inject_ms * 1e-3)
    offs = np.arange(-a.max_ms, a.max_ms + 0.5 * a.step_ms, a.step_ms) * 1e-3
    best, rows = search(data, offs, use_leg=a.use_leg)
    print("offset_ms  ATE[m]  NEES  rejected  features")
    for r in rows:
        mark = "  <-- best" if r is best else ""
        print(f"{r['offset']*1e3:8.1f}  {r['ate']:.3f}  {r['nees']:.1f}  {r['rejected']:8d}  {r['n_feat']:8d}{mark}")
    print(f"best offset = {best['offset']*1e3:.1f} ms, ATE {best['ate']:.3f} m"
          + (f"  (injected {a.inject_ms:.1f} ms)" if a.inject_ms else ""))
    if a.apply:
        raw = score(data, 0.0, use_leg=a.use_leg)
        cal = score(data, best["offset"], use_leg=a.use_leg)
        print(f"uncompensated ATE {raw['ate']:.3f} m -> compensated ATE {cal['ate']:.3f} m")


if __name__ == "__main__":
    main()
