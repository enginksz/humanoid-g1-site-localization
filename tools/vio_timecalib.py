"""Grid-search camera time offset for the MSCKF (first calibration step).

The filter processes a camera frame at t_stamp + offset. On a synchronised
sequence the best offset is ~0. The search uses only filter residuals / ATE
against the synthetic ground truth of tools/vio_sim.py.

  OMP_NUM_THREADS=1 python3 tools/vio_timecalib.py --duration 20 --seed 0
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
    a = ap.parse_args()
    data = V.generate("rich", a.seed, a.duration)
    offs = np.arange(-a.max_ms, a.max_ms + 0.5 * a.step_ms, a.step_ms) * 1e-3
    best, rows = search(data, offs, use_leg=a.use_leg)
    print("offset_ms  ATE[m]  NEES  rejected  features")
    for r in rows:
        mark = "  <-- best" if r is best else ""
        print(f"{r['offset']*1e3:8.1f}  {r['ate']:.3f}  {r['nees']:.1f}  {r['rejected']:8d}  {r['n_feat']:8d}{mark}")
    print(f"best offset = {best['offset']*1e3:.1f} ms, ATE {best['ate']:.3f} m")


if __name__ == "__main__":
    main()
