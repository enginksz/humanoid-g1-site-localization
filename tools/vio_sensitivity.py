"""Sensitivity of the MSCKF to camera-IMU calibration errors (extrinsic rotation/translation, time offset).

  OMP_NUM_THREADS=1 python3 tools/vio_sensitivity.py --seeds 0 1 2 --out results/vio_sens.md

Uses the ideal synthetic tracks of tools/vio_sim.py. Tells how accurate the camera-LiDAR/IMU calibration and
synchronisation must be before online calibration (not implemented here) becomes necessary.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import msckf as M  # noqa: E402
import vio_sim as V  # noqa: E402
from stats import bootstrap_ci  # noqa: E402
from tools.evaluate import evaluate  # noqa: E402

CASES = [("nominal", {}),
         ("rot 0.5°", dict(ext_rot_err_deg=0.5)), ("rot 1°", dict(ext_rot_err_deg=1.0)), ("rot 2°", dict(ext_rot_err_deg=2.0)),
         ("trans 2 cm", dict(ext_trans_err=0.02)), ("trans 5 cm", dict(ext_trans_err=0.05)),
         ("time 10 ms", dict(time_offset=0.01)), ("time 30 ms", dict(time_offset=0.03)), ("time 60 ms", dict(time_offset=0.06))]


def job(args):
    seed, duration, use_leg = args
    d = V.generate("rich", seed, duration)
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, kw in CASES:
            r = M.run(d, M.Config(use_leg=use_leg, **kw))
            f = Path(tmp) / "e.txt"
            V.write_tum(f, r["t"], r["p"], r["R"])
            gt = Path(tmp) / "gt.txt"
            ps, Rs = [], []
            for t in r["t"]:
                p, R = M.interp_pose(t, d["gt_all_t"], d["gt_all_p"], d["gt_all_R"])
                ps.append(p); Rs.append(R)
            V.write_tum(gt, r["t"], np.asarray(ps), np.asarray(Rs))
            ev = evaluate(str(f), str(gt))
            if ev.get("failed"):
                out[name] = (float("nan"), r["nees_p"], True)
            else:
                out[name] = (ev["ate_rmse"], r["nees_p"], False)
    return use_leg, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--out", default="results/vio_sens.md")
    a = ap.parse_args()
    jobs = [(s, a.duration, leg) for s in a.seeds for leg in (False, True)]
    with Pool(2) as p:
        res = p.map(job, jobs)
    lines = []
    for leg in (False, True):
        lines += [f"**{'MSCKF + leg' if leg else 'MSCKF'}**, rich scene, mean [95 % CI] over {len(a.seeds)} seeds\n",
                  "| error | ATE [m] | NEES |", "|---|---|---|"]
        for name, _ in CASES:
            ate = [r[name][0] for l, r in res if l == leg and not r[name][2] and np.isfinite(r[name][0])]
            ne = [r[name][1] for l, r in res if l == leg and np.isfinite(r[name][1])]
            n_fail = sum(1 for l, r in res if l == leg and r[name][2])
            if not ate:
                lines.append(f"| {name} | failed ({n_fail}/{len(a.seeds)}) | – |")
                continue
            m, lo, hi = bootstrap_ci(ate)
            extra = f"  ({n_fail} failed)" if n_fail else ""
            lines.append(f"| {name} | {m:.3f} [{lo:.3f}, {hi:.3f}]{extra} | {np.mean(ne):.1f} |")
        lines.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
