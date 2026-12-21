"""Benchmark: own MSCKF variants (and any external estimator output) on the synthetic humanoid VIO scenarios.

  python3 tools/vio_bench.py --seeds 0 1 2 3 4 --out results/vio          # runs everything, writes report
  python3 tools/vio_bench.py --report-only --out results/vio              # rebuild the report from summary.json

External estimators (e.g. OpenVINS): put TUM files at <out>/external/<name>/<scenario>_s<seed>.txt and they are
evaluated with the same metrics (see tools/openvins/README.md).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import msckf as M  # noqa: E402
import vio_frontend as FE  # noqa: E402
import vio_sim as V  # noqa: E402
from stats import bootstrap_ci  # noqa: E402
from tools.evaluate import evaluate  # noqa: E402

METHODS = {
    "imu_only": ("IMU dead reckoning", M.Config(use_cam=False)),
    "imu_leg": ("IMU + leg velocity", M.Config(use_cam=False, use_leg=True)),
    "msckf": ("MSCKF (no FEJ)", M.Config(fej=False)),
    "msckf_fej": ("MSCKF + FEJ", M.Config(fej=True)),
    "msckf_fej_leg": ("MSCKF + FEJ + leg velocity", M.Config(fej=True, use_leg=True)),
    "msckf_leg": ("MSCKF + leg velocity (no FEJ)", M.Config(fej=False, use_leg=True)),
}


FE_METHODS = {
    "fe_msckf": ("MSCKF, image front end", M.Config(fej=False)),
    "fe_msckf_leg": ("MSCKF + leg, image front end", M.Config(fej=False, use_leg=True)),
}


def one(args):
    scen, seed, duration, out = args
    d = V.generate(scen, seed, duration)
    res = {}
    d_fe = None
    if FE_METHODS:
        d_fe = dict(d)
        d_fe["frames"] = FE.track_sequence(d, seed=seed, density=0.12 if scen == "sparse" else 1.0)
    with tempfile.TemporaryDirectory() as tmp:
        gt = Path(tmp) / "gt.txt"
        V.write_tum(gt, d["gt_t"], d["gt_p"], d["gt_R"])
        for key, (_, cfg) in METHODS.items():
            r = M.run(d, cfg)
            est = Path(tmp) / f"{key}.txt"
            V.write_tum(est, r["t"], r["p"], r["R"])
            ev = evaluate(str(est), str(_gt_matched(tmp, d, r["t"], key)))
            ev.update(runtime=r["runtime"], nees_p=r["nees_p"], nees_r=r["nees_r"], stats=r["stats"])
            res[key] = ev
        for key, (_, cfg) in FE_METHODS.items():
            r = M.run(d_fe, cfg)
            est = Path(tmp) / f"{key}.txt"
            V.write_tum(est, r["t"], r["p"], r["R"])
            ev = evaluate(str(est), str(_gt_matched(tmp, d, r["t"], key)))
            ev.update(runtime=r["runtime"], nees_p=r["nees_p"], nees_r=r["nees_r"], stats=r["stats"])
            res[key] = ev
        res.update(_eval_external(out, scen, seed, gt))
    return scen, seed, res


def _gt_matched(tmp, data, t_query, tag):
    path = Path(tmp) / f"{tag}_gt.txt"
    ps, Rs = [], []
    gt_t = data.get("gt_all_t", data["gt_t"])
    gt_p = data.get("gt_all_p", data["gt_p"])
    gt_R = data.get("gt_all_R", data["gt_R"])
    for t in t_query:
        p, R = M.interp_pose(t, gt_t, gt_p, gt_R)
        ps.append(p); Rs.append(R)
    V.write_tum(path, t_query, np.asarray(ps), np.asarray(Rs))
    return path


def _eval_external(out, scen, seed, gt):
    found = {}
    ext = Path(out) / "external"
    if not ext.is_dir():
        return found
    for sub in sorted(p for p in ext.iterdir() if p.is_dir()):
        f = sub / f"{scen}_s{seed}.txt"
        if f.exists():
            found[f"ext:{sub.name}"] = evaluate(str(f), str(gt))
    return found


def report(summ, out):
    scens = list(summ)
    keys = list(METHODS) + [k for k in FE_METHODS if any(k in r for sc in summ.values() for r in sc.values())] + sorted({k for s in summ.values() for r in s.values() for k in r if k.startswith("ext:")})
    names = {k: v[0] for k, v in (METHODS | FE_METHODS).items()} | {k: f"{k[4:]} (external)" for k in keys if k.startswith("ext:")}

    def cell(scen, key, fn, fmt="{:.3f}"):
        vals = [fn(r[key]) for r in summ[scen].values() if key in r and not r[key].get("failed")]
        if not vals:
            return "–"
        m, lo, hi = bootstrap_ci(vals)
        return (fmt + " [" + fmt + ", " + fmt + "]").format(m, lo, hi)

    lines = []
    for title, fn, fmt, own_only in [
        ("ATE RMSE [m], SE(3)-aligned", lambda r: r["ate_rmse"], "{:.3f}", False),
        ("End-point error [m], first pose aligned (dead-reckoning view)", lambda r: r["final_err"], "{:.3f}", False),
        ("Max position error [m]", lambda r: r["max_err"], "{:.3f}", False),
        ("Position NEES (3 dof, ideal 3; > 3 = over-confident)", lambda r: r["nees_p"], "{:.2f}", True),
        ("Runtime per sequence [s] (python, 1 core)", lambda r: r["runtime"], "{:.0f}", True),
    ]:
        lines += [f"**{title}**, mean [95 % bootstrap CI] over seeds\n", "| method | " + " | ".join(scens) + " |",
                  "|---|" + "---|" * len(scens)]
        for k in keys:
            if own_only and k.startswith("ext:"):
                continue
            lines.append(f"| {names[k]} | " + " | ".join(cell(s, k, fn, fmt) for s in scens) + " |")
        lines.append("")
    text = "\n".join(lines)
    (Path(out) / "table.md").write_text(text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--scenarios", nargs="+", default=list(V.SCENARIOS))
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", default="results/vio")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sj = out / "summary.json"
    if a.report_only:
        summ = json.loads(sj.read_text())
    else:
        jobs = [(s, sd, a.duration, str(out)) for s in a.scenarios for sd in a.seeds]
        summ = {}
        with Pool(a.procs) as pool:
            for scen, seed, res in pool.imap_unordered(one, jobs):
                summ.setdefault(scen, {})[str(seed)] = res
                bits = []
                for k, v in res.items():
                    bits.append(f"{k}=FAIL" if v.get("failed") else f"{k}={v['ate_rmse']:.3f}")
                print(f"done {scen} seed {seed}: " + ", ".join(bits), flush=True)
                sj.write_text(json.dumps(summ, indent=1))
        summ.setdefault("_meta", {})["duration"] = a.duration
        sj.write_text(json.dumps(summ, indent=1))
    if a.report_only:
        duration = float(summ.get("_meta", {}).get("duration", a.duration))
        with tempfile.TemporaryDirectory() as tmp:
            for scen, seeds in list(summ.items()):
                if str(scen).startswith("_"):
                    continue
                for seed, res in seeds.items():
                    d = V.generate(scen, int(seed), duration)
                    gt = Path(tmp) / f"{scen}_{seed}_gt.txt"
                    V.write_tum(gt, d["gt_t"], d["gt_p"], d["gt_R"])
                    res.update(_eval_external(out, scen, int(seed), gt))
        sj.write_text(json.dumps(summ, indent=1))
    print(report({k: v for k, v in summ.items() if not str(k).startswith("_")}, out))


if __name__ == "__main__":
    main()
