"""Simulated barometer, GNSS-RTK and UWB ranges from a ground-truth trajectory.

Roof anchors sit on the four parapet corners of sim/scenes.py::_roof, 1.5 m high.

  python3 tools/abs_sensors.py --seq data/roof_boards --out results/roof_boards/abs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seqio import read_gt

ROOF_ANCHORS = np.array([
    [-15.0, -15.0, 1.5],
    [45.0, -15.0, 1.5],
    [45.0, 15.0, 1.5],
    [-15.0, 15.0, 1.5],
], float)


def generate(gt, seed=0, baro_hz=20.0, rtk_hz=5.0, uwb_hz=10.0,
             baro_sigma=0.18, baro_bias=0.35, rtk_sigma=0.025, uwb_sigma=0.10,
             rtk_dropout=0.02, anchors=None):
    rng = np.random.default_rng(seed)
    anchors = ROOF_ANCHORS if anchors is None else np.asarray(anchors, float)
    t, p = np.asarray(gt["t"], float), np.asarray(gt["p"], float)
    t0, t1 = float(t[0]), float(t[-1])

    def sample(hz):
        return np.arange(t0, t1 + 1e-9, 1.0 / hz)

    def interp_p(tq):
        out = np.empty((len(tq), 3))
        for i, tt in enumerate(tq):
            k = int(np.clip(np.searchsorted(t, tt), 1, len(t) - 1))
            a = 0.0 if t[k] <= t[k - 1] else (tt - t[k - 1]) / (t[k] - t[k - 1])
            out[i] = (1 - a) * p[k - 1] + a * p[k]
        return out

    tb = sample(baro_hz)
    pb = interp_p(tb)
    baro_z = pb[:, 2] + baro_bias + rng.normal(0.0, baro_sigma, len(tb))

    tr = sample(rtk_hz)
    pr = interp_p(tr) + rng.normal(0.0, rtk_sigma, (len(tr), 3))
    drop = rng.random(len(tr)) < rtk_dropout
    pr[drop] = np.nan

    tu = sample(uwb_hz)
    pu = interp_p(tu)
    ranges = np.linalg.norm(pu[:, None, :] - anchors[None, :, :], axis=2)
    ranges = ranges + rng.normal(0.0, uwb_sigma, ranges.shape)
    return dict(baro_t=tb, baro_z=baro_z, baro_bias=baro_bias,
                rtk_t=tr, rtk_p=pr, uwb_t=tu, uwb_r=ranges, uwb_anchors=anchors,
                anchors=anchors)


def save(path, meas):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in meas.items() if k != "anchors"})


def load(path):
    z = dict(np.load(path))
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    meas = generate(read_gt(a.seq), seed=a.seed)
    save(a.out, meas)
    print(f"wrote {a.out}: baro {len(meas['baro_t'])}  rtk {len(meas['rtk_t'])}  uwb {len(meas['uwb_t'])}")


if __name__ == "__main__":
    main()
