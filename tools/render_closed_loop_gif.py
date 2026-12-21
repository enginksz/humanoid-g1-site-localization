#!/usr/bin/env python3
"""Short MuJoCo GIF of the G1 walking a site scene (chase camera).

  MUJOCO_GL=egl python3 tools/render_closed_loop_gif.py --scene dynamic --seconds 18
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.render_nav_demo import DemoRecorder, _label, _write_gif  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="dynamic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=18.0)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--vx", type=float, default=0.8)
    ap.add_argument("--out", default=str(ROOT / "figures" / "mujoco_dynamic.gif"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    rec = DemoRecorder(a.scene, seed=a.seed, vx_max=a.vx, fps=a.fps, width=640, height=360, cam="chase")
    meta = rec.run(ROOT / "results" / "gif_tmp", t_max=a.seconds, verbose=True)
    frames = []
    for i, fr in enumerate(rec.frames):
        t = i / a.fps
        frames.append(_label(fr, [
            "SIMULATION  ·  Unitree G1  ·  MuJoCo",
            f"scene={a.scene}   t={t:4.1f}s   collisions={rec.collisions}   falls={len(rec.falls)}",
            "Head FMCW LiDAR + IMU + leg encoders   ·   pretrained walking policy",
        ]))
    if rec._renderer is not None:
        rec._renderer.close()
    (ROOT / "results" / "gif_tmp" / "lidar.bin").unlink(missing_ok=True)
    out = Path(a.out)
    _write_gif(frames, out, a.fps)
    print(f"wrote {out}  frames={len(frames)}  completed={meta['completed']}  duration={meta['duration']:.1f}s")


if __name__ == "__main__":
    main()
