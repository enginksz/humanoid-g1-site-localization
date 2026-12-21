"""Render the MuJoCo head camera and write KLT tracks for the FMCW-LIO MSCKF side-car.

  MUJOCO_GL=egl python3 tools/dump_cam_tracks.py --seq data/slab --out data/slab/cam_tracks.bin
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import vio_mujoco as VM  # noqa: E402


def write_tracks(path, times, frames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"G1TR")
        f.write(struct.pack("<I", len(frames)))
        for t, (_, ids, uv) in zip(times, frames):
            ids = np.asarray(ids, np.int32)
            uv = np.asarray(uv, np.float32).reshape(-1, 2)
            f.write(struct.pack("<dI", float(t), int(len(ids))))
            f.write(ids.tobytes())
            f.write(uv.astype("<f4").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--t-max", type=float, default=None)
    a = ap.parse_args()
    times, images, _, _ = VM.render_sequence(a.seq, hz=a.hz, t_max=a.t_max)
    frames = VM.track_images(images)
    write_tracks(a.out, times, frames)
    print(f"wrote {len(frames)} frames to {a.out}")


if __name__ == "__main__":
    main()
