"""Run FMCW-LIO with the MSCKF side-car on one recorded sequence.

  MUJOCO_GL=egl python3 tools/run_lvk_tight.py --seq data/slab --out results/slab/lvk_tight
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from evaluate import evaluate  # noqa: E402
from run_fmcw import run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tracks", default=None)
    a = ap.parse_args()
    seq = Path(a.seq)
    tracks = Path(a.tracks) if a.tracks else seq / "cam_tracks.bin"
    if not tracks.exists():
        subprocess.check_call([sys.executable, str(ROOT / "tools/dump_cam_tracks.py"),
                               "--seq", str(seq), "--out", str(tracks)])
    code, msg = run(seq, a.out, True, extra=[
        "leg/use=true",
        "leg/gate_with_doppler=true",
        f"camera/tracks={tracks}",
    ])
    print(code, msg)
    if code != 0:
        sys.exit(code)
    ev = evaluate(str(Path(a.out) / "poses_tum.txt"), str(seq / "gt_tum.txt"))
    Path(a.out, "metrics.json").write_text(json.dumps(ev, indent=2))
    if ev.get("failed"):
        print("FAILED", ev.get("reason"))
        sys.exit(1)
    print(f"ATE {ev['ate_rmse']:.4f} m  end {ev['final_err']:.4f} m")


if __name__ == "__main__":
    main()
