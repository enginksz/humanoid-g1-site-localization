import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import msckf as M  # noqa: E402
import vio_sim as V  # noqa: E402


def _final_err(data, cfg):
    r = M.run(data, cfg)
    return np.linalg.norm(r["p"] - data["gt_p"], axis=1)[-1]


def test_msckf_bounds_drift_that_imu_alone_cannot():
    d = V.generate("rich", 0, duration=12.0)
    assert _final_err(d, M.Config(fej=False)) < 0.1
    assert _final_err(d, M.Config(use_cam=False)) > 0.3


def test_so3_exp_log_roundtrip():
    w = np.array([0.3, -0.2, 0.5])
    assert np.allclose(V.so3_log(V.so3_exp(w)), w)
