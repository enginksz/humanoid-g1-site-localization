import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import msckf as M  # noqa: E402
import vio_frontend as FE  # noqa: E402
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


def test_leg_measurements_ignore_vision_scenario():
    rich = V.generate("rich", 1, duration=8.0)
    sparse = V.generate("sparse", 1, duration=8.0)
    blackout = V.generate("blackout", 1, duration=8.0)
    assert np.allclose(rich["legv"], sparse["legv"])
    assert np.allclose(rich["legv"], blackout["legv"])


def test_detect_respects_min_dist_across_cells():
    img = np.zeros((FE.H, FE.W), np.float32)
    img[::8, ::8] = 255
    pts = FE.detect(img, existing=[], n_max=80, cell=40, min_dist=12)
    if len(pts) < 2:
        return
    p = np.asarray(pts, float)
    d = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, 1e9)
    assert d.min() >= 11.0


def test_time_offset_outputs_use_filter_time():
    d = V.generate("rich", 0, duration=8.0)
    r0 = M.run(d, M.Config(time_offset=0.0))
    r1 = M.run(d, M.Config(time_offset=0.01))
    assert abs(r0["t"][0] - d["gt_t"][0]) < 1e-6
    assert r1["t"][0] >= r0["t"][0] + 0.009
    assert np.isfinite(r1["p"]).all()
