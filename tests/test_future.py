import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import abs_fuse as AF  # noqa: E402
import abs_sensors as ABS  # noqa: E402
import msckf as M  # noqa: E402
import vio_sim as V  # noqa: E402
import vio_timecalib as TC  # noqa: E402
from traj import first_pose_align  # noqa: E402


def test_uwb_ranges_match_anchor_geometry():
    p = np.array([0.0, 0.0, 0.8])
    anchors = ABS.ROOF_ANCHORS
    ranges = np.linalg.norm(anchors - p, axis=1)
    f = M.MSCKF(M.Config(use_cam=False, use_abs=True))
    f.init_static(np.zeros((20, 3)), np.tile([0.0, 0.0, 9.81], (20, 1)), 0.0, p + np.array([0.4, -0.3, 0.1]))
    f.P[12:15, 12:15] = np.eye(3) * 0.5 ** 2
    assert f.update_uwb(ranges, anchors)
    assert np.linalg.norm(f.p - p) < 0.25


def test_abs_ekf_pulls_drifted_lio_toward_rtk():
    t = np.linspace(0, 8, 81)
    gt = np.stack([0.4 * t, 0.1 * t, 0.8 + 0 * t], 1)
    lio = gt + np.stack([0.04 * t, -0.03 * t, 0.02 * t], 1)
    meas = dict(
        rtk_t=t[::4], rtk_p=gt[::4],
        baro_t=t[::2], baro_z=gt[::2, 2],
        uwb_t=t[::2],
        uwb_r=np.linalg.norm(gt[::2, None, :] - ABS.ROOF_ANCHORS[None, :, :], axis=2),
        uwb_anchors=ABS.ROOF_ANCHORS,
    )
    fused, stats = AF.fuse(t, lio, meas)
    assert stats["abs_acc"] > 10
    assert np.sqrt(np.mean(np.sum((fused - gt) ** 2, 1))) < np.sqrt(np.mean(np.sum((lio - gt) ** 2, 1)))


def test_first_pose_align_identity_when_already_matched():
    t = np.array([0.0, 1.0, 2.0])
    p = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [2.0, 0.0, 1.0]])
    R = np.repeat(np.eye(3)[None], 3, 0)
    p2, R2 = first_pose_align(t, p, R, 0.0, p[0], R[0])
    assert np.allclose(p2, p)
    assert np.allclose(R2, R)


def test_inject_delay_moves_camera_stamps_later():
    d = V.generate("rich", 0, duration=6.0)
    delayed = TC.inject_delay(d, 0.01)
    t0 = d["t_imu"][d["cam_k"]]
    t1 = delayed["t_imu"][delayed["cam_k"]]
    assert np.median(t1 - t0) >= 0.005


def test_lidar_pose_update_reduces_injected_position_error():
    d = V.generate("rich", 0, duration=8.0)
    r0 = M.run(d, M.Config(use_cam=False, use_leg=False))
    d = dict(d)
    d["lidar_t"] = d["gt_all_t"]
    d["lidar_p"] = d["gt_all_p"]
    d["lidar_R"] = d["gt_all_R"]
    r1 = M.run(d, M.Config(use_cam=False, use_leg=False, use_lidar=True, lidar_pos_sigma=0.02))
    e0 = np.linalg.norm(r0["p"][-1] - d["gt_p"][-1])
    e1 = np.linalg.norm(r1["p"][-1] - d["gt_p"][-1])
    assert e1 < 0.15
    assert e1 < e0
