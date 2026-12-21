"""Small trajectory helpers shared by the fusion tools."""
from __future__ import annotations

import numpy as np

from evaluate import quat_to_R
from seqio import read_tum


def tum_to_Rp(path):
    t, p, q = read_tum(path)
    return t, p, quat_to_R(q)


def first_pose_align(t, p, R, t0, p0, R0):
    """Map a trajectory so its pose at t0 matches (p0, R0)."""
    from msckf import interp_pose

    p_l, R_l = interp_pose(t0, t, p, R)
    Ra = np.asarray(R0, float) @ R_l.T
    pa = np.asarray(p0, float) - Ra @ p_l
    p2 = (Ra @ np.asarray(p, float).T).T + pa
    R2 = np.stack([Ra @ Ri for Ri in R])
    return p2, R2
