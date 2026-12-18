"""AAC-inspired X-VLA adapter. CPU-only. No environment or measured outcomes.

Reference: https://github.com/Adaptive-Action-Chunking/libero/blob/main/action_optimization/action_entropy_v2.py
Use the first candidate and first 16 targets, as in the LIBERO example.
Use the local OSC delta scales only as units, never to change executed commands.
"""
import numpy as np
from scipy.spatial.transform import Rotation

HORIZON, FLOOR, EPS = 16, 3.0, 1e-6


def gaussian(block):
    # Rows are candidates. Regularize covariance independently at each step.
    centered = block - block.mean(axis=0, keepdims=True)
    cov = np.einsum("nti,ntj->tij", centered, centered) / (len(block) - 1)
    chol = np.linalg.cholesky(cov + EPS * np.eye(3))
    return 1.5 * np.log(2*np.pi*np.e) + np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)


def choose(controls, pos0, rot0):
    x = np.asarray(controls, dtype=np.float64)[:, :HORIZON]
    if x.shape[1:] != (HORIZON, 7) or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected multiple complete, finite control sequences")
    if not np.isin(x[..., 6], (-1, 1)).all():
        raise ValueError("Unexpected gripper convention")
    linear, angular = 0.05, 0.5  # OSC_POSE units in metres and radians
    p0 = np.broadcast_to(np.asarray(pos0, float), (len(x), 1, 3))
    r0 = Rotation.from_matrix(rot0).as_matrix()
    rotations = Rotation.from_rotvec(x[..., 3:6].reshape(-1, 3)).as_matrix().reshape(len(x), HORIZON, 3, 3)
    prev = np.concatenate([np.broadcast_to(r0, (len(x), 1, 3, 3)), rotations[:, :-1]], axis=1)
    dp = np.diff(x[..., :3], axis=1, prepend=p0)
    dr = Rotation.from_matrix((rotations @ prev.swapaxes(-1, -2)).reshape(-1, 3, 3))
    rv = dr.as_rotvec().reshape(len(x), HORIZON, 3)
    close = x[..., 6] > 0
    p = np.clip(close.mean(axis=0), 1e-9, 1-1e-9)
    entropy = gaussian(dp / linear) + gaussian(rv / angular) - p*np.log(p) - (1-p)*np.log1p(-p)
    mean = np.cumsum(entropy) / np.arange(1, HORIZON + 1)
    elbow = max(2, 1 + int(np.diff(mean).argmax()))
    # Compose in real radians, then express endpoint rotation in OSC units.
    # The endpoint product of world-frame increments is R_target @ R_start.T.
    tilt = Rotation.from_matrix(rotations[0] @ r0.T).magnitude() / angular
    shift = np.linalg.norm(x[0, :, :3] - p0[0], axis=-1) / linear
    toggle = np.maximum.accumulate(close[0] != close[0, 0])
    movement = shift + tilt + 0.2 * toggle
    cross = np.flatnonzero(movement[1:] > FLOOR)
    minimum = 2 + int(cross[0]) if cross.size else HORIZON
    return dict(entropy=entropy.tolist(), prefix_mean=mean.tolist(), motion=movement.tolist(),
                elbow=elbow, motion_min=minimum, motion_crossed=bool(cross.size),
                selected_steps=max(elbow, minimum), candidate_index=0)
