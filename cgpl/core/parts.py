"""Robot parts: the only description of the embodiment outside a benchmark adapter.

An adapter describes its robot as a tuple of named parts (`TaskSpec.parts`). Each part says how its
environment command, the student's action and its proprioception relate. Two kinds:

    Pose(name, n_q)     a frame driven to an absolute target pose, e.g. a flange tracked by an
                        operational-space controller.
                        command (7)         target position, target quaternion wxyz (world)
                        student action (6)  position change, rotation vector from the current
                                            orientation to the target
                        state fields        pos, quat, vel (world); q: the n_q joint angles of the
                                            chain behind it (n_q may be 0)
                        proprioception      q, pos, rotation matrix, vel
    Joints(name, n)     joints driven to absolute position targets: a hand, a gripper (n = 1), an
                        arm in joint control.
                        command, student action (n)   the targets
                        state fields        q, qd, target (the last command)
                        proprioception      q, qd, target

A part's state may carry further fields for the teacher (the adapter documents them in the task
card); the student only ever gets the proprioception above.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R


def rot(q_wxyz) -> R:
    return R.from_quat(np.asarray(q_wxyz)[[1, 2, 3, 0]])


class Pose:
    kind, cmd_dim, act_dim = "pose", 7, 6

    def __init__(self, name: str, noise_pos: float, noise_rot: float, n_q: int = 0, scale_pos: float = 0.1,
                 scale_rot: float = 0.3):
        self.name, self.n_q = name, n_q
        self.prop_dim = n_q + 3 + 9 + 3
        self.scale = np.array([scale_pos] * 3 + [scale_rot] * 3)
        self.noise = np.array([noise_pos] * 3 + [noise_rot] * 3)

    def label(self, x, cmd: np.ndarray) -> np.ndarray:
        d = rot(cmd[3:7]) * rot(x.quat).inv()
        return np.concatenate([cmd[:3] - x.pos, d.as_rotvec()])

    def action(self, x, y: np.ndarray) -> np.ndarray:
        q = (R.from_rotvec(y[3:6]) * rot(x.quat)).as_quat()
        return np.concatenate([x.pos + y[:3], q[[3, 0, 1, 2]]])

    def prop(self, x) -> list:
        return ([x.q] if self.n_q else []) + [x.pos, rot(x.quat).as_matrix().ravel(), x.vel]

    def error(self, pred: np.ndarray, label: np.ndarray) -> dict:
        d = pred - label
        return {"pos_cm": 100 * float(np.linalg.norm(d[:3])), "rot_rad": float(np.linalg.norm(d[3:6]))}

    def describe(self) -> str:
        return ("7 numbers: target position (m, world) and target orientation (quaternion wxyz, world), absolute; "
                "state fields pos, quat, vel" + (f", q ({self.n_q} joint angles behind it)" if self.n_q else ""))


class Joints:
    kind = "joints"

    def __init__(self, name: str, n: int, noise: float, scale: float = 1.0, unit: str = "rad"):
        self.name, self.n, self.unit = name, n, unit
        self.cmd_dim = self.act_dim = n
        self.prop_dim = 3 * n
        self.scale = np.full(n, scale)
        self.noise = np.full(n, noise)

    def label(self, x, cmd: np.ndarray) -> np.ndarray:
        return np.asarray(cmd, float).copy()

    def action(self, x, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, float).copy()

    def prop(self, x) -> list:
        return [x.q, x.qd, x.target]

    def error(self, pred: np.ndarray, label: np.ndarray) -> dict:
        return {f"joint_{self.unit}": float(np.abs(pred - label).mean())}

    def describe(self) -> str:
        return (f"{self.n} numbers: joint position targets ({self.unit}), absolute; state fields q, qd, target "
                "(the last command)")
