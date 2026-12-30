"""What the student sees and outputs, assembled from the robot's parts (`cgpl.core.parts`).

    action        {part: command}: what the teacher returns and the environment adapter executes
    student y     the parts' student actions, concatenated in `parts` order; the network works in
                  units of `scale`
    prop          the parts' proprioception, concatenated
    priv          training target of the auxiliary head only: per object body, position, rotation
                  matrix, and its position in the frame of every Pose part

Execution noise (`noise_std`, one value per dimension from the parts) is added to the student action
of teacher-driven episodes that ask for it: the "noise" mode of `./cgpl eval` and `--noise` replays.
Distillation does not; a stored label is always the teacher's own action.
"""

from __future__ import annotations

import numpy as np

from cgpl.core.parts import rot


class Codec:
    def __init__(self, parts: tuple, objects: tuple[str, ...]):
        self.parts, self.objects = tuple(parts), tuple(objects)
        self.frames = [p.name for p in self.parts if p.kind == "pose"]
        self.act_dim = sum(p.act_dim for p in self.parts)
        self.prop_dim = sum(p.prop_dim for p in self.parts)
        self.priv_dim = len(self.objects) * (12 + 3 * len(self.frames))
        self.scale = np.concatenate([p.scale for p in self.parts])
        self.noise_std = np.concatenate([p.noise for p in self.parts])
        ends = np.cumsum([p.act_dim for p in self.parts])
        self._slices = [slice(e - p.act_dim, e) for p, e in zip(self.parts, ends)]

    def label(self, s, action: dict) -> np.ndarray:
        return np.concatenate([p.label(s.part(p.name), np.asarray(action[p.name], float)) for p in self.parts])

    def action(self, s, y: np.ndarray) -> dict:
        return {p.name: p.action(s.part(p.name), y[sl]) for p, sl in zip(self.parts, self._slices)}

    def prop(self, s) -> np.ndarray:
        return np.concatenate([v for p in self.parts for v in p.prop(s.part(p.name))]).astype(np.float32)

    def priv(self, s) -> np.ndarray:
        frames = [(s.part(n).pos, rot(s.part(n).quat).inv()) for n in self.frames]
        out = []
        for name in self.objects:
            b = s.body(name)
            out += [b.pos, rot(b.quat).as_matrix().ravel()] + [Rf.apply(b.pos - pf) for pf, Rf in frames]
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)

    def error(self, pred: np.ndarray, label: np.ndarray) -> dict:
        """Imitation error per part and metric, e.g. {"right_arm pos_cm": ..., "right_hand joint_rad": ...}."""
        return {f"{p.name} {k}": v for p, sl in zip(self.parts, self._slices) for k, v in p.error(pred[sl], label[sl]).items()}
