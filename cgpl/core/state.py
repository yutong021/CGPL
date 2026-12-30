"""The privileged state a teacher receives: a read-only copy of the simulator at one control step.

A `State` holds plain numpy copies and a static name index (`Layout`). It has no handle on the
simulator, so a teacher can read everything and change nothing.

    s.step, s.time
    s.parts                   names of the robot's parts, in action order
    s.part("right_hand")      that part's fields (see cgpl.core.parts; the task card lists them)
    s.body("peg")             pos, quat, vel, angvel
    s.site("table_top")       pos, mat
    s.joint("hinge")          q, qd
    s.contacts("peg", "tray") contacts between two geoms or bodies (either argument optional)
    s.touching("peg", "tray")
    s.env["_nail_depth"]      scalar variables the environment keeps outside the simulator
    s.info                    the environment's last `info`
    s.names("body")           what exists

World frame, SI units, quaternions wxyz. Velocities are at the body origin, in the world frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np


@dataclass
class Layout:
    """Name index of one environment; built once by the bench adapter."""

    parts: tuple[str, ...]
    body: dict[str, int]
    site: dict[str, int]
    geom: dict[str, int]
    joint: dict[str, tuple[int, int, int, int]]  # name -> (qpos address, qpos size, dof address, dof size)
    geom_body: np.ndarray                        # geom id -> body id
    body_names: list[str] = field(default_factory=list)
    geom_names: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Contact:
    geom1: str
    geom2: str
    body1: str
    body2: str
    dist: float    # negative: penetration depth
    force: float   # normal force


class State:
    __slots__ = ("step", "time", "env", "info", "_parts", "_L", "_xpos", "_xquat", "_vel", "_angvel", "_site_pos",
                 "_site_mat", "_qpos", "_qvel", "_con_geom", "_con_dist", "_con_force")

    def __init__(self, layout: Layout, *, step, time, parts, env, info, xpos, xquat, vel, angvel, site_pos, site_mat,
                 qpos, qvel, con_geom, con_dist, con_force):
        self._L, self.step, self.time, self.env, self.info = layout, int(step), float(time), env, info
        self._parts = parts
        self._xpos, self._xquat, self._vel, self._angvel = xpos, xquat, vel, angvel
        self._site_pos, self._site_mat, self._qpos, self._qvel = site_pos, site_mat, qpos, qvel
        self._con_geom, self._con_dist, self._con_force = con_geom, con_dist, con_force
        for a in (xpos, xquat, vel, angvel, site_pos, site_mat, qpos, qvel, con_geom, con_dist, con_force):
            a.flags.writeable = False
        for part in parts.values():
            for a in vars(part).values():
                if isinstance(a, np.ndarray):
                    a.flags.writeable = False

    @property
    def parts(self) -> tuple[str, ...]:
        return self._L.parts

    def part(self, name: str) -> SimpleNamespace:
        return self._parts[name]

    def body(self, name: str) -> SimpleNamespace:
        i = self._L.body[name]
        return SimpleNamespace(pos=self._xpos[i], quat=self._xquat[i], vel=self._vel[i], angvel=self._angvel[i])

    def site(self, name: str) -> SimpleNamespace:
        i = self._L.site[name]
        return SimpleNamespace(pos=self._site_pos[i], mat=self._site_mat[i].reshape(3, 3))

    def joint(self, name: str) -> SimpleNamespace:
        qa, qn, va, vn = self._L.joint[name]
        if qn == 1:
            return SimpleNamespace(q=float(self._qpos[qa]), qd=float(self._qvel[va]))
        return SimpleNamespace(q=self._qpos[qa:qa + qn], qd=self._qvel[va:va + vn])

    def names(self, kind: str) -> list[str]:
        """kind: body, site, joint, geom, env."""
        return sorted(self.env) if kind == "env" else sorted(getattr(self._L, kind))

    def _geoms(self, name: str | None):
        """Geom ids selected by a geom name or a body name; None selects everything."""
        if name is None:
            return None
        if name in self._L.geom:
            return np.array([self._L.geom[name]])
        if name in self._L.body:
            return np.flatnonzero(self._L.geom_body == self._L.body[name])
        raise KeyError(f"no geom or body named {name!r}")

    def contacts(self, a: str | None = None, b: str | None = None) -> list[Contact]:
        ga, gb = self._geoms(a), self._geoms(b)
        L, out = self._L, []
        for (g1, g2), dist, force in zip(self._con_geom, self._con_dist, self._con_force):
            fwd = (ga is None or g1 in ga) and (gb is None or g2 in gb)
            rev = (ga is None or g2 in ga) and (gb is None or g1 in gb)
            if fwd or rev:
                out.append(Contact(L.geom_names[g1], L.geom_names[g2], L.body_names[L.geom_body[g1]],
                                   L.body_names[L.geom_body[g2]], float(dist), float(force)))
        return out

    def touching(self, a: str, b: str) -> bool:
        return bool(self.contacts(a, b))
