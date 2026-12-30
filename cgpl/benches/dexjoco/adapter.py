"""DexJoCo adapter: the benchmark's own environments, unmodified, in the `rand_obj` setting.

The benchmark source in `thirdparty/dexjoco` is read-only. What changes is local to this process:
the on-screen renderer class is replaced by a no-op before an environment is built (the student's
cameras bring their own offscreen renderer), and the real-time sleep in `step` is switched off on
the instance.

The robot is a Franka arm with a 16-joint Allegro hand, one or two of them. Each arm is two parts:

    arm  / right_arm / left_arm     Pose: the flange (site `attachment_site`), tracked by the
                                    environment's operational-space controller; extra fields
                                    target_pos, target_quat (the flange target currently set)
    hand / right_hand / left_hand   Joints(16), in actuator order; extra fields palm_pos, palm_quat

The environment's own action per arm is [flange pose 7, hand 16]; `step` assembles it from the
parts. Robot quantities are found by MuJoCo name, consistent across the 11 tasks: mocap body
`target`, site `attachment_site`, body `allegro_palm`, joints `joint1..7`, with the suffix
`_right` / `_left` on bimanual tasks.
"""

from __future__ import annotations

import importlib
import inspect
import os
import random
import re
import sys
from types import SimpleNamespace

import numpy as np

from cgpl.benches.base import TaskEnv, TaskSpec
from cgpl.config import ROOT
from cgpl.core.parts import Joints, Pose
from cgpl.core.state import Layout, State

BENCH = ROOT / "thirdparty" / "dexjoco"
SIZE = 128

ENVS = {
    "bimanual_assembly": "PandaBimanualAssemblyGymEnv",
    "bimanual_hanoi": "PandaBimanualHanoiGymEnv",
    "bimanual_microwave_cook": "PandaBimanualMicrowaveCookGymEnv",
    "bimanual_photograph": "PandaBimanualPhotographGymEnv",
    "bimanual_unlock_ipad": "PandaBimanualUnlockIpadGymEnv",
    "click_mouse": "PandaClickMouseGymEnv",
    "fold_glasses": "PandaFoldGlassesGymEnv",
    "hammer_nail": "PandaHammerNailGymEnv",
    "pick_bucket": "PandaPickBucketGymEnv",
    "pinch_tongs": "PandaPinchTongsGymEnv",
    "water_plant": "PandaWaterPlantGymEnv",
}
_RENDERERS: dict = {}
_SKIP_ATTR = re.compile(r"(_id|_ids|_gid|_gids|_adr)$|light|camera|render|^hz$|^image_obs$")


class _NoRenderer:
    def __init__(self, *a, **k):
        pass

    def render(self, *a, **k):
        return None

    def close(self):
        pass


def tasks() -> list[str]:
    return sorted(ENVS)


os.environ.setdefault("MUJOCO_GL", "egl")   # read when mujoco is first imported


def env_class(task: str):
    sys.dont_write_bytecode = True  # keep the submodule tree clean
    path = str(BENCH / "dexjoco")
    if path not in sys.path:
        sys.path.insert(0, path)
    cls = getattr(importlib.import_module("dexjoco.sim.envs"), ENVS[task])
    return cls, importlib.import_module(cls.__module__)


def instruction(task: str) -> str:
    """The benchmark's prompt, unless cgpl/configs/dexjoco.yaml gives the task its own `instruction`."""
    import yaml

    from cgpl import config

    return (config.task("dexjoco", task).get("instruction")
            or yaml.safe_load((BENCH / "configs" / "rand_obj" / f"{task}.yaml").read_text())["prompt"])


def _max_steps(cls, module) -> int:
    name = re.search(r"env_step\s*>=\s*([\w.]+)", inspect.getsource(cls.step)).group(1)
    return int(name) if name.isdigit() else int(getattr(module, name))


def make(task: str, cfg: dict) -> "DexJoCoEnv":
    return DexJoCoEnv(task, cfg)


def card(env: "DexJoCoEnv") -> str:
    from cgpl.benches.dexjoco.task_card import card as _card

    return _card(env)


class DexJoCoEnv(TaskEnv):
    def __init__(self, task: str, cfg: dict):
        import mujoco

        self.mj = mujoco
        cls, module = env_class(task)
        module.MujocoRenderer = _NoRenderer
        params = inspect.signature(cls.__init__).parameters
        kw = {"seed": 0, "render_mode": "rgb_array"}
        if "randomize" in params:
            kw["randomize"] = False   # rand_obj: object randomisation only
        if "image_obs" in params:
            kw["image_obs"] = False
        self.raw = env = cls(**kw)
        env.hz = 1e9
        self.cls, self.module = cls, module
        m = self.model = env.model
        self.data = env.data

        sides = ("right", "left") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target_right") >= 0 else ("",)
        ctrl = np.asarray(env._allegro_ctrl_ids).astype(int)
        if ctrl.size != 16 * len(sides) or (ctrl < 0).any():
            raise RuntimeError(f"{task}: unexpected hand actuators {ctrl}")
        noise = cfg["noise"]
        self._arm, parts = {}, []
        for i, side in enumerate(sides):
            sfx, pre = (f"_{side}", f"{side}_") if side else ("", "")
            jid = m.actuator_trnid[ctrl[16 * i:16 * (i + 1)], 0]
            arm_j = [m.joint(f"joint{k}{sfx}").id for k in range(1, 8)]
            self._arm[side] = SimpleNamespace(
                arm=f"{pre}arm", hand=f"{pre}hand",
                site=m.site(f"attachment_site{sfx}").id, mocap=int(m.body(f"target{sfx}").mocapid[0]),
                palm=m.body(f"allegro_palm{sfx}").id, arm_q=m.jnt_qposadr[arm_j], hand_q=m.jnt_qposadr[jid],
                hand_qd=m.jnt_dofadr[jid], ctrl=ctrl[16 * i:16 * (i + 1)], hand_joints=jid,
                root=int(m.body_rootid[m.jnt_bodyid[arm_j[0]]]))
            parts += [Pose(f"{pre}arm", noise["pos"], noise["rot"], n_q=7), Joints(f"{pre}hand", 16, noise["hand"])]

        names = lambda kind, n: [getattr(m, kind)(i).name for i in range(n)]  # noqa: E731
        bodies, geoms = names("body", m.nbody), names("geom", m.ngeom)
        qsize, vsize = {0: 7, 1: 4, 2: 1, 3: 1}, {0: 6, 1: 3, 2: 1, 3: 1}
        self.layout = Layout(
            parts=tuple(p.name for p in parts), body={n: i for i, n in enumerate(bodies) if n},
            site={n: i for i, n in enumerate(names("site", m.nsite)) if n},
            geom={n: i for i, n in enumerate(geoms) if n},
            joint={m.joint(i).name: (int(m.jnt_qposadr[i]), qsize[int(m.jnt_type[i])], int(m.jnt_dofadr[i]),
                                     vsize[int(m.jnt_type[i])]) for i in range(m.njnt) if m.joint(i).name},
            geom_body=m.geom_bodyid.copy(), body_names=bodies, geom_names=geoms)

        robot_roots = {a.root for a in self._arm.values()}
        targets = {a.mocap for a in self._arm.values()}
        self.robot_bodies = [n for i, n in enumerate(bodies) if int(m.body_rootid[i]) in robot_roots]
        movable = [n for i, n in enumerate(bodies) if n and (
            (m.body_jntnum[i] > 0 and int(m.body_rootid[i]) not in robot_roots)
            or (m.body_mocapid[i] >= 0 and int(m.body_mocapid[i]) not in targets))]
        cams = cfg.get("cams") or ([["front", None], ["handcam_rgb", None]] if len(sides) == 1 else
                                   [["back", None], ["handcam_rgb_right", None], ["handcam_rgb_left", None]])
        self.spec = TaskSpec(
            bench="dexjoco", task=task, instruction=instruction(task), parts=tuple(parts),
            max_steps=_max_steps(cls, module), control_dt=float(env.control_dt),
            cams=tuple((n, tuple(c) if c else None) for n, c in cams), render=int(cfg["render"]),
            objects=tuple(cfg.get("objects") or movable))
        self._info, self._done = {}, False

    # -- episode --------------------------------------------------------------------------------

    def reset(self, seed: int) -> None:
        """The environments draw from the global `random` and numpy generators."""
        random.seed(seed)
        np.random.seed(seed % 2**32)
        _, self._info = self.raw.reset()
        self._done = False

    def step(self, action: dict) -> bool:
        per_arm = {side: np.concatenate([action[a.arm], action[a.hand]]) for side, a in self._arm.items()}
        _, _, term, trunc, self._info = self.raw.step(per_arm[""] if "" in per_arm else per_arm)
        self._done = bool(term or trunc) or int(self.raw.env_step) >= self.spec.max_steps
        return self._done

    @property
    def success(self) -> bool:
        return bool(self._info.get("succeed", False))

    # -- privileged state -------------------------------------------------------------------------

    def state(self) -> State:
        mj, m, d = self.mj, self.model, self.data
        xpos = d.xpos.copy()
        ang = d.cvel[:, :3].copy()
        vel = d.cvel[:, 3:] + np.cross(ang, xpos - d.subtree_com[m.body_rootid])
        n = int(d.ncon)
        force, buf = np.zeros(n), np.zeros(6)
        for i in range(n):
            mj.mj_contactForce(m, d, i, buf)
            force[i] = buf[0]
        parts = {}
        for a in self._arm.values():
            fq, jac = np.zeros(4), np.zeros((3, m.nv))
            mj.mju_mat2Quat(fq, d.site_xmat[a.site])
            mj.mj_jacSite(m, d, jac, None, a.site)
            parts[a.arm] = SimpleNamespace(
                kind="pose", pos=d.site_xpos[a.site].copy(), quat=fq, vel=jac @ d.qvel, q=d.qpos[a.arm_q].copy(),
                target_pos=d.mocap_pos[a.mocap].copy(), target_quat=d.mocap_quat[a.mocap].copy())
            parts[a.hand] = SimpleNamespace(
                kind="joints", q=d.qpos[a.hand_q].copy(), qd=d.qvel[a.hand_qd].copy(), target=d.ctrl[a.ctrl].copy(),
                palm_pos=xpos[a.palm].copy(), palm_quat=d.xquat[a.palm].copy())
        return State(
            self.layout, step=self.raw.env_step, time=d.time, parts=parts, env=self.env_vars(),
            info={k: v for k, v in self._info.items() if isinstance(v, (bool, int, float, str, np.generic))},
            xpos=xpos, xquat=d.xquat.copy(), vel=vel, angvel=ang, site_pos=d.site_xpos.copy(),
            site_mat=d.site_xmat.copy(), qpos=d.qpos.copy(), qvel=d.qvel.copy(),
            con_geom=np.array(d.contact.geom[:n], dtype=int).reshape(n, 2), con_dist=np.array(d.contact.dist[:n]),
            con_force=force)

    def env_vars(self) -> dict:
        """Numbers the environment keeps in Python (counters, depths, flags); ids and rendering
        settings are left out."""
        out = {}
        for k, v in vars(self.raw).items():
            if _SKIP_ATTR.search(k):
                continue
            if isinstance(v, (bool, int, float, np.generic)):
                out[k] = v
            elif isinstance(v, np.ndarray) and v.size <= 16 and v.dtype.kind in "fiub":
                out[k] = v.copy()
        return out

    # -- images -----------------------------------------------------------------------------------

    def _renderer(self, size: int):
        """One per task and size in a process, shared by its environments: a render context holds
        GPU copies of the meshes and textures, the same for every environment of a task, and a
        process with many environments would otherwise run the GPU out of memory."""
        key = (self.spec.task, size)
        if key not in _RENDERERS:
            _RENDERERS[key] = self.mj.Renderer(self.model, size, size)
        return _RENDERERS[key]

    def _draw(self, r, camera: str) -> np.ndarray:
        """`camera` rendered by `r`, the scene built from this environment's own model (object
        sizes are drawn per episode)."""
        mj = self.mj
        cam = mj.MjvCamera()
        cam.type, cam.fixedcamid = mj.mjtCamera.mjCAMERA_FIXED, mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_CAMERA, camera)
        if cam.fixedcamid < 0:
            raise ValueError(f'The camera "{camera}" does not exist.')
        mj.mjv_updateScene(self.model, self.data, mj.MjvOption(), None, cam, mj.mjtCatBit.mjCAT_ALL, r.scene)
        return r.render()

    def images(self) -> np.ndarray:
        import cv2

        r, out = self._renderer(self.spec.render), []
        for name, crop in self.spec.cams:
            im = self._draw(r, name)
            if crop is not None:
                r0, c0, side = crop
                im = im[r0:r0 + side, c0:c0 + side]
            if im.shape[0] != SIZE:
                im = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            out.append(im)
        return np.stack(out).transpose(0, 3, 1, 2).copy()

    def frame(self, camera: str, size: int = 480) -> np.ndarray:
        return self._draw(self._renderer(size), camera).copy()

    def cameras(self) -> list[str]:
        return [self.model.camera(i).name for i in range(self.model.ncam)]
