"""EmbodiedSWE adapter: robobench presets on Isaac Sim 5.1 / Isaac Lab 2.3.

Supported: the Franka presets in operational-space control, `<suite>.<scene>.franka.osc`. The
benchmark source in `thirdparty/EmbodiedSWE` is read-only; what is added is local to this process:
the student's cameras (Isaac Lab tiled cameras, injected into the scene's assets before the build,
as EmbodiedSWE's own replay does) and the room's dome lights inside the env tree switched off.
The configured cylinder_backend also selects analytic or convex cylinder collision geometry;
bulb defaults to convex in every phase. Other physics settings come from the preset.

The robot is two parts:

    arm      Pose: the hand body `panda_hand` (the controller's frame) and the 7 arm joints; extra
             fields angvel, qd, target_pos, target_quat (the target the controller holds)
    gripper  Joints(1): the target opening of each finger (m; 0 closed, 0.04 open), the same for
             both fingers; extra field fingers (both finger positions)

The controller's own action is a pose change from the current hand pose, low-pass filtered
(`ema_factor`) and latched once per control step. `step` inverts both, so the target the
controller latches is exactly the commanded absolute pose.

All environments of a batch share one GPU simulation. Positions are in each environment's own
frame (its origin subtracted). Every slot is reset on its own with `BaseEnv.reset(env_ids=[i],
seed=seed)`, which seeds the global `random`, numpy and torch generators: a replay starts from
the same state, but GPU physics depends on the batch it runs in, so the trajectory may diverge.

Isaac starts in the process that first builds an environment: the batch worker, or a probe.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import math
import os
import re
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation as R

from cgpl.benches.base import Slot, TaskSpec, VecEnv
from cgpl.config import ROOT
from cgpl.core.parts import Joints, Pose
from cgpl.core.state import Layout, State

BENCH = ROOT / "thirdparty" / "EmbodiedSWE"
SIZE = 128
_P: dict = {}


def _robobench():
    """(ENVS, SCENES, ROBOTS); app-free, from the submodule."""
    if "registries" not in _P:
        sys.dont_write_bytecode = True   # keep the submodule tree clean
        os.environ.setdefault("COSIGEN_ASSET_DIR", str(ROOT / ".cache" / "embodiedswe-assets"))
        if str(BENCH) not in sys.path:
            sys.path.insert(0, str(BENCH))
        import robobench

        if not robobench.__file__.startswith(str(BENCH) + os.sep):
            raise ImportError(f"robobench was imported from {robobench.__file__}, not from {BENCH}; import "
                              "cgpl.benches.embodiedswe.adapter before anything that imports robobench")
        with contextlib.redirect_stdout(io.StringIO()):
            robobench.discover()
        from robobench.core.registries import ENVS, ROBOTS, SCENES

        _P["registries"] = (ENVS, SCENES, ROBOTS)
    return _P["registries"]


def tasks() -> list[str]:
    """Every registered Franka operational-space preset (not only those of the published roster)."""
    return sorted(k for k in _robobench()[0].list() if k.endswith(".franka.osc"))


def _preset(task: str):
    """(EnvCfg, scene class, scene cfg)."""
    if task not in tasks():
        raise ValueError(f"unsupported task {task!r}; supported: {tasks()}")
    envs, scenes, _ = _robobench()
    from robobench.core.assets import ensure_assets, scene_asset_groups

    pcfg = envs.get(task)()
    scene_cls = scenes.get(pcfg.scene)
    ensure_assets(scene_asset_groups(scene_cls))   # some scenes read their assets when constructed
    return pcfg, scene_cls, pcfg.scene_cfg if pcfg.scene_cfg is not None else scene_cls().cfg


def instruction(task: str) -> str:
    """The Goal paragraph of the scene's description (EmbodiedSWE's language instruction)."""
    _, scene_cls, scfg = _preset(task)
    text = scene_cls(scfg).describe()
    m = re.search(r"Goal:\s*(.+?)(?:\n\s*\n|$)", text, re.DOTALL)
    return " ".join((m.group(1) if m else text).split())


def spec(task: str, cfg: dict) -> TaskSpec:
    pcfg, scene_cls, scfg = _preset(task)
    from robobench.robots.franka import FrankaRobot

    dt = float(pcfg.sim_overrides.get("dt", scene_cls(scfg).sim_cfg().dt))
    control_dt = dt * max(1, round(FrankaRobot.TORQUE_CONTROL_DT / dt))
    if not cfg.get("episode_seconds"):
        raise ValueError(f"{task}: set episode_seconds in cgpl/configs/embodiedswe.yaml")
    if not cfg.get("objects"):
        raise ValueError(f"{task}: list the objects in cgpl/configs/embodiedswe.yaml")
    n = cfg["noise"]
    parts = (Pose("arm", n["pos"], n["rot"], n_q=7), Joints("gripper", 1, n["gripper"], scale=0.04, unit="m"))
    return TaskSpec(
        bench="embodiedswe", task=task, instruction=instruction(task), parts=parts,
        max_steps=math.ceil(float(cfg["episode_seconds"]) / control_dt), control_dt=control_dt,
        cams=tuple((c, tuple(w) if w else None) for c, w in cfg["cams"]), render=int(cfg["render"]),
        objects=tuple(cfg["objects"]))


def make_vec(task: str, cfg: dict, n: int) -> IsaacVec:
    return IsaacVec(task, cfg, n)


def make(task: str, cfg: dict) -> Slot:
    return Slot(make_vec(task, cfg, 1))


def fresh_episodes(task: str) -> bool:
    """Grasp-weld joints are consumed for the lifetime of the Isaac process, not reset per episode."""
    return bool(getattr(_preset(task)[2], "grasp_weld", False))


def card(env) -> str:
    from cgpl.benches.embodiedswe.task_card import card as _card

    return _card(env.venv if isinstance(env, Slot) else env)


def _boot(device: str, cameras: bool, cylinder_backend: str = "analytic") -> None:
    if cylinder_backend not in ("analytic", "convex"):
        raise ValueError("cylinder_backend must be analytic or convex")
    if "app" in _P:
        if cylinder_backend != _P["cylinder_backend"]:
            raise RuntimeError("Cylinder backend cannot change in a running Isaac process; start a new worker")
        if cameras and not _P["cameras"]:
            raise RuntimeError("Isaac already runs in this process without cameras")
        return
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    _robobench()
    argv, sys.argv = sys.argv, sys.argv[:1]   # Kit reads the command line
    try:
        from isaaclab.app import AppLauncher

        # multi_gpu=False: RTX renders on the device's GPU only, not split over every GPU
        # (Isaac Lab's own setting for one process per GPU)
        # CUDA_VISIBLE_DEVICES remaps CUDA ordinals but not Vulkan's GPU indices.
        # On Sim 5.1, isolate one physical GPU as cuda:0 (Fabric's supported device)
        # and explicitly point RTX at that same GPU via its Vulkan index.
        render_gpu = os.environ.get("CGPL_RENDER_GPU")
        kit_args = "" if render_gpu is None else f"--/renderer/activeGpu={int(render_gpu)}"
        # Set both modes explicitly before the scene is built and its shapes are cooked.
        approximate = cylinder_backend == "convex"
        kit_args += f" --/physics/collisionApproximateCylinders={str(approximate).lower()}"
        _P["app"] = AppLauncher(
            headless=True, enable_cameras=cameras, device=device, multi_gpu=False, kit_args=kit_args).app
        import carb

        if carb.settings.get_settings().get("/physics/collisionApproximateCylinders") != approximate:
            raise RuntimeError(f"Isaac did not apply cylinder_backend={cylinder_backend}")
        _P["cylinder_backend"] = cylinder_backend
    finally:
        sys.argv = argv
    _P["cameras"] = cameras


def _lookat(eye, target) -> tuple:
    """wxyz of a camera at `eye` looking at `target` (Isaac's world camera convention: +x forward, +z up)."""
    f = np.subtract(target, eye, dtype=float)
    f /= max(np.linalg.norm(f), 1e-9)
    left = np.cross([0.0, 0.0, 1.0], f)
    left = left / np.linalg.norm(left) if np.linalg.norm(left) > 1e-6 else np.array([0.0, 1.0, 0.0])
    q = R.from_matrix(np.stack([f, left, np.cross(f, left)], 1)).as_quat()
    return tuple(float(x) for x in q[[3, 0, 1, 2]])


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}/"))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _isolate_grasp_welds(env) -> None:
    """Keep runtime weld edits local to each cloned environment.

    Isaac Lab's replicated environments inherit USD opinions from env_0. The
    grasp-weld scene changes these three attributes during a grip or release;
    without local opinions, an edit in env_0 also changes untouched clones.
    Author the current values before any episode starts. Geometry, joint
    targets, and physics settings stay the same.
    """
    for sites in getattr(env.scene, "_gw_paths", ())[1:]:
        for pool in sites:
            for path in pool:
                prim = env.stage.GetPrimAtPath(path)
                for name in ("physics:jointEnabled", "physics:localPos0", "physics:localRot0"):
                    attr = prim.GetAttribute(name)
                    if not attr or attr.Get() is None:
                        raise RuntimeError(f"missing grasp-weld attribute: {path}.{name}")
                    attr.Set(attr.Get())


def _isolate_emissive_materials(env) -> None:
    """Keep each bulb's runtime glow changes local to its cloned environment.

    The scene caches these USD attributes per environment, but clones inherit
    env_0's values until they have local opinions. Preserve the initial values
    while authoring those opinions before any episode starts.
    """
    for bulbs in getattr(env.scene, "_emissive", ())[1:]:
        for attributes in bulbs:
            if attributes is None:  # the benchmark disables glow for missing materials
                continue
            for attr in attributes:
                value = attr.Get()
                if value is None:
                    raise RuntimeError(f"missing emissive attribute value: {attr.GetPath()}")
                attr.Set(value)


class IsaacVec(VecEnv):
    def __init__(self, task: str, cfg: dict, n: int):
        self.spec = sp = spec(task, cfg)
        self.task, self.cfg, self.n = task, cfg, n
        dev = cfg.get("device") or os.environ.get("CGPL_DEVICE") or "cuda"
        self.device = "cuda:0" if dev == "cuda" else dev
        self.cylinder_backend = cfg.get("cylinder_backend", "analytic")
        _boot(self.device, bool(sp.cams), self.cylinder_backend)
        import torch

        _, _, robots = _robobench()
        pcfg, scene_cls, scfg = _preset(task)
        robot_cls = robots.get(pcfg.robot)
        over = {"num_envs": n, "device": self.device}
        if not cfg["room"]:
            over["room"] = None
        if cfg.get("render_cfg"):
            ov = dict(pcfg.sim_overrides)
            ov["render"] = {**ov.get("render", {}), **cfg["render_cfg"]}
            over["sim_overrides"] = ov
        self.views = self._views(scene_cls, robot_cls) if sp.cams else {}
        if self.views and not cfg["room"]:
            over["env_spacing"] = max(pcfg.env_spacing, 2.0 * cfg["far"])   # neighbours beyond the far clip
        cams = self._camera_cfgs(robot_cls(pcfg.robot_cfg).prim_name, float(getattr(scfg, "surface_z", 0.0) or 0.0))
        static = {k: c for k, c in cams.items() if not self.views[k].get("link")}
        ego = {k: c for k, c in cams.items() if self.views[k].get("link")}
        scene_assets, robot_assets = scene_cls.assets, robot_cls.assets
        scene_cls.assets = lambda s: {**scene_assets(s), **static}
        robot_cls.assets = lambda s: {**robot_assets(s), **ego}   # after the robot, whose link they ride
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.raw = env = pcfg.build(**over)
        finally:
            scene_cls.assets, robot_cls.assets = scene_assets, robot_assets
        _isolate_grasp_welds(env)
        _isolate_emissive_materials(env)
        if self.views:
            for prim in list(env.stage.Traverse()):
                if prim.GetTypeName() == "DomeLight" and str(prim.GetPath()).startswith("/World/envs/"):
                    prim.SetActive(False)

        robot, art = env.robot, env.robot.articulation
        self.osc, self.grip = robot.controller.controllers
        oc = self.osc.cfg
        if type(self.osc).__name__ != "OperationalSpaceController" or getattr(oc, "unidirectional_rot", False):
            raise NotImplementedError(f"{task}: expected the plain operational-space arm controller")
        self.ema, self.pos_scale, self.rot_scale = float(oc.ema_factor), float(oc.pos_scale), float(oc.rot_scale)
        period = robot.control_period
        if abs(env.dt * period - sp.control_dt) > 1e-9:
            raise RuntimeError(f"control dt {env.dt * period} differs from the spec's {sp.control_dt}")
        self.physics_dt, self.period = env.dt, period

        grader_cls = importlib.import_module(f"robobench.suites.{task.split('.')[0]}.grader").GRADERS[pcfg.scene]
        self.grader = grader_cls(env)
        if self.grader._final_stages:
            raise NotImplementedError(f"{task}: graders with final (verdict-time) stages are not supported")
        from robobench.core.grader import BaseGrader

        bare = grader_cls.__new__(grader_cls)
        bare.setup = lambda: None
        BaseGrader.__init__(bare, env)
        self._captured = sorted(set(vars(self.grader)) - set(vars(bare)))

        self.iscene = sc = env.iscene
        self._rigid = list(sc.rigid_objects.items())
        self._arts = [(k, a) for k, a in sc.articulations.items()]
        bodies, joints, self.robot_bodies = [], {}, []
        for k, _ in self._rigid:
            bodies.append(k)
        q0 = 0
        for k, a in self._arts:
            pre = "" if a is art else f"{k}/"
            names = [pre + b for b in a.body_names]
            if a is art:
                self.robot_bodies = names
                self._ee = len(bodies) + self.osc._ee_idx
                self._arm_q = q0 + np.array(self.osc.joint_ids)
                self._fing_q = q0 + np.array(self.grip.joint_ids)
                self._fing_local = list(self.grip.joint_ids)
            bodies += names
            joints.update({pre + j: (q0 + i, 1, q0 + i, 1) for i, j in enumerate(a.joint_names)})
            q0 += a.num_joints
        self.art = art
        self.layout = Layout(parts=tuple(p.name for p in sp.parts), body={b: i for i, b in enumerate(bodies)},
                             site={}, geom={}, joint=joints, geom_body=np.zeros(0, int), body_names=bodies,
                             geom_names=[])

        self._ids = torch.arange(n, device=self.device)
        self._single_episode = bool(getattr(scfg, "grasp_weld", False))
        self._used = np.zeros(n, bool)
        self._t = np.zeros(n, int)
        self._fresh = np.ones(n, bool)
        self._succ = np.zeros(n, bool)
        self._snap = None
        self._stale, self._warm, self._imgs = True, True, None

    # -- cameras ----------------------------------------------------------------------------------

    def _views(self, scene_cls, robot_cls) -> dict:
        extra, scene, robot = self.cfg.get("views") or {}, getattr(scene_cls, "CAMERAS", {}), getattr(robot_cls, "CAMERAS", {})
        out = {}
        for name, _ in self.spec.cams:
            if name in extra:
                v = {**extra[name], "link": None}
            elif name in scene:
                v = {**scene[name], "link": None}
            elif name in robot:
                v = dict(robot[name])
            else:
                raise ValueError(f"camera {name!r}: not in views, {scene_cls.__name__}.CAMERAS or "
                                 f"{robot_cls.__name__}.CAMERAS {sorted(robot)}")
            v.setdefault("focal", 16.0)
            out[name] = v
        return out

    def _camera_cfgs(self, robot_prim: str, surface_z: float) -> dict:
        if not self.views:
            return {}
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import TiledCameraCfg

        out = {}
        for name, v in self.views.items():
            eye, target = tuple(v["eye"]), tuple(v["target"])
            if v.get("link"):
                prim = f"{{ENV_REGEX_NS}}/{robot_prim}/{v['link']}/{name}"
            else:
                prim = "{ENV_REGEX_NS}/" + name
                eye, target = (eye[0], eye[1], eye[2] + surface_z), (target[0], target[1], target[2] + surface_z)
            out[name] = TiledCameraCfg(
                prim_path=prim, width=self.spec.render, height=self.spec.render, data_types=["rgb"],
                update_period=0.0,
                offset=TiledCameraCfg.OffsetCfg(pos=eye, rot=_lookat(eye, target), convention="world"),
                spawn=sim_utils.PinholeCameraCfg(focal_length=float(v["focal"]), clipping_range=(0.05, float(self.cfg["far"]))))
        return out

    def _render(self) -> None:
        """Render current poses, discarding DLSS history after an episode reset."""
        self.raw.sim.forward()
        if self._warm:
            import carb.settings

            settings = carb.settings.get_settings()
            key = "/rtx-transient/post/dlss/forceParamReset"
            # A teleport must not blend with the previous episode. Extra warm-up renders
            # alone leave trails; pulse the DLSS reset for one render, then warm up normally.
            settings.set(key, True)
            try:
                self.raw.sim.render()
            finally:
                settings.set(key, False)
        for _ in range(1 + (int(self.cfg["warmup"]) if self._warm else 0)):
            self.raw.sim.render()
        self._stale, self._warm, self._imgs = False, False, None

    def _camera(self, name: str):
        sensor = self.iscene.sensors[name]
        sensor.update(0.0, force_recompute=True)
        return sensor.data.output["rgb"][..., :3]

    def images(self, ids):
        import torch
        import torch.nn.functional as F

        if not self.views:
            raise RuntimeError("no cameras are configured for this environment")
        if self._stale:
            self._render()
        if self._imgs is None:
            out = []
            for name, crop in self.spec.cams:
                x = self._camera(name)
                if crop is not None:
                    r0, c0, side = crop
                    x = x[:, r0:r0 + side, c0:c0 + side]
                x = x.permute(0, 3, 1, 2).float()
                if x.shape[-1] != SIZE:
                    x = F.interpolate(x, size=(SIZE, SIZE), mode="area")
                out.append(x.round().clamp(0, 255).to(torch.uint8))
            self._imgs = torch.stack(out, 1)
        return self._imgs[torch.as_tensor(ids, device=self._imgs.device)].cpu().numpy()

    def frame(self, i, camera, size=480):
        import cv2

        if camera not in self.views:
            raise ValueError(f"camera {camera!r} is not configured; configured: {sorted(self.views)}")
        if self._stale:
            self._render()
        im = self._camera(camera)[i].cpu().numpy()
        return cv2.resize(im, (size, size), interpolation=cv2.INTER_LINEAR if size > im.shape[0] else cv2.INTER_AREA)

    # -- episodes ---------------------------------------------------------------------------------

    def reset(self, i, seed):
        import torch

        if self._single_episode and self._used[i]:
            raise RuntimeError(f"{self.task}: grasp-weld joints cannot be reused across episodes in one simulator "
                               "slot; run episodes through Runner.map, which starts a fresh batch per wave")
        ids = torch.tensor([i], device=self.device)
        self.raw.reset(ids, seed=seed)
        self.raw.sim.forward()   # link poses of the written joint state
        self.iscene.update(0.0)
        if self._captured:
            fresh = type(self.grader)(self.raw)
            for k in self._captured:
                old, new = getattr(self.grader, k), getattr(fresh, k)
                if isinstance(old, torch.Tensor) and old.shape[:1] == (self.n,):
                    old[i] = new[i]
                elif not (old is new or _equal(old, new)):
                    raise NotImplementedError(f"grader attribute {k!r} is captured at reset but not per environment")
        self._t[i], self._fresh[i], self._succ[i], self._used[i] = 0, True, False, True
        self._snap, self._stale, self._warm = None, True, True

    def _snapshot(self) -> SimpleNamespace:
        if self._snap is not None:
            return self._snap
        import torch

        o = self.iscene.env_origins
        pose = [obj.data.root_link_pose_w[:, None] for _, obj in self._rigid] + \
               [a.data.body_link_pose_w for _, a in self._arts]
        vel = [obj.data.root_link_vel_w[:, None] for _, obj in self._rigid] + \
              [a.data.body_link_vel_w for _, a in self._arts]
        pose, vel = torch.cat(pose, 1), torch.cat(vel, 1)
        osc = self.osc
        tp = osc._target_pos - o if osc._target_pos is not None else pose[:, self._ee, :3] - o
        tq = osc._target_quat if osc._target_quat is not None else pose[:, self._ee, 3:7]

        def c(x):
            return x.detach().double().cpu().numpy()

        env_vars = {}
        for k, v in _flat(self.raw.scene.get_state(self._ids)).items():
            if isinstance(v, torch.Tensor) and v.shape[-1] != 13 and v[0].numel() <= 64:
                env_vars[k] = v.detach().cpu().numpy()
        self._snap = SimpleNamespace(
            pos=c(pose[..., :3] - o[:, None]), quat=c(pose[..., 3:7]), vel=c(vel[..., :3]), angvel=c(vel[..., 3:6]),
            qpos=c(torch.cat([a.data.joint_pos for _, a in self._arts], 1)),
            qvel=c(torch.cat([a.data.joint_vel for _, a in self._arts], 1)),
            fing_target=c(self.art.data.joint_pos_target[:, self._fing_local]), target_pos=c(tp), target_quat=c(tq),
            env=env_vars)
        return self._snap

    def state(self, i):
        S, e = self._snapshot(), self._ee
        pos, quat = S.pos[i], S.quat[i]
        fresh = self._fresh[i]
        parts = {
            "arm": SimpleNamespace(
                kind="pose", pos=pos[e], quat=quat[e], vel=S.vel[i, e], angvel=S.angvel[i, e],
                q=S.qpos[i, self._arm_q], qd=S.qvel[i, self._arm_q],
                target_pos=pos[e].copy() if fresh else S.target_pos[i], target_quat=quat[e].copy() if fresh else S.target_quat[i]),
            "gripper": SimpleNamespace(
                kind="joints", q=S.qpos[i, self._fing_q].mean(keepdims=True), qd=S.qvel[i, self._fing_q].mean(keepdims=True),
                target=S.fing_target[i].mean(keepdims=True), fingers=S.qpos[i, self._fing_q]),
        }
        z3, z = np.zeros((0, 3)), np.zeros(0)
        return State(self.layout, step=self._t[i], time=self._t[i] * self.spec.control_dt, parts=parts,
                     env={k: v[i] for k, v in S.env.items()}, info={"success": bool(self._succ[i])},
                     xpos=pos, xquat=quat, vel=S.vel[i], angvel=S.angvel[i], site_pos=z3, site_mat=np.zeros((0, 9)),
                     qpos=S.qpos[i], qvel=S.qvel[i], con_geom=np.zeros((0, 2), int), con_dist=z, con_force=z)

    def step(self, actions, render=False):
        import torch

        S, e = self._snapshot(), self._ee
        pos, quat = S.pos[:, e], S.quat[:, e]
        tp, tq, grip = pos.copy(), quat.copy(), S.fing_target.mean(1)
        for i, a in actions.items():
            tp[i], tq[i], grip[i] = a["arm"][:3], a["arm"][3:7], a["gripper"][0]

        def wxyz(q):
            return R.from_quat(q[:, [1, 2, 3, 0]])

        eff = np.concatenate([(tp - pos) / self.pos_scale,
                              (wxyz(tq) * wxyz(quat).inv()).as_rotvec() / self.rot_scale], 1)
        prev = self.osc._prev_action
        prev = prev.detach().double().cpu().numpy() if prev is not None else np.zeros_like(eff)
        raw = np.concatenate([(eff - (1.0 - self.ema) * prev) / self.ema, np.repeat(grip[:, None], 2, 1)], 1)
        self.raw.step(torch.tensor(raw, dtype=torch.float32, device=self.device), render=bool(render and self.views))
        self._t += 1
        self._fresh[:] = False
        self._snap, self._imgs = None, None
        self._stale = not (render and self.views)
        self._succ = torch.as_tensor(self.grader.check_success()).reshape(-1).expand(self.n).cpu().numpy().astype(bool)
        return {i: bool(self._succ[i]) or self._t[i] >= self.spec.max_steps for i in actions}

    def success(self, i):
        return bool(self._succ[i])


def _equal(a, b) -> bool:
    try:
        return bool(np.all(a == b))
    except Exception:
        return False
