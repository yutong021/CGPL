"""The task card: facts about one EmbodiedSWE task, generated from the benchmark. No solution hints."""

from __future__ import annotations

import dataclasses
import inspect
import re
import textwrap
from pathlib import Path

import numpy as np

from cgpl.config import ROOT
from cgpl.core.parts import rot


def _r(x, n: int = 4):
    return np.round(np.asarray(x, dtype=float), n).tolist()


def _rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _code(obj) -> str:
    return "```python\n" + textwrap.dedent(inspect.getsource(obj)).rstrip() + "\n```"


def _methods(cls, roots: list[str], depth: int = 2) -> list[str]:
    """`roots` and the methods of `cls` they call (`self.name(` / `self.name`), `depth` levels deep."""
    seen, todo = [], [r for r in roots if callable(getattr(cls, r, None))]
    for _ in range(depth + 1):
        nxt = []
        for name in todo:
            if name in seen:
                continue
            seen.append(name)
            try:
                src = inspect.getsource(getattr(cls, name))
            except (TypeError, OSError):
                continue
            nxt += [m for m in re.findall(r"self\.(\w+)", src)
                    if m not in seen and inspect.isfunction(getattr(cls, m, None))]
        todo = nxt
    return seen


def card(env) -> str:
    sp, raw = env.spec, env.raw
    scene, grader = raw.scene, env.grader
    env.reset(0, 0)
    s = env.state(0)
    robot = set(env.robot_bodies)
    L: list[str] = []
    add = L.append

    add(f"# Task card: {sp.task} (EmbodiedSWE)\n")
    add("## Task\n")
    add(f"> {sp.instruction}\n")
    add("This instruction is the task. The success check below is how the benchmark scores an episode; where the "
        "check is weaker than the instruction, the instruction still holds.\n")
    add("The benchmark's description of the scene and robot, verbatim:\n")
    add("\n".join("> " + line for line in raw.describe().splitlines()) + "\n")

    add("## Episode\n")
    add(f"- At most {sp.max_steps} control steps of {sp.control_dt:.4f} s ({env.period} physics steps of "
        f"{env.physics_dt:.5f} s each). The episode ends at the first step whose success check passes.")
    add("- Everything that varies between episodes is drawn in the scene's `reset` (below).")
    add("- Replays (`./cgpl trace`, `./cgpl view`, or re-running an episode) start from exactly the same state, but "
        "this is a GPU simulator that steps many environments together, and an environment's physics depends "
        "slightly on the batch it runs in. The trajectory after the start can therefore differ from the run in which "
        "you saw it, and a failure may not reappear in a replay. Judge the teacher by success rates over many "
        "episodes.")
    add(f"- Scene source (read-only): `{_rel(inspect.getsourcefile(type(scene)))}`; success check: "
        f"`{_rel(inspect.getsourcefile(type(grader)))}`.\n")

    add("## Success check (benchmark code)\n")
    add(_code(type(grader).check_success) + "\n")
    used = re.findall(r"self\.scene\.(\w+)", inspect.getsource(type(grader).check_success))
    for name in _methods(type(scene), used):
        add(_code(getattr(type(scene), name)) + "\n")

    add("## Reset: what varies per episode (benchmark code)\n")
    for name in _methods(type(scene), ["reset"], depth=1):
        add(_code(getattr(type(scene), name)) + "\n")
    if dataclasses.is_dataclass(scene.cfg):
        add("Scene configuration (`self.cfg`) of this task:\n\n```python")
        for f in dataclasses.fields(scene.cfg):
            v = getattr(scene.cfg, f.name)
            add(f"{f.name} = {_rel(v) if isinstance(v, str) and '/' in v else repr(v)}")
        add("```\n")

    parts = {p.name: p for p in sp.parts}
    x, g = s.part("arm"), s.part("gripper")
    Rh = rot(x.quat)
    osc, rc = env.osc, raw.robot.cfg
    add("## Robot and action\n")
    add(f"`act(state)` returns a dict with one entry per part, {list(parts)}:\n")
    for p in sp.parts:
        add(f"- `{p.name}` ({p.kind}): {p.describe()}")
    add("\nA Franka Panda arm with a parallel-jaw gripper, fixed to the table. `arm` is the hand body `panda_hand`, "
        "driven by the benchmark's operational-space controller: once per control step the target pose is set, then "
        f"a torque law pulls the hand toward it on each of the {env.period} physics steps (stiffness "
        f"{_r(osc._kp.tolist(), 1)} for x, y, z, roll, pitch, yaw, critically damped; a nullspace spring toward "
        f"the joint posture {_r(osc._q_default.tolist(), 3)}; torques clamped at ±{osc.cfg.torque_limit:g} N·m). "
        "A target farther than the hand can travel in one step is approached over several steps. Extra state "
        "fields: `angvel`, `qd` (the 7 joint velocities), `target_pos`, `target_quat` (the target the controller "
        "holds; the hand's own pose right after reset).")
    add(f"`gripper` sets both fingers to the same position target (m, each finger: 0 closed, 0.04 open), held by "
        f"a PD controller (stiffness {rc.gripper_stiffness:g}, damping {rc.gripper_damping:g}). Extra state field "
        "`fingers`: both finger positions. Its `q`, `qd` and `target` are the means over the two fingers.\n")
    add(f"- Base body `panda_link0` at {_r(s.body('panda_link0').pos)}, orientation {_r(s.body('panda_link0').quat)}.")
    add(f"- Hand after reset: position {_r(x.pos)}, quaternion {_r(x.quat)}; joint angles {_r(x.q, 3)}; fingers "
        f"{_r(g.fingers)}.")
    for b in ("panda_leftfinger", "panda_rightfinger"):
        add(f"- Body `{b}`: origin at {_r(Rh.inv().apply(s.body(b).pos - x.pos))} in the hand frame after reset.")
    add("")

    add("## State\n")
    add("`state` is a read-only copy of the simulator (see AGENTS.md for the accessors). Positions are in this "
        "environment's own frame (all environments share one world, each with its own origin); orientations and "
        "velocities are in the world frame, which has the same axes. There are no sites, and contacts are not "
        "available on this bench: `state.contacts(...)` is always empty.\n")
    add("Bodies outside the robot, with their pose after one reset (the pose varies per episode):\n")
    add("| body | position | quaternion wxyz |\n|---|---|---|")
    for n in s.names("body"):
        if n not in robot:
            add(f"| {n} | {_r(s.body(n).pos, 3)} | {_r(s.body(n).quat, 3)} |")
    add("\nRobot bodies: " + ", ".join(f"`{n}`" for n in env.robot_bodies))
    add("\nJoints (`state.joint(name)`): " + ", ".join(f"`{n}`" for n in s.names("joint")))
    add("\nEnvironment variables (`state.env[name]`), values after reset:\n\n```python")
    for k, v in sorted(s.env.items()):
        add(f"{k} = {_r(v) if isinstance(v, np.ndarray) and v.dtype.kind == 'f' else np.asarray(v).tolist()}")
    add("```\n")
    add(f"`state.info` after reset: `{s.info}` (`success`: the success check after the last step)\n")

    add("## Geometry\n")
    add("The scene configuration above holds the dimensions the scene is built from. Prims of the bodies outside "
        "the robot in environment 0 (from the stage; sizes are bounding boxes):\n")
    add("| prim | type | position | size |\n|---|---|---|---|")
    for _, obj in env._rigid:
        root = re.sub(r"env_\.\*", "env_0", obj.cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0"))
        try:
            items = raw.describe_stage(root)
        except Exception:
            continue
        for it in items[:12]:
            add(f"| {it.get('path', '')} | {it.get('type', '')} | {_r(it['pos'], 3) if it.get('pos') is not None else ''} "
                f"| {_r(it['size'], 3) if it.get('size') is not None else ''} |")
        if len(items) > 12:
            add(f"| ... {len(items) - 12} more under {root} | | | |")
    add("")

    add("## The student that will imitate the teacher\n")
    add("- Sees only: " + ", ".join(
        f"camera `{c}`" + (f" (crop {list(w)} of a {sp.render} px render)" if w else "") for c, w in sp.cams)
        + ", each as a 128 x 128 RGB image, and the robot's proprioception: the 7 arm joint angles, hand pose and "
        "hand velocity; the gripper's opening, its velocity and last command. No object state, no memory of "
        "earlier steps.")
    add("- Outputs the hand's position change and rotation (rotation vector) to the target, and the absolute "
        "finger target; together they reproduce the teacher's action for the same state.")
    a, gp = parts["arm"], parts["gripper"]
    add("- Execution noise, fixed for this task, for checking recoverability: added to the teacher's action in "
        "`./cgpl eval` (the \"noise\" column) and in `--noise` replays; standard deviation per step and dimension: "
        f"`arm` position {a.noise[0]} m, rotation {a.noise[3]} rad; `gripper` {gp.noise[0]} m.")
    return "\n".join(L) + "\n"
