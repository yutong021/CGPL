"""The task card: facts about one DexJoCo task, generated from the benchmark. No solution hints."""

from __future__ import annotations

import inspect
import re
import textwrap
from pathlib import Path

import numpy as np

from cgpl.config import ROOT
from cgpl.core.parts import rot

_GEOM = {0: "plane", 1: "hfield", 2: "sphere", 3: "capsule", 4: "ellipsoid", 5: "cylinder", 6: "box", 7: "mesh"}
_CONST = re.compile(r"^_?[A-Z][A-Z0-9_]*$")


def _r(x, n: int = 4):
    return np.round(np.asarray(x, dtype=float), n).tolist()


def _rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _code(obj) -> str:
    return "```python\n" + textwrap.dedent(inspect.getsource(obj)).rstrip() + "\n```"


def _constants(module) -> list[str]:
    out = []
    for k, v in vars(module).items():
        if not _CONST.match(k):
            continue
        if isinstance(v, (bool, int, float, str, Path)):
            out.append(f"{k} = {_rel(v) if isinstance(v, Path) else repr(v)}")
        elif isinstance(v, (tuple, list, np.ndarray)) and np.size(v) <= 48:
            try:
                out.append(f"{k} = {_r(v)}")
            except (TypeError, ValueError):
                pass
    return out


def card(env) -> str:
    sp, m, raw = env.spec, env.model, env.raw
    env.reset(0)
    s = env.state()
    robot = set(env.robot_bodies)
    targets = {m.body(i).name for i in range(m.nbody) if m.body_mocapid[i] in {a.mocap for a in env._arm.values()}}
    src = inspect.getsourcefile(env.cls)
    line0 = {f: inspect.getsourcelines(getattr(env.cls, f))[1] for f in ("reset", "step")}
    L: list[str] = []
    add = L.append

    add(f"# Task card: {sp.task} (DexJoCo)\n")
    add("## Task\n")
    add(f"> {sp.instruction}\n")
    add("This instruction is the task. The success check below is how the benchmark scores an episode; where the "
        "check is weaker than the instruction, the instruction still holds.\n")

    add("## Episode\n")
    add(f"- At most {sp.max_steps} control steps of {sp.control_dt} s ({int(round(sp.control_dt / raw.physics_dt))} "
        f"physics steps each). The episode ends at the first step whose success check passes.")
    add("- Randomisation setting `rand_obj`: object placement varies per episode, the scene's appearance does not.")
    add(f"- Environment source (read-only): `{_rel(src)}`; `reset` at line {line0['reset']}, `step` at line "
        f"{line0['step']}.\n")

    add("## Success check (benchmark code)\n")
    for name, fn in inspect.getmembers(env.cls, inspect.isfunction):
        if "success" in name:
            add(_code(fn) + "\n")
    add("## Reset: what varies per episode (benchmark code)\n")
    add(_code(env.cls.reset) + "\n")
    consts = _constants(env.module)
    if consts:
        add("Module constants of the environment:\n\n```python\n" + "\n".join(consts) + "\n```\n")

    parts = {p.name: p for p in sp.parts}
    add("## Robot and action\n")
    add(f"`act(state)` returns a dict with one entry per part, {list(parts)}:\n")
    for p in sp.parts:
        add(f"- `{p.name}` ({p.kind}): {p.describe()}")
    add("\nA Franka arm with a 16-joint Allegro hand"
        + (" on each side" if len(env._arm) > 1 else "") + ". Each `*arm` part is the arm's flange; the "
        "environment's operational-space controller (gains in `step`) tracks its target pose. Extra state fields: "
        "`target_pos`, `target_quat` (the flange target currently set). Each `*hand` part is position-controlled; "
        "extra state fields `palm_pos`, `palm_quat`. `target` of a hand reads 0 after reset until the first step.\n")
    for a in env._arm.values():
        x, h = s.part(a.arm), s.part(a.hand)
        Rf = rot(x.quat)
        add(f"### `{a.arm}` and `{a.hand}`\n")
        add(f"- Base body `{m.body(a.root).name}` at {_r(s._xpos[a.root])}.")
        add(f"- Flange (site `{m.site(a.site).name}`) after reset: position {_r(x.pos)}, quaternion {_r(x.quat)}.")
        add(f"- Palm body `{m.body(a.palm).name}`: origin at {_r(Rf.inv().apply(h.palm_pos - x.pos))} in the "
            f"flange frame, orientation {_r((Rf.inv() * rot(h.palm_quat)).as_quat()[[3, 0, 1, 2]])} (wxyz) relative "
            "to the flange.")
        add(f"- `{a.hand}` joints, in command order: index, name, range (rad), value after reset\n")
        add("| i | joint | low | high | reset |\n|---|---|---|---|---|")
        for i, j in enumerate(a.hand_joints):
            lo, hi = m.jnt_range[j]
            add(f"| {i} | {m.joint(j).name} | {lo:.3f} | {hi:.3f} | {h.q[i]:.3f} |")
        children = {int(p) for p in m.body_parentid}
        Rp = rot(h.palm_quat)
        tips = []
        for i in range(m.nbody):
            p, chain = i, False
            while p > 0 and not chain:
                chain, p = p == a.palm, int(m.body_parentid[p])
            if chain and i not in children and i != a.palm:
                tips.append(f"`{m.body(i).name}` {_r(Rp.inv().apply(s._xpos[i] - h.palm_pos), 3)}")
        add("\n- Last body of each finger, origin in the palm frame after reset: " + "; ".join(tips) + "\n")

    add("## State\n")
    add("`state` is a read-only copy of the simulator (see AGENTS.md for the accessors). Names in this task:\n")
    add("Bodies outside the robot, with their pose after one reset (the pose varies per episode):\n")
    add("| body | position | quaternion wxyz | moves |\n|---|---|---|---|")
    for i in range(1, m.nbody):
        n = m.body(i).name
        if n and n not in robot and n not in targets:
            moves = "mocap" if m.body_mocapid[i] >= 0 else ("joint" if m.body_jntnum[i] > 0 else "")
            add(f"| {n} | {_r(s._xpos[i], 3)} | {_r(s._xquat[i], 3)} | {moves} |")
    joints = [(m.joint(i).name, i) for i in range(m.njnt)
              if m.joint(i).name and m.body(m.jnt_bodyid[i]).name not in robot]
    if joints:
        add("\nJoints outside the robot (`state.joint(name)`): " + ", ".join(
            f"`{n}` ({'free' if m.jnt_type[i] == 0 else 'ball' if m.jnt_type[i] == 1 else 'slide' if m.jnt_type[i] == 2 else 'hinge'})"
            for n, i in joints))
    sites = [m.site(i).name for i in range(m.nsite) if m.site(i).name]
    add("\nSites (`state.site(name)`): " + ", ".join(f"`{n}`" for n in sites))
    add("\nEnvironment variables (`state.env[name]`), values after reset:\n\n```python")
    for k, v in sorted(s.env.items()):
        add(f"{k} = {_r(v) if isinstance(v, np.ndarray) else v}")
    add("```\n")
    add(f"`state.info` after reset: `{s.info}`\n")

    add("## Geometry of the bodies outside the robot (collision geoms)\n")
    add("| body | mass (kg) | geom | type | size | position in body |\n|---|---|---|---|---|---|")
    for i in range(1, m.nbody):
        n = m.body(i).name
        if not n or n in robot or n in targets:
            continue
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == i and (m.geom_contype[g] or m.geom_conaffinity[g])]
        for g in gs[:10]:
            add(f"| {n} | {m.body_mass[i]:.3f} | {m.geom(g).name or g} | {_GEOM.get(int(m.geom_type[g]), '?')} | "
                f"{_r(m.geom_size[g])} | {_r(m.geom_pos[g])} |")
        if len(gs) > 10:
            add(f"| {n} | | ... {len(gs) - 10} more | | | |")
    add("\nSizes follow MuJoCo conventions (half-extents for boxes; radius, half-length for cylinders and capsules).\n")

    add("## The student that will imitate the teacher\n")
    add("- Sees only: " + ", ".join(
        f"camera `{c}`" + (f" (crop {list(w)} of a {sp.render} px render)" if w else "") for c, w in sp.cams)
        + ", each as a 128 x 128 RGB image, and the robot's proprioception: for each arm part its 7 joint angles, "
        "flange pose and flange velocity; for each hand part its joint angles, joint velocities and last command. "
        "No object state, no memory of earlier steps.")
    add("- Outputs, for each arm part, the flange position change and rotation (rotation vector) to the target, and "
        "for each hand part the absolute joint targets; together they reproduce the teacher's action for the same "
        "state.")
    noise = []
    for p in sp.parts:
        if p.kind == "pose":
            noise.append(f"`{p.name}` position {p.noise[0]} m, rotation {p.noise[3]} rad")
        else:
            noise.append(f"`{p.name}` {p.noise[0]} rad per joint")
    add("- Execution noise, fixed for this task, for checking recoverability: added to the teacher's action in "
        "`./cgpl eval` (the \"noise\" column) and in `--noise` replays; standard deviation per step and dimension: "
        + "; ".join(noise) + ".")
    return "\n".join(L) + "\n"
