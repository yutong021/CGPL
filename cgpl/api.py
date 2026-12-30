"""For the agent's probe scripts (`./cgpl probe probes/x.py`).

A probe is an experiment, so unlike the teacher it may hold the environment and intervene on it:

    from cgpl import api

    env = api.make_env()                 # env.reset(seed), env.state(), env.step(action), env.success
                                         # env.raw is the benchmark's own environment (model, data)
    teacher = api.load_teacher(GAIN=2)   # teacher.act(state), teacher.phase(state)
    seed = api.episode_seed("1/17")      # the seed of a dev episode
    records = api.rollout(["1/17", "0/3"], noise=True)      # episode records, as in the reports
    records = api.rollout(50, student=True, takeover_at=300, teacher="teacher.py")
                                         # the student drives each episode, teacher.py from step 300
    policy = api.load_student()          # policy(env) -> action, the distilled student
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cgpl.agent import workspace
from cgpl.core import protocol
from cgpl.core.rollout import Runner, jobs, task_codec, task_env, task_spec
from cgpl.core.teacher import Teacher


def _binding():
    ws = workspace.find()
    return ws, workspace.read(ws)


def make_env():
    _, b = _binding()
    return task_env(b["bench"], b["task"])[0]


def codec():
    _, b = _binding()
    return task_codec(b["bench"], b["task"])


def load_teacher(path: str | None = None, **overrides) -> Teacher:
    ws, b = _binding()
    parts = task_spec(b["bench"], b["task"]).parts
    return Teacher(ws / (path or b["teacher"]), overrides, {p.name: p.cmd_dim for p in parts})


def episode_seed(ep: str) -> int:
    return protocol.parse_episode(ep)[1]


def rollout(eps, noise: bool = False, student: bool = False, takeover_at: int | None = None, teacher: str | None = None,
            procs: int | None = None, **overrides) -> list[dict]:
    """`eps`: dev episode names, or an int n for the first n episodes of each dev seed."""
    ws, b = _binding()
    todo = protocol.episodes("dev", eps) if isinstance(eps, int) else [protocol.parse_episode(e) for e in eps]
    kw = dict(overrides=overrides, noise=noise)
    path = str(Path(ws / (teacher or b["teacher"])).resolve())
    if student:
        kw.update(driver="student", weights=b["student"]["weights"], takeover_at=takeover_at)
        path = path if teacher else b["student"]["teacher"]
    rt = workspace.runtime(ws)
    with Runner(min(procs or rt["procs"], len(todo)), rt["nice"], rt["egl_device"], rt["device"]) as runner:
        return runner.map(jobs(b["bench"], b["task"], todo, path, **kw))


def load_student():
    """policy(env) -> {part: command}: the student's action for the environment's current state."""
    import torch

    from cgpl.core.rollout import _student

    _, b = _binding()
    c = task_codec(b["bench"], b["task"])
    net = _student(b["student"]["weights"], c, len(task_spec(b["bench"], b["task"]).cams))

    def policy(env):
        s = env.state()
        with torch.no_grad():
            out = net(torch.from_numpy(env.images())[None], torch.from_numpy(c.prop(s))[None])[0].numpy()
        return c.action(s, out.astype(np.float64) * c.scale)

    return policy
