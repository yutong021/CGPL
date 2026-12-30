"""What a benchmark adapter provides. Everything outside `cgpl.benches` talks to a benchmark
through `TaskEnv` (one environment) or `VecEnv` (a batch of them).

`cgpl/benches/<bench>/adapter.py` provides

    tasks() -> list[str]
    instruction(task) -> str        the benchmark's language instruction, verbatim unless the bench's
                                    config overrides it for a task
    make(task, cfg) -> TaskEnv      cfg: the task's merged entry of cgpl/configs/<bench>.yaml
    card(env) -> str                the task card, facts only

and optionally

    spec(task, cfg) -> TaskSpec     without starting the simulator (otherwise `make(...).spec`)
    make_vec(task, cfg, n) -> VecEnv   n environments in one process (GPU simulators; at most
                                    cfg["envs"]). With it, episodes run in a dedicated worker process
                                    that holds the batch, and the simulator is never started in the
                                    calling process.
    fresh_episodes(task) -> bool    with make_vec: a slot can run only one episode in the lifetime of
                                    its batch (state that a reset does not restore); Runner then runs
                                    larger calls in waves of at most cfg["envs"], each on a new batch
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass
class TaskSpec:
    bench: str
    task: str
    instruction: str                 # the benchmark's language instruction (see `instruction` above)
    parts: tuple                     # the robot as cgpl.core.parts (Pose / Joints), in action order,
                                     # each with its execution noise
    max_steps: int
    control_dt: float
    cams: tuple                      # ((camera name, (row, col, side) crop of the render or None), ...)
    render: int                      # side of the square render the crops are taken from
    objects: tuple[str, ...]         # bodies whose poses the student's auxiliary head regresses


class TaskEnv:
    """One environment instance. `raw` is the benchmark's own env, for probes only."""

    spec: TaskSpec
    raw: object

    def reset(self, seed: int) -> None:
        raise NotImplementedError

    def state(self):
        """A `cgpl.core.state.State`, with every part's fields as `cgpl.core.parts` requires."""
        raise NotImplementedError

    def step(self, action: dict) -> bool:
        """Apply {part: command}; return True when the episode is over."""
        raise NotImplementedError

    @property
    def success(self) -> bool:
        raise NotImplementedError

    def images(self):
        """The student's cameras: uint8 (n_cams, 3, 128, 128)."""
        raise NotImplementedError

    def frame(self, camera: str, size: int = 480):
        """One camera at full size, uint8 (size, size, 3), for `cgpl view`."""
        raise NotImplementedError


class VecEnv:
    """`n` environments stepped together; slot `i` runs one episode at a time. `device` is where
    the student runs next to it."""

    spec: TaskSpec
    raw: object
    n: int
    device: str

    def reset(self, i: int, seed: int) -> None:
        raise NotImplementedError

    def state(self, i: int):
        raise NotImplementedError

    def images(self, ids: list[int]):
        """uint8 (len(ids), n_cams, 3, 128, 128)."""
        raise NotImplementedError

    def frame(self, i: int, camera: str, size: int = 480):
        raise NotImplementedError

    def step(self, actions: dict, render: bool = False) -> dict:
        """{slot: {part: command}} -> {slot: episode over}. Slots without an action hold still.
        `render`: images will be asked for after this step."""
        raise NotImplementedError

    def success(self, i: int) -> bool:
        raise NotImplementedError


class Single(VecEnv):
    """A `TaskEnv` as a batch of one."""

    n, device = 1, "cpu"

    def __init__(self, env: TaskEnv):
        self.env, self.spec, self.raw = env, env.spec, env.raw

    def reset(self, i, seed):
        self.env.reset(seed)

    def state(self, i):
        return self.env.state()

    def images(self, ids):
        return self.env.images()[None]

    def frame(self, i, camera, size=480):
        return self.env.frame(camera, size)

    def step(self, actions, render=False):
        return {0: self.env.step(actions[0])} if actions else {}

    def success(self, i):
        return self.env.success


class Multi(VecEnv):
    """`TaskEnv`s of a bench without batched environments, as one batch stepped one after another."""

    device = "cpu"

    def __init__(self, envs: list[TaskEnv]):
        self.envs, self.n, self.spec, self.raw = envs, len(envs), envs[0].spec, envs[0].raw

    def reset(self, i, seed):
        self.envs[i].reset(seed)

    def state(self, i):
        return self.envs[i].state()

    def images(self, ids):
        import numpy as np

        return np.stack([self.envs[i].images() for i in ids])

    def frame(self, i, camera, size=480):
        return self.envs[i].frame(camera, size)

    def step(self, actions, render=False):
        return {i: self.envs[i].step(a) for i, a in actions.items()}

    def success(self, i):
        return self.envs[i].success


class Slot(TaskEnv):
    """Slot `i` of a `VecEnv` as a `TaskEnv`; the other slots hold still."""

    def __init__(self, venv: VecEnv, i: int = 0):
        self.venv, self.i, self.spec, self.raw = venv, i, venv.spec, venv.raw

    def reset(self, seed):
        self.venv.reset(self.i, seed)

    def state(self):
        return self.venv.state(self.i)

    def step(self, action):
        return self.venv.step({self.i: action})[self.i]

    @property
    def success(self):
        return self.venv.success(self.i)

    def images(self):
        return self.venv.images([self.i])[0]

    def frame(self, camera, size=480):
        return self.venv.frame(self.i, camera, size)


def load(bench: str):
    return importlib.import_module(f"cgpl.benches.{bench}.adapter")


def batched(bench: str) -> bool:
    return hasattr(load(bench), "make_vec")
