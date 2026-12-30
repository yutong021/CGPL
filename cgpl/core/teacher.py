"""The teacher contract.

`teacher.py` defines

    def act(state) -> action       required
    def phase(state) -> str        optional; a label for reports, never used for control

and keeps its tunable numbers as module-level UPPER_CASE constants, which the tools can override
(`cgpl eval --set NAME=value`).

`state` is a `cgpl.core.state.State`. `action` is `{part: command}` with one entry for every part
of the robot (`state.parts`); the command format of each kind of part is in `cgpl.core.parts`.

The teacher must be a function of the state it is given: no memory between calls, no simulator
handle. Distillation relies on it, because the teacher labels states the student reached, with no
history of its own. `Teacher.markov_violations` re-asks stored states out of order and counts
answers that changed.
"""

from __future__ import annotations

import ast
import importlib.util
import itertools
import time
from pathlib import Path

import numpy as np

_COUNT = itertools.count()


def parse_overrides(items) -> dict:
    """["NAME=value", ...] -> {NAME: value}; values are Python literals."""
    out = {}
    for item in items or ():
        k, _, v = item.partition("=")
        try:
            out[k.strip()] = ast.literal_eval(v.strip())
        except (ValueError, SyntaxError):
            out[k.strip()] = v.strip()
    return out


class Teacher:
    def __init__(self, path: str | Path, overrides: dict | None = None, parts: dict[str, int] | None = None):
        """`parts`: {part name: command length}."""
        self.path, self.parts = Path(path), dict(parts or {})
        spec = importlib.util.spec_from_file_location(f"cgpl_teacher_{next(_COUNT)}", self.path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        if not callable(getattr(self.module, "act", None)):
            raise TypeError(f"{self.path} must define act(state)")
        for k, v in (overrides or {}).items():
            if not hasattr(self.module, k):
                raise KeyError(f"{self.path} has no parameter {k}")
            setattr(self.module, k, v)
        self._phase = getattr(self.module, "phase", None)
        self.calls, self.seconds, self.slowest = 0, 0.0, 0.0

    def params(self) -> dict:
        return {k: v for k, v in vars(self.module).items()
                if k.isupper() and isinstance(v, (bool, int, float, str, tuple, list))}

    def _act(self, state) -> dict:
        a = self.module.act(state)
        if not isinstance(a, dict) or set(a) != set(self.parts):
            got = sorted(a) if isinstance(a, dict) else type(a).__name__
            raise ValueError(f"act() must return a dict with one entry per part {sorted(self.parts)}; got {got}")
        out = {k: np.asarray(a[k], dtype=np.float64) for k in self.parts}
        for k, v in out.items():
            if v.shape != (self.parts[k],) or not np.all(np.isfinite(v)):
                raise ValueError(f"act() returned a bad command for part {k!r}: shape {v.shape}, finite "
                                 f"{bool(np.all(np.isfinite(v)))}; expected {self.parts[k]} finite numbers")
        return out

    def act(self, state) -> dict:
        t = time.perf_counter()
        out = self._act(state)
        dt = time.perf_counter() - t
        self.calls, self.seconds, self.slowest = self.calls + 1, self.seconds + dt, max(self.slowest, dt)
        return out

    def phase(self, state) -> str:
        return str(self._phase(state)) if self._phase else "-"

    def markov_violations(self, samples: list) -> int:
        """`samples`: [(state, action)] from one episode. Asked again in reverse order, how many differ."""
        bad = 0
        for s, a in reversed(samples):
            try:
                b = self._act(s)
            except Exception:
                bad += 1
                continue
            bad += any(not np.allclose(a[k], b[k], atol=1e-9) for k in self.parts)
        return bad
