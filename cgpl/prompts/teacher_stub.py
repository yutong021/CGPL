"""Teacher. The contract is in AGENTS.md, the task and the robot's parts in TASK.md.

This stub holds every part where it is. Replace it.
"""

import numpy as np

# Tunable numbers go here as UPPER_CASE constants; `./cgpl eval --set NAME=value` overrides them.


def phase(state) -> str:
    """A short name for what the teacher is doing in this state. For reports only."""
    return "hold"


def act(state) -> dict:
    """{part: command}: 7 numbers (position, quaternion wxyz) for a pose part, n joint targets for a joints part."""
    out = {}
    for name in state.parts:
        p = state.part(name)
        out[name] = np.concatenate([p.pos, p.quat]) if p.kind == "pose" else np.array(p.q)
    return out
