"""Settings: `cgpl/configs/default.yaml` (method) and `cgpl/configs/<bench>.yaml` (per-task facts).

`CGPL_TASK_OVERRIDES` (JSON, optional) is merged into every task entry, in this process and its
workers; for debugging only, e.g. '{"cams": [], "room": false}' to simulate physics on a machine
without RTX rendering.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import yaml

PACKAGE = Path(__file__).resolve().parent
PROMPTS = PACKAGE / "prompts"
# An editable install can locate its checkout. A wheel uses the working directory
# or an explicit checkout for external simulator sources and run outputs.
_checkout = PACKAGE.parent
_default_root = _checkout if (_checkout / ".gitmodules").is_file() else Path.cwd()
ROOT = Path(os.environ.get("CGPL_ROOT") or _default_root).expanduser().resolve()


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def method(overrides: dict | None = None) -> dict:
    return _merge(yaml.safe_load((PACKAGE / "configs" / "default.yaml").read_text()), overrides or {})


def task(bench: str, name: str) -> dict:
    cfg = yaml.safe_load((PACKAGE / "configs" / f"{bench}.yaml").read_text())
    out = _merge(cfg["defaults"], (cfg.get("tasks") or {}).get(name) or {})
    return _merge(out, json.loads(os.environ.get("CGPL_TASK_OVERRIDES") or "{}"))
