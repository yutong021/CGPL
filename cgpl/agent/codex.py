"""Codex as the coding agent, headless: `codex exec --json`.

One call is one agent session turn: the prompt goes in on stdin, the event stream is written to
`<log>.jsonl` as it arrives, and the final message to `<log>.md`. A later call can resume the same
session by id. Codex reads `AGENTS.md` from the working directory by itself.

The event schema is not relied on: the session id is taken from whichever event carries a
`thread_id` / `session_id`, and every `usage` record is kept as it came (whether they are per turn
or cumulative is left to whoever reads them).
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path


def _find(obj, keys: tuple[str, ...]):
    """First value stored under any of `keys`, anywhere in a nested event."""
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and obj[k]:
                return obj[k]
        obj = list(obj.values())
    if isinstance(obj, list):
        for v in obj:
            r = _find(v, keys)
            if r:
                return r
    return None


def session(log: Path) -> str | None:
    """The session a call on `log` started, for a call that never returned (the host died). Only
    top-level event fields count: ids quoted in tool output belong to other sessions."""
    events = log.with_suffix(".jsonl")
    if not events.exists():
        return None
    with events.open() as f:
        for line in f:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(ev, dict) and (ev.get("thread_id") or ev.get("session_id")):
                return ev.get("thread_id") or ev.get("session_id")
    return None


def run(workspace: Path, prompt: str, log: Path, model: str | None = None, effort: str | None = None,
        sandbox: str = "danger-full-access", resume: str | None = None, binary: str = "codex") -> dict:
    log.parent.mkdir(parents=True, exist_ok=True)
    events, last = log.with_suffix(".jsonl"), log.with_suffix(".md")
    cmd = [binary, "exec"] + (["resume", resume] if resume else [])
    cmd += ["--json", "--skip-git-repo-check", "-c", f'sandbox_mode="{sandbox}"', "-o", str(last)]
    cmd += (["-m", model] if model else []) + (["-c", f'model_reasoning_effort="{effort}"'] if effort else []) + ["-"]
    t0, session, usage = time.time(), resume, []   # usage: every usage record seen, uninterpreted
    with events.open("a") as f:
        proc = subprocess.Popen(cmd, cwd=workspace, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        proc.stdin.write(prompt)
        proc.stdin.close()
        for line in proc.stdout:
            f.write(line)
            f.flush()
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            session = session or _find(ev, ("thread_id", "session_id"))
            u = _find(ev, ("usage",))
            if isinstance(u, dict):
                usage.append(u)
        code = proc.wait()
    return {"agent": "codex", "model": model, "effort": effort, "command": cmd, "returncode": code, "session": session, "usage": usage,
            "seconds": round(time.time() - t0), "events": str(events),
            "last_message": last.read_text() if last.exists() else None}
