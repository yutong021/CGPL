"""The coding agent's tools. Run from the workspace as `./cgpl <command>`.

    card             print the task card (also in TASK.md)
    eval             the teacher on the dev split, clean and with execution noise; --set overrides
                     parameters, --sweep compares several settings in one table; --takeover: the
                     teacher taking over the episodes the student fails
    trace            one episode as text: phase changes and any expressions of the state
    view             camera images at chosen steps of one episode
    probe            run one of your own scripts (it may use `cgpl.api`)
    student-report   the fixed report on the distilled student against its teacher

Episodes are named "<seed slot>/<index>" within the dev split, e.g. 1/17; reports list failed
episodes by that name, and `trace` / `view` replay them exactly. The tools only ever run the dev
split.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import runpy
import sys
import time
import traceback
from pathlib import Path

from cgpl import config
from cgpl.agent import workspace
from cgpl.core import protocol
from cgpl.core.rollout import Runner, configure, jobs
from cgpl.core.teacher import parse_overrides
from cgpl.report import fixed


def _runner(ws: Path, n_jobs: int) -> Runner:
    rt = workspace.runtime(ws)
    return Runner(min(rt["procs"], n_jobs), rt["nice"], rt["egl_device"], rt["device"])


def _teacher(ws: Path, b: dict, args) -> str:
    return str((ws / (getattr(args, "teacher", None) or b["teacher"])).resolve())


def _fmt(d: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in d.items()) or "(as written)"


def cmd_card(ws: Path, b: dict, args) -> None:
    print((ws / "TASK.md").read_text())


def cmd_eval(ws: Path, b: dict, args) -> None:
    base = parse_overrides(args.set)
    sweeps = [(k, [parse_overrides([f"{k}={v}"])[k] for v in vs.split(",")])
              for k, _, vs in (s.partition("=") for s in args.sweep or [])]
    settings = [{**base, **dict(zip([k for k, _ in sweeps], combo))}
                for combo in itertools.product(*[vs for _, vs in sweeps])]
    if args.takeover:
        return _eval_takeover(ws, b, args, settings)
    modes = [m for m, on in (("clean", not args.noise_only), ("noise", not args.clean_only)) if on]
    eps = protocol.episodes("dev", args.episodes)
    teacher = _teacher(ws, b, args)
    js, index = [], []
    for i, ov in enumerate(settings):
        for m in modes:
            new = jobs(b["bench"], b["task"], eps, teacher, overrides=ov, noise=m == "noise")
            index += [(i, m)] * len(new)
            js += new
    with _runner(ws, len(js)) as runner:
        records = runner.map(js)
    limit = config.method()["teacher"]["act_time_limit"]
    runs = {}
    for (i, m), r in zip(index, records):
        runs.setdefault((i, m), []).append(r)
    summ = {k: fixed.summarize(v, limit) for k, v in runs.items()}

    stamp = time.strftime("%m%d-%H%M%S")
    path = ws / "evals" / f"{stamp}.json"
    path.write_text(json.dumps([{"overrides": settings[i], "mode": m, "summary": summ[(i, m)],
                                 "episodes": fixed.strip(runs[(i, m)])} for (i, m) in runs], indent=1, default=str))
    if len(settings) == 1:
        print(fixed.render(f"Teacher on dev: {_fmt(settings[0])}", {f"teacher, {m}": summ[(0, m)] for m in modes}))
    else:
        head = ["setting"] + [f"{m}: mean (SD)" for m in modes] + [f"steps to success ({modes[0]})",
                                                                  f"failures end in ({modes[0]})"]
        rows = []
        for i, ov in enumerate(settings):
            first = summ[(i, modes[0])]
            rows.append([_fmt(ov)] + [f"{fixed._pct(summ[(i, m)]['sr']['mean'])} ({fixed._pct(summ[(i, m)]['sr']['sd'])})"
                                      for m in modes]
                        + [first["steps_success"], ", ".join(f"{p}: {n}" for p, n in first["failures_end_in"].items())])
        print(f"# Teacher on dev, {len(eps)} episodes per cell\n\n" + fixed._table(head, rows))
        bad = sum(s["teacher"]["exceptions"] + s["teacher"]["markov_violations"] for s in summ.values())
        if bad:
            print(f"\n{bad} teacher exceptions / memory violations in total; see the records.")
    print(f"\nrecords: {path.relative_to(ws)}")


def _eval_takeover(ws: Path, b: dict, args, settings: list[dict]) -> None:
    """The student alone on dev; on every episode it fails, the teacher takes over at each `--takeover` step."""
    from cgpl.core.rollout import task_spec

    st = b.get("student") or sys.exit("--takeover needs a student; none is bound to this workspace yet")
    steps = sorted({int(x) for x in args.takeover.split(",")})
    max_steps = task_spec(b["bench"], b["task"]).max_steps
    if steps[0] < 0 or steps[-1] >= max_steps:
        sys.exit(f"take-over steps must lie in [0, {max_steps})")
    eps, teacher = protocol.episodes("dev", args.episodes), _teacher(ws, b, args)
    drive = dict(driver="student", weights=st["weights"])
    with _runner(ws, len(eps)) as runner:
        student = runner.map(jobs(b["bench"], b["task"], eps, None, **drive))
        failed = [(e["ep"], e["seed"]) for e in student if not e["success"]]
        cells = [(i, t) for i in range(len(settings)) for t in steps]
        js = [j for i, t in cells for j in jobs(b["bench"], b["task"], failed, teacher, overrides=settings[i],
                                                 takeover_at=t, **drive)]
        records = runner.map(js) if js else []
    limit = config.method()["teacher"]["act_time_limit"]
    n = len(failed)
    runs = {c: records[k * n:(k + 1) * n] for k, c in enumerate(cells)}
    summ = {c: fixed.summarize(r, limit) for c, r in runs.items() if r}

    path = ws / "evals" / f"{time.strftime('%m%d-%H%M%S')}-takeover.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"student": st.get("name"), "teacher": teacher, "student_failed": [e for e, _ in failed],
                                "cells": [{"overrides": settings[i], "takeover_at": t, "summary": summ[(i, t)],
                                           "episodes": fixed.strip(runs[(i, t)])} for i, t in summ]},
                               indent=1, default=str))
    print(f"# Take-over on dev: student {st.get('name', '')} fails {n} of {len(eps)} episodes; on those, it drives "
          f"until the step below, then {Path(teacher).name} (step limit {max_steps})\n")
    if n:
        rows = [[_fmt(settings[i]), t, f"{sum(r['success'] for r in runs[(i, t)])}/{n}",
                 ", ".join(f"{p}: {k}" for p, k in summ[(i, t)]["failures_end_in"].items()) or "-"] for i, t in cells]
        print(fixed._table(["setting", "take-over at", "teacher finishes", "failures end in"], rows))
        print("\nThe student re-drives each failed episode up to the take-over step. Where replays are not exact "
              "(TASK.md says), it may not reach the state of the run it failed in.")
    print(f"\nrecords: {path.relative_to(ws)}")


def _one(ws: Path, b: dict, args, **extra) -> dict:
    ep, seed = protocol.parse_episode(args.ep)
    if not ep.startswith("dev/"):
        raise SystemExit("only dev episodes can be replayed")
    kw = dict(overrides=parse_overrides(args.set), noise=args.noise, **extra)
    teacher = _teacher(ws, b, args)
    if args.student:
        st = b.get("student") or sys.exit("no student is bound to this workspace yet")
        kw.update(driver="student", weights=st["weights"], takeover_at=args.takeover_at)
        teacher = args.teacher and teacher or st["teacher"]
    rt = workspace.runtime(ws)
    with Runner(1, 0, rt["egl_device"], rt["device"]) as runner:
        return runner.map(jobs(b["bench"], b["task"], [(ep, seed)], teacher, **kw))[0]


def cmd_trace(ws: Path, b: dict, args) -> None:
    r = _one(ws, b, args, trace={"every": args.every, "exprs": args.expr or []})
    print(fixed._table(["step", "phase", "driver"] + (args.expr or []), r["trace"]))
    print(f"\n{r['ep']}: {'success' if r['success'] else 'FAILED'} after {r['steps']} steps, ended in {r['end_phase']}")
    if r["error"]:
        print(r["error"])


def cmd_view(ws: Path, b: dict, args) -> None:
    import cv2
    import numpy as np

    from cgpl.core.rollout import task_spec

    cams = args.cams.split(",") if args.cams else [c for c, _ in task_spec(b["bench"], b["task"]).cams]
    steps = sorted(int(x) for x in args.steps.split(","))
    r = _one(ws, b, args, frames={"steps": steps, "cams": cams, "size": args.size}, max_steps=steps[-1] + 1)
    tag = args.ep.replace("/", "-") + ("-student" if args.student else "") + ("-noise" if args.noise else "")
    for t, shot in r["frames"].items():
        path = ws / "views" / f"{tag}-{t:04d}.png"
        cv2.imwrite(str(path), cv2.cvtColor(np.concatenate([shot[c] for c in cams], 1), cv2.COLOR_RGB2BGR))
        print(f"step {t}: {path.relative_to(ws)}  (left to right: {', '.join(cams)})")
    if len(r["frames"]) < len(steps):
        print(f"the episode ended at step {r['steps']}")


def cmd_probe(ws: Path, b: dict, args) -> None:
    sys.argv = [args.script] + args.args
    runpy.run_path(args.script, run_name="__main__")


def student_report(ws: Path, episodes: int = protocol.EPISODES) -> str:
    """Student, its teacher and teacher take-over, all on the dev split."""
    b = workspace.read(ws)
    st = b.get("student") or sys.exit("no student is bound to this workspace yet")
    cfg = config.method()
    eps = protocol.episodes("dev", episodes)
    common = (b["bench"], b["task"], eps, st["teacher"])
    js = jobs(*common, driver="student", weights=st["weights"]) + jobs(*common)
    with _runner(ws, len(js)) as runner:
        rec = runner.map(js)
        student, clean = rec[:len(eps)], rec[len(eps):]
        failed = [(e["ep"], e["seed"]) for e in student if not e["success"]][: cfg["report"]["takeover_max"]]
        from cgpl.core.rollout import task_spec

        at = int(cfg["report"]["takeover_at"] * task_spec(b["bench"], b["task"]).max_steps)
        take = runner.map(jobs(b["bench"], b["task"], failed, st["teacher"], driver="student", weights=st["weights"],
                               takeover_at=at)) if failed else []
    limit = cfg["teacher"]["act_time_limit"]
    runs = {"student": fixed.summarize(student, limit), "teacher": fixed.summarize(clean, limit)}
    notes = [f"Teacher: {Path(st['teacher']).name}, the version this student was distilled from. Phases and imitation "
             "error on student rows come from that teacher, asked on the states the student visited."]
    if take:
        runs["take-over"] = fixed.summarize(take, limit)
        notes.append(f"take-over: the first {len(take)} failed student episodes replayed; the student drives until "
                     f"step {at}, then the teacher. Its success rate is over those episodes only. A high value means "
                     "the teacher can still recover from where the student goes; a low one means the student reaches "
                     "states the teacher cannot recover from (or too late).")
    log = Path(st["weights"]).with_name("log.json")
    extra = fixed.distillation(json.loads(log.read_text())) if log.exists() else None
    text = fixed.render(f"Student report: {b['task']}", runs, notes, extra)
    (ws / "reports").mkdir(exist_ok=True)
    name = st.get("name", "student")
    (ws / "reports" / f"{name}.md").write_text(text)
    (ws / "reports" / f"{name}.json").write_text(json.dumps(
        {k: fixed.strip(v) for k, v in (("student", student), ("teacher", clean), ("takeover", take))},
        indent=1, default=str))
    return text


def cmd_student_report(ws: Path, b: dict, args) -> None:
    print(student_report(ws, args.episodes))


def main() -> None:
    ap = argparse.ArgumentParser(prog="cgpl", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("card", help="print the task card")

    p = sub.add_parser("eval", help="teacher success rate on the dev split")
    p.add_argument("--teacher", help="another teacher file (default: teacher.py)")
    p.add_argument("--set", action="append", metavar="NAME=VALUE", help="override a teacher parameter")
    p.add_argument("--sweep", action="append", metavar="NAME=V1,V2,...", help="compare values; several --sweep: grid")
    p.add_argument("--episodes", type=int, default=protocol.EPISODES, help="episodes per seed (default 50, 3 seeds)")
    p.add_argument("--clean-only", action="store_true")
    p.add_argument("--noise-only", action="store_true")
    p.add_argument("--takeover", metavar="STEP1,STEP2,...",
                   help="once a student exists: on the dev episodes it fails, the teacher takes over at these steps")

    for name, text in (("trace", "one episode as text"), ("view", "camera images of one episode")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--ep", required=True, metavar="SLOT/INDEX", help="dev episode, e.g. 1/17")
        p.add_argument("--teacher")
        p.add_argument("--set", action="append", metavar="NAME=VALUE")
        p.add_argument("--noise", action="store_true", help="teacher drives with execution noise")
        p.add_argument("--student", action="store_true", help="the student drives")
        p.add_argument("--takeover-at", type=int, help="with --student: the teacher takes over at this step")
        if name == "trace":
            p.add_argument("--every", type=int, default=50, help="also print every n-th step")
            p.add_argument("--expr", action="append", metavar="EXPR",
                           help="Python expression of the state `s`, e.g. \"s.body('peg').pos[2]\"")
        else:
            p.add_argument("--steps", required=True, help="comma-separated steps")
            p.add_argument("--cams", help="comma-separated camera names (default: the student's cameras)")
            p.add_argument("--size", type=int, default=480)

    p = sub.add_parser("probe", help="run your own script")
    p.add_argument("script")
    p.add_argument("args", nargs=argparse.REMAINDER)

    p = sub.add_parser("student-report", help="fixed report on the distilled student")
    p.add_argument("--episodes", type=int, default=protocol.EPISODES)

    args = ap.parse_args()
    ws = workspace.find()
    rt = workspace.runtime(ws)
    configure(rt["egl_device"], rt["device"])
    globals()[f"cmd_{args.cmd.replace('-', '_')}"](ws, workspace.read(ws), args)


def _isaac_here() -> bool:
    adapter = sys.modules.get("cgpl.benches.embodiedswe.adapter")
    return bool(adapter and adapter._P.get("app"))


if __name__ == "__main__":
    try:
        main()
        code = 0
    except SystemExit as e:
        code = e.code
    except BaseException:
        if not _isaac_here():
            raise
        traceback.print_exc()
        code = 1
    if _isaac_here():   # Kit 5.1 can hang in interpreter teardown, holding its GPU and many GB of RAM
        if code is not None and not isinstance(code, int):
            print(code, file=sys.stderr)
            code = 1
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code or 0)
    sys.exit(code)
