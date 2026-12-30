"""One task, end to end.

    0  workspace: task card, standing instructions, tools
    1  agent writes teacher v0                      (stops by itself; no budget yet)
    2  distil v0 into student v0                    (cgpl.opd.train)
    3  fixed student report on the dev split        (cgpl.report)
    4  agent refines the teacher -> v1              (same session, resumed)
    5  distil v1 into student v1
    6  every student on the test split, 3 seeds x 50 episodes -> summary.json

Steps 3-5 repeat up to `refine.rounds` times (v1 ... v<rounds>), and end early once a student
succeeds in every `select` or every `test` episode: there is nothing left to improve, and no later
student could be picked over it. `summary.json`
names the version with the most `select` successes (the earliest on a tie). Each step leaves a
file and is skipped when that file exists, so an interrupted run continues where it stopped, and
a finished run given more rounds continues from its last student; an interrupted agent turn
resumes its own session, told that the host restarted.

    python -m cgpl.loop --bench dexjoco --task hammer_nail
    python -m cgpl.loop --bench dexjoco --task hammer_nail --teacher my_teacher.py --rounds 0

    runs/<bench>/<task>/<name>/
        workspace/           the agent's directory
        agent/               session logs
        teachers/v<k>.py     the teacher as it was when the agent stopped; v<k>.eval.json on dev
        students/v<k>/       best.pt, log.json, test.json
        summary.json
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from cgpl import config
from cgpl.agent import codex, cost, workspace
from cgpl.benches.base import load
from cgpl.config import PROMPTS, ROOT
from cgpl.core import protocol
from cgpl.core.rollout import Runner, configure, jobs
from cgpl.opd import train
from cgpl.report import fixed
from cgpl.tools.cli import student_report

AGENTS = {"codex": codex}
RESUME = ("Continue the interrupted experiment in this same workspace. The host restarted and the old tool "
          "processes no longer exist. Keep the existing teacher.py, notes and evaluations and continue from your "
          "saved work instead of rewriting the teacher. The protocol is unchanged.\n\n")


def _json(path: Path, value=None):
    if value is None:
        return json.loads(path.read_text()) if path.exists() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, default=str))
    return value


def run_task(bench: str, task: str, run: Path, cfg: dict, teacher: str | None = None, log=print) -> dict:
    run = Path(run).resolve()
    ws, rt, acfg = run / "workspace", cfg["runtime"], cfg["agent"]
    configure(rt["egl_device"])
    instruction, n = load(bench).instruction(task), cfg["protocol"]["episodes"]

    def agent_turn(k: int, prompt: str) -> None:
        """The agent works in the workspace until it stops; then teacher.py is frozen as v<k>."""
        snap = run / "teachers" / f"v{k}.py"
        if snap.exists():
            return
        done = _json(run / "agent" / f"round{k}.json")
        if not (teacher and k == 0) and not (done and done["returncode"] == 0):
            runner.release()   # the agent's tools start their own simulators
            agent, base = AGENTS[acfg["name"]], run / "agent" / f"round{k}"
            resume = (done and done["session"]) or agent.session(base)   # this turn was interrupted
            if resume:
                prompt = RESUME + prompt
            elif k:
                resume = _json(run / "agent" / f"round{k - 1}.json")["session"]
            log(f"[{task}] agent: teacher v{k}" + (f" (resuming {resume})" if resume else ""))
            res = agent.run(ws, prompt, base, model=acfg["model"], effort=acfg["effort"], sandbox=acfg["sandbox"],
                            resume=resume)
            _json(run / "agent" / f"round{k}.json", res)
            if res["returncode"] != 0:
                raise RuntimeError(f"agent exited with {res['returncode']}; see {res['events']}")
        snap.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ws / "teacher.py", snap)

    with Runner(rt["procs"], rt["nice"], rt["egl_device"], rt["device"], quiet=True) as runner:
        if not (ws / workspace.BINDING).exists():
            workspace.create(ws, bench, task, runner.card(bench, task), {k: rt[k] for k in ("procs", "nice", "egl_device", "device")})
        if teacher and not (run / "teachers" / "v0.py").exists():
            shutil.copy(teacher, ws / "teacher.py")

        def teacher_eval(k: int) -> dict:
            path = run / "teachers" / f"v{k}.eval.json"
            if not path.exists():
                eps, snap = protocol.episodes("dev", n), run / "teachers" / f"v{k}.py"
                limit = cfg["teacher"]["act_time_limit"]
                _json(path, {m: fixed.summarize(runner.map(jobs(bench, task, eps, snap, noise=m == "noise")), limit)
                             for m in ("clean", "noise")})
            return _json(path)

        def student(k: int) -> Path:
            out, snap = run / "students" / f"v{k}", run / "teachers" / f"v{k}.py"
            if not (out / "log.json").exists() or "stopped" not in _json(out / "log.json"):
                train.distill(bench, task, str(snap), out, runner, cfg["opd"], rt["device"], log, n)
            if not (out / "test.json").exists():
                _json(out / "test.json", train.evaluate(runner, bench, task, out / "best.pt", "test", n))
            return out

        r = cfg["refine"]["rounds"]
        after = ("That student is the result; there is no refinement." if r == 0 else
                 "You will get a report on that student to refine the teacher "
                 + ("once." if r == 1 else f"up to {r} times, each followed by a new student."))
        agent_turn(0, (PROMPTS / "round0.md").read_text().format(task=task, instruction=instruction,
                                                                          after=after))
        for k in range(cfg["refine"]["rounds"] + 1):
            ev = teacher_eval(k)
            log(f"[{task}] teacher v{k} on dev: clean {ev['clean']['sr']['mean']} noise {ev['noise']['sr']['mean']}")
            out = student(k)
            t, sel = _json(out / "test.json"), _json(out / "log.json")["best"]["select"]
            if sel["successes"] == sel["episodes"] or t["successes"] == t["episodes"]:
                log(f"[{task}] student v{k} succeeds in every "
                    f"{'select' if sel['successes'] == sel['episodes'] else 'test'} episode: no further refinement")
                break
            if k == cfg["refine"]["rounds"]:
                break
            name = f"student_v{k}"
            workspace.update(ws, student={"name": name, "weights": str(out / "best.pt"),
                                          "teacher": str(run / "teachers" / f"v{k}.py")})
            if not (ws / "reports" / f"{name}.md").exists():
                runner.release()
                student_report(ws, n)
            shutil.copy(run / "teachers" / f"v{k}.py", ws / f"teacher_v{k}.py")
            agent_turn(k + 1, (PROMPTS / "refine.md").read_text().format(
                task=task, instruction=instruction, name=name, teacher_snapshot=f"teacher_v{k}.py",
                report=(ws / "reports" / f"{name}.md").read_text()))

    summary = {"bench": bench, "task": task, "instruction": instruction, "versions": []}
    for k in range(cfg["refine"]["rounds"] + 1):
        if not (run / "students" / f"v{k}" / "test.json").exists():
            break
        d, ev = _json(run / "students" / f"v{k}" / "log.json"), _json(run / "teachers" / f"v{k}.eval.json")
        t = _json(run / "students" / f"v{k}" / "test.json")
        summary["versions"].append({
            "version": k, "teacher_dev": {m: ev[m]["sr"] for m in ev},
            "distill": {"rounds": len(d["rounds"]), "stopped": d["stopped"], "best_round": d["best"]["round"],
                        "select": d["best"]["select"]},
            "student_test": t, "agent": _json(run / "agent" / f"round{k}.json")})
        log(f"[{task}] student v{k} on test: mean {t['mean']} sd {t['sd']} per seed {t['per_seed']}")
    pick = max(summary["versions"], key=lambda v: (v["distill"]["select"]["successes"], -v["version"]))
    summary["selected"] = {"version": pick["version"], "by": "most select successes, the earliest on a tie",
                           "student_test": pick["student_test"]}
    log(f"[{task}] selected student v{pick['version']} (select {pick['distill']['select']['successes']}/"
        f"{pick['distill']['select']['episodes']}): test mean {pick['student_test']['mean']}")
    summary["agent_cost"] = cost.run_cost(run, acfg.get("prices") or {})
    for c in summary["agent_cost"]["rounds"] + [{"round": "total", **summary["agent_cost"]["total"]}]:
        who = f" ({c['model']}, effort {c['effort']})" if "model" in c else ""
        log(f"[{task}] agent {c['round']}{who}: input {c['input_tokens']:,} (cached {c['cached_input_tokens']:,}) output "
            f"{c['output_tokens']:,} | USD {c['usd'] if c['usd'] is not None else 'no price set'}")
    return _json(run / "summary.json", summary)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="dexjoco")
    ap.add_argument("--task", required=True)
    ap.add_argument("--name", default="run0", help="run name under runs/<bench>/<task>/")
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--teacher", help="use this file as teacher v0 instead of asking the agent")
    ap.add_argument("--rounds", type=int, help="refinement rounds (default: cgpl/configs/default.yaml)")
    ap.add_argument("--model", help="agent model")
    ap.add_argument("--effort", help="agent reasoning effort")
    ap.add_argument("--procs", type=int)
    ap.add_argument("--device")
    ap.add_argument("--egl-device", type=int)
    args = ap.parse_args()
    over = {"runtime": {k: v for k, v in (("procs", args.procs), ("device", args.device),
                                          ("egl_device", args.egl_device)) if v is not None}}
    if args.rounds is not None:
        over["refine"] = {"rounds": args.rounds}
    over["agent"] = {k: v for k, v in (("model", args.model), ("effort", args.effort)) if v}
    run_task(args.bench, args.task, Path(args.runs) / args.bench / args.task / args.name, config.method(over),
             args.teacher)


if __name__ == "__main__":
    main()
