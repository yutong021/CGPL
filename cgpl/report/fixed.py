"""The fixed report: computed the same way for every task, from episode records alone.

One format for teacher and student rollouts, so the two can be read side by side:

    success rate      per seed, mean, standard deviation
    failures          the phase each failed episode ended in
    phases            per phase: episodes that entered it, steps spent in it, times entered
    imitation error   per phase, between the student's action and the teacher's (student only)
    takeover          failed student episodes replayed with the teacher taking over part-way
    teacher health    call time, exceptions, answers that changed for the same state
    distillation      per round: training loss and the collected episodes (not the select split)

Phases are the teacher's `phase(state)` evaluated on the states the driver actually visited, so a
student's row says where the teacher thinks the student is.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from cgpl.core import protocol

_ARRAYS = ("img", "prop", "priv", "label", "frames", "trace")


def strip(eps: list[dict]) -> list[dict]:
    return [{k: v for k, v in e.items() if k not in _ARRAYS} for e in eps]


def summarize(eps: list[dict], act_time_limit: float | None = None) -> dict:
    bad = [e for e in eps if not e["success"]]
    dwell, entries, visited, order = defaultdict(int), defaultdict(int), defaultdict(int), {}
    err: dict = defaultdict(lambda: defaultdict(float))
    for e in eps:
        seen = set()
        for i, (ph, n) in enumerate(e["phases"]):
            order.setdefault(ph, []).append(i)
            dwell[ph] += n
            entries[ph] += 1
            seen.add(ph)
        for ph in seen:
            visited[ph] += 1
        for ph, v in e["err"].items():
            for k, x in v.items():
                err[ph][k] += x
    names = sorted(order, key=lambda p: float(np.mean(order[p])))
    errors = [e for e in eps if e["error"]]
    timed = [e for e in eps if e["act_ms"]]
    out = {
        "sr": protocol.success_rate(eps),
        "failures_end_in": dict(Counter(e["end_phase"] for e in bad).most_common()),
        "failed": [e["ep"] for e in bad],
        "steps_success": round(float(np.mean([e["steps"] for e in eps if e["success"]])), 1) if len(bad) < len(eps) else None,
        "switches": round(float(np.mean([len(e["phases"]) - 1 for e in eps])), 1) if eps else None,
        "phases": {p: {"episodes": visited[p], "dwell": round(dwell[p] / visited[p], 1),
                       "entries": round(entries[p] / visited[p], 2)} for p in names},
        "err": {p: {"steps": int(err[p]["steps"]),
                    **{k: round(x / err[p]["steps"], 4) for k, x in err[p].items() if k != "steps"}}
                for p in names if p in err and err[p]["steps"] > 0},
        "teacher": {"act_ms_mean": round(float(np.mean([e["act_ms"][0] for e in timed])), 3) if timed else None,
                    "act_ms_slowest": max((e["act_ms"][1] for e in timed), default=None),
                    "markov_violations": int(sum(e["markov"] for e in eps)), "exceptions": len(errors),
                    "steps_raised": int(sum(e["raised"] for e in eps)),
                    "student_drove": any(e["driver"] == "student" for e in eps),
                    "first_exception": errors[0]["error"] if errors else None},
    }
    if act_time_limit is not None and timed:
        out["teacher"]["episodes_over_time_limit"] = sum(e["act_ms"][1] > 1e3 * act_time_limit for e in timed)
    return out


def _table(head: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def distillation(log: dict) -> str:
    """A distillation `log.json` as a report section, without the select split the best round was chosen on."""
    def ratio(d):
        return f"{d['successes']}/{d['episodes']}" if d["episodes"] else "-"

    def collected(r):
        if "collected" in r:
            return r["collected"], _pct(r["teacher_share"])
        t, s = r["teacher_driven"], r["student_driven"]   # logs from before per-step mixing
        ends = dict(t["failures_end_in"])
        for p, n in s["failures_end_in"].items():
            ends[p] = ends.get(p, 0) + n
        return ({"episodes": t["episodes"] + s["episodes"], "successes": t["successes"] + s["successes"],
                 "failures_end_in": ends}, f"{t['episodes']}/{t['episodes'] + s['episodes']} episodes")

    rows = []
    for r in log["rounds"]:
        c, share = collected(r)
        rows.append([r["round"], r["beta"], r["samples"], r["loss"]["bc"], ratio(c), share,
                     ", ".join(f"{p}: {n}" for p, n in c["failures_end_in"].items()) or "-"])
    cfg = log.get("cfg") or {}
    if cfg.get("slots"):
        how = (f"{cfg['slots']} episodes on training seeds run side by side across rounds; each round advances "
               f"them {cfg['round_steps']} steps (round 0: one episode length) and trains on the buffer. At every "
               "step the teacher's action is executed with probability beta and the student's otherwise. "
               "Collected successes count the episodes that ended in that round; the teacher's share is of every "
               "step taken in it. ")
    elif log["rounds"] and "teacher_driven" in log["rounds"][0]:
        how = ("Each round collects episodes on training seeds, each driven by the teacher with probability beta "
               "and by the student otherwise, then trains on the buffer. ")
    else:
        how = ("Each round collects episodes on training seeds; at every step the teacher's action is executed "
               "with probability beta and the student's otherwise (round 0: the teacher alone), then trains on "
               "the buffer. ")
    return "\n".join([
        "## Distillation", "",
        f"`best.pt` is from round {log['best']['round']} of {len(log['rounds'])} "
        f"({log.get('stopped', 'still running')}). " + how +
        "Training loss: mean squared error between the student's action and the teacher's label on buffer samples, "
        "each part's action divided by its scale, averaged over that round's gradient steps.", "",
        _table(["round", "beta", "buffer samples", "training loss", "collected successes",
                "teacher's share", "failures ended in"], rows), ""])


def render(title: str, runs: dict[str, dict], notes: list[str] | None = None, extra: str | None = None) -> str:
    """`runs`: {label: summarize(...)}; the first label is the subject, the others are references."""
    labels = list(runs)
    out = [f"# {title}", ""]
    out += ["## Success rate (3 seeds x 50 episodes unless stated)", "", _table(
        ["run", "episodes", "mean", "SD", "per seed", "steps to success", "phase switches / episode"],
        [[k, s["sr"]["episodes"], _pct(s["sr"]["mean"]), _pct(s["sr"]["sd"]),
          " ".join(_pct(x) for x in s["sr"]["per_seed"]), s["steps_success"], s["switches"]]
         for k, s in runs.items()]), ""]

    out += ["## Where failed episodes ended", "", _table(
        ["run", "failed", "end phase: episodes"],
        [[k, len(s["failed"]), ", ".join(f"{p}: {n}" for p, n in s["failures_end_in"].items()) or "-"]
         for k, s in runs.items()]), ""]

    phases: list[str] = []
    for s in runs.values():
        phases += [p for p in s["phases"] if p not in phases]
    out += ["## Phases: episodes entered / mean steps inside / mean times entered", "", _table(
        ["phase"] + labels,
        [[p] + [(lambda v: f"{v['episodes']} / {v['dwell']} / {v['entries']}" if v else "-")(s["phases"].get(p))
                for s in runs.values()] for p in phases]), ""]

    for k, s in runs.items():
        if s["err"]:
            cols = list(dict.fromkeys(c for v in s["err"].values() for c in v if c != "steps"))
            out += [f"## Imitation error per phase: {k}", "",
                    "Mean distance between the action the student executed and the teacher's action for the same "
                    "state, per part: pos_cm and rot_rad for a pose target, joint_rad (mean over joints) for joints.",
                    "", _table(["phase", "steps"] + cols,
                               [[p, v["steps"]] + [v.get(c, "-") for c in cols] for p, v in s["err"].items()]), ""]

    health = []
    for k, s in runs.items():
        t = s["teacher"]
        line = f"- {k}: act() {t['act_ms_mean']} ms mean, {t['act_ms_slowest']} ms slowest"
        if t.get("episodes_over_time_limit"):
            line += f"; {t['episodes_over_time_limit']} episodes had a call over the time limit"
        if t["markov_violations"]:
            line += f"; {t['markov_violations']} states got a different answer when asked again (the teacher keeps memory)"
        if t["exceptions"]:
            how = (" (the student kept driving; those steps have phase \"error\" and no label)" if t["student_drove"]
                   else " (each such episode ended there and counts as failed)")
            line += (f"; raised in {t['exceptions']} episodes, {t['steps_raised']} steps{how}, first:\n\n"
                     f"```\n{t['first_exception']}```")
        health.append(line)
    out += ["## Teacher health", ""] + health + [""]

    for k, s in runs.items():
        if s["failed"]:
            out += [f"Failed episodes, {k}: " + " ".join(s["failed"]), ""]
    if extra:
        out += [extra]
    if notes:
        out += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    return "\n".join(out)
