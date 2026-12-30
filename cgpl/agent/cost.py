"""API cost of the agent sessions, from the usage records kept in `agent/round<k>.json`.

Prices are USD per million tokens, `agent.prices` in cgpl/configs/default.yaml, keyed by model name.
The usage fields follow the OpenAI convention: `cached_input_tokens` is part of `input_tokens`
and billed at the cached rate,
`reasoning_output_tokens` is part of `output_tokens`. The cost is recomputed from the records with
the prices in the config at the time, so prices can be filled in after the runs.

Codex reports usage cumulatively over a session, including the turns before a resume. A round's own
usage is therefore its last record minus the last record of the previous round in the same session
(matched by session id); a round in a new session starts from zero.

    python -m cgpl.agent.cost runs/                          # every run below runs/
    python -m cgpl.agent.cost runs/dexjoco/hammer_nail/run0
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")


def tokens(record: dict | None) -> dict:
    return {k: int((record or {}).get(k) or 0) for k in FIELDS}


def usd(tok: dict, price: dict | None) -> float | None:
    if not price:
        return None
    fresh = tok["input_tokens"] - tok["cached_input_tokens"]
    return round((fresh * price["input"] + tok["cached_input_tokens"] * price["cached_input"]
                  + tok["output_tokens"] * price["output"]) / 1e6, 4)


def run_cost(run: Path, prices: dict) -> dict:
    """Per agent round and in total. `usd` is None when a round's model has no price."""
    rounds, seen = [], {}   # seen: session id -> cumulative usage at the end of its latest round
    for p in sorted(Path(run).glob("agent/round*.json"), key=lambda p: int(re.sub(r"\D", "", p.stem))):
        rec = json.loads(p.read_text())
        model, session, usage = rec.get("model"), rec.get("session"), rec.get("usage") or []
        before = seen.get(session, tokens(None))
        now = tokens(usage[-1]) if usage else before
        if session:
            seen[session] = now
        tok = {k: now[k] - before[k] for k in FIELDS}
        rounds.append({"round": p.stem, "model": model, "effort": rec.get("effort"), "session": session,
                       **tok,
                       "usd": usd(tok, prices.get(model)), "seconds": rec.get("seconds")})
    total = {k: sum(r[k] for r in rounds) for k in FIELDS}
    costs = [r["usd"] for r in rounds]
    total["usd"] = round(sum(costs), 4) if rounds and None not in costs else None
    missing = sorted({r["model"] for r in rounds if r["usd"] is None}, key=lambda model: model or "")
    return {"rounds": rounds, "total": total, "unpriced_models": missing}


def main() -> None:
    from cgpl import config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="run directories, or directories to search for runs")
    args = ap.parse_args()
    prices = config.method()["agent"].get("prices") or {}
    runs = sorted({p.parent.parent for root in args.paths for p in Path(root).glob("**/agent/round*.json")})
    if not runs:
        raise SystemExit("no agent records found")
    def row(run: str, rnd: str, model: str | None, effort: str | None, t: dict) -> str:
        cells = [run, rnd, model if model is not None else "-", effort if effort is not None else "-"]
        cells += [f"{t[k]:,}" for k in ("input_tokens", "cached_input_tokens", "output_tokens")]
        return "| " + " | ".join(cells + ["-" if t["usd"] is None else f"{t['usd']:.2f}"]) + " |"

    head = ["run", "round", "model", "effort", "input", "cached input", "output", "USD"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    grand, costs, missing = {k: 0 for k in FIELDS}, [], set()
    for run in runs:
        c = run_cost(run, prices)
        for r in c["rounds"]:
            lines.append(row(str(run), r["round"], r["model"], r["effort"], r))
        lines.append(row(str(run), "**total**", "", "", c["total"]))
        for k in FIELDS:
            grand[k] += c["total"][k]
        costs.append(c["total"]["usd"])
        missing |= set(c["unpriced_models"])
    if len(runs) > 1:
        lines.append(row("**all runs**", "", "", "", {**grand, "usd": None if None in costs else sum(costs)}))
    print("\n".join(lines))
    if missing:
        print("\nno price in agent.prices (cgpl/configs/default.yaml) for: "
              + ", ".join(model or "<unset>" for model in missing))


if __name__ == "__main__":
    main()
