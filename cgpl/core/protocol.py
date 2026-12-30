"""Evaluation protocol.

Every evaluation is 3 seeds x 50 episodes = 150 episodes, the DexJoCo protocol: a policy is
trained once and evaluated under three seeds; the result is the mean and standard deviation of
the three success rates. Splits differ only in their seeds:

    dev     what the coding agent sees (teacher tuning, student reports)
    select  framework only: picks the checkpoint during distillation
    test    framework only: the reported number

The benchmark's reference evaluation seeds numpy once and runs 50 episodes off that one stream.
Here each episode gets its own seed, derived from (split seed, episode index), so episodes can
run in parallel and be replayed one at a time. The distribution of initial states is the same;
the individual draws are not.
"""

from __future__ import annotations

import numpy as np

SPLITS = {"test": (0, 1, 2), "select": (100, 101, 102), "dev": (200, 201, 202)}
EPISODES = 50


def episode_seed(seed: int, index: int) -> int:
    return int(np.random.SeedSequence([int(seed), int(index)]).generate_state(1)[0])


def episodes(split: str, n: int = EPISODES) -> list[tuple[str, int]]:
    """[(episode id, episode seed)]; the id is "<split>/<seed slot>/<index>"."""
    return [(f"{split}/{k}/{i}", episode_seed(s, i)) for k, s in enumerate(SPLITS[split]) for i in range(n)]


def parse_episode(ep: str, default_split: str = "dev") -> tuple[str, int]:
    """"1/17" or "dev/1/17" -> (id, episode seed)."""
    parts = ep.split("/")
    split, k, i = (default_split, *parts) if len(parts) == 2 else parts
    return f"{split}/{int(k)}/{int(i)}", episode_seed(SPLITS[split][int(k)], int(i))


def collect_seed(run_seed: int, rnd: int, index: int) -> int:
    """Seeds of distillation data; a stream of its own, disjoint from every split."""
    return int(np.random.SeedSequence([7919, int(run_seed), int(rnd), int(index)]).generate_state(1)[0])


def success_rate(records: list[dict]) -> dict:
    """Per-seed success rates, their mean and sample standard deviation (n - 1)."""
    by_seed: dict[str, list[bool]] = {}
    for r in records:
        by_seed.setdefault(r["ep"].rsplit("/", 1)[0], []).append(bool(r["success"]))
    rates = [float(np.mean(v)) for _, v in sorted(by_seed.items())]
    return {"episodes": len(records), "successes": int(sum(r["success"] for r in records)),
            "per_seed": [round(x, 4) for x in rates], "mean": round(float(np.mean(rates)), 4) if rates else None,
            "sd": round(float(np.std(rates, ddof=1)), 4) if len(rates) > 1 else None}
