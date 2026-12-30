"""DAgger-style on-policy distillation of a teacher program into the RGB student.

At every collected step the teacher's action is executed with probability beta_r (without execution
noise: the student's own steps are what leave the teacher's path) and the newest student's
otherwise; the teacher labels every state with its action. Data goes to a FIFO buffer and the same
network keeps training. Collection is one of

    episodes   round r runs `episodes` whole episodes; round 0 is the teacher alone
    slots      `slots` episodes run side by side across rounds: each round advances every slot
               `round_steps` control steps, and a slot whose episode ends starts the next one at
               once, on a seed of its own. Episodes carried over mix at the new round's beta. Round 0
               runs one episode length (`max_steps`) at beta 1

(`slots` set: the second; a bench's config can set it under `opd`, as EmbodiedSWE does.) With
`overlap`, from round 1 on a round's collection runs while the network trains on the data up to the
previous round; the student that collects is the same as without it.

    beta_r   1 at round 0, linear to beta_min at round `beta_rounds`, constant after
    lr_r     cosine from lr to lr_min over `max_rounds`
    select   after round 0, every `select_every`-th round and the last, the student alone, with no
             teacher loaded, runs the `select` split (3 seeds x 50 episodes). With `slots` or
             `select_background`, on simulators of its own, in the background while collection and
             training go on; the next select waits for it, so which checkpoint wins does not depend
             on timing.
             `best.pt` is replaced only by strictly more successes than ever before
    stop     at `max_rounds`, as soon as a select is 100%, or once `patience` rounds have passed
             since the best select (counted from round `beta_rounds` on), but not before round
             `min_rounds`. In the background, a stop takes effect when that select's result
             arrives; rounds trained meanwhile are not used

`last.pt` is the current network (student steps run it) and is deleted when distillation ends;
`best.pt` is the result. An interrupted distillation starts over. Nothing here touches the `test`
split; see `evaluate`.

    python -m cgpl.opd.train --bench dexjoco --task hammer_nail --teacher teacher.py --out runs/x
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import queue
import shutil
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cgpl import config
from cgpl.core import protocol
from cgpl.core.rollout import Collector, Runner, jobs, task_codec, task_spec
from cgpl.opd.buffer import Buffer


def beta(r: int, cfg: dict) -> float:
    return 1.0 - (1.0 - cfg["beta_min"]) * min(r, cfg["beta_rounds"]) / cfg["beta_rounds"]


def learning_rate(r: int, cfg: dict) -> float:
    return cfg["lr_min"] + 0.5 * (cfg["lr"] - cfg["lr_min"]) * (1 + math.cos(math.pi * r / cfg["max_rounds"]))


def _brief(eps: list[dict]) -> dict:
    bad = [e for e in eps if not e["success"]]
    return {"episodes": len(eps), "successes": len(eps) - len(bad),
            "failures_end_in": dict(Counter(e["end_phase"] for e in bad)),
            "teacher_raised": sum(e["raised"] > 0 for e in eps)}


def evaluate(runner: Runner, bench: str, task: str, weights: str, split: str, n: int = protocol.EPISODES) -> dict:
    """The student alone on one split, 3 seeds x `n` episodes; no teacher is loaded."""
    t0 = time.time()
    eps = runner.map(jobs(bench, task, protocol.episodes(split, n), None, weights=str(weights), driver="student"))
    return {"split": split, **protocol.success_rate(eps), "steps_mean": round(float(np.mean([e["steps"] for e in eps])), 1),
            "wall_s": round(time.time() - t0)}


def distill(bench: str, task: str, teacher: str, out: Path, runner: Runner, cfg: dict | None = None,
            device: str = "cuda", log=print, n_eval: int = protocol.EPISODES) -> dict:
    import torch

    from cgpl.opd.student import RgbPolicy, augment

    tcfg, spec = config.task(bench, task), task_spec(bench, task)
    cfg = {**(cfg or config.method()["opd"]), **(tcfg.get("opd") or {})}
    codec, n_cams = task_codec(bench, task), len(spec.cams)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    last, best, tmp = out / "last.pt", out / "best.pt", out / "last.pt.tmp"

    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    dev = torch.device(device)
    net = RgbPolicy(codec.prop_dim, codec.priv_dim, n_cams, codec.act_dim).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    scale = torch.tensor(codec.scale, dtype=torch.float32, device=dev)
    buf = Buffer(tcfg["buffer"], codec.prop_dim, codec.priv_dim, n_cams, codec.act_dim)
    smp_rng = np.random.default_rng(cfg["seed"] + 778)
    result = {"bench": bench, "task": task, "teacher": str(teacher), "cfg": cfg, "task_cfg": tcfg, "rounds": []}
    t0 = time.time()

    def batches(steps: int):
        q: queue.Queue = queue.Queue(maxsize=4)

        def work():
            try:
                for _ in range(steps):
                    q.put([torch.from_numpy(a).to(dev, non_blocking=True) for a in buf.sample(cfg["batch"], smp_rng)])
            except BaseException as exc:
                q.put(exc)

        th = threading.Thread(target=work, daemon=True)
        th.start()
        for _ in range(steps):
            item = q.get()
            if isinstance(item, BaseException):
                raise item
            yield item
        th.join()

    def train(steps: int, lr: float) -> dict:
        for g in opt.param_groups:
            g["lr"] = lr
        net.train()
        tot = {"bc": 0.0, "priv": 0.0}
        for img, prop, priv, label in batches(steps):
            img = torch.stack([augment(img[:, i], cfg["aug_shift"], cfg["aug_color"]) for i in range(n_cams)], 1)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                f = net.features(img, prop)
                pred = net.actor(f).float()
                p_priv = net.aux_priv(f).float()
            bc = (pred - label / scale).pow(2).mean()
            # 2 x Huber: the squared error up to aux_huber, linear beyond
            l_priv = 2 * torch.nn.functional.huber_loss(p_priv, (priv - net.priv_mean) / net.priv_std,
                                                        delta=cfg["aux_huber"]) if codec.priv_dim else bc * 0
            loss = bc + cfg["aux_priv"] * l_priv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
            opt.step()
            tot["bc"] += bc.item() / steps
            tot["priv"] += l_priv.item() / steps
        net.eval()
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, tmp)
        os.replace(tmp, last)   # collection may be loading it
        return {k: round(v, 5) for k, v in tot.items()}

    plan = {"bench": bench, "task": task, "seed": cfg["seed"], "teacher": str(teacher), "weights": str(last),
            "store_every": tcfg["store_every"]}
    background, every = bool(cfg.get("slots") or cfg.get("select_background")), cfg.get("select_every") or 1
    best_score, best_round, pending = -1, 0, None   # pending: (round, checkpoint copy, future of its select)
    selector, collecting = ThreadPoolExecutor(1), ThreadPoolExecutor(1)
    # whole-episode collection uses `runner`; a background select then gets processes of its own
    sel_runner = Runner(runner.procs, runner.nice, quiet=runner.quiet) if background and not cfg.get("slots") \
        else runner

    def collect(collector, r: int, b: float) -> tuple[list[dict], list[dict], float, float]:
        """(records of the episodes that ended, stored data pieces, the teacher's share of the steps, seconds)."""
        t1 = time.time()
        if collector is not None:
            return *collector.advance(spec.max_steps if r == 0 else cfg["round_steps"], {**plan, "beta": b}), \
                time.time() - t1
        eps = runner.map([{**plan, "ep": f"collect/{r}/{i}", "seed": protocol.collect_seed(cfg["seed"], r, i),
                           "driver": "teacher" if r == 0 else "mixed", "beta": b, "store": True}
                          for i in range(cfg["episodes"])])
        return eps, eps, sum(e["teacher_steps"] for e in eps) / max(1, sum(e["steps"] for e in eps)), time.time() - t1

    def take(got) -> dict:
        """Puts collected data into the buffer; the round record's collection fields."""
        eps, chunks, share, secs = got
        for c in chunks:
            if len(c["label"]):
                buf.add(c)   # every stored step carries a label the teacher actually gave
        return {"collected": _brief(eps), "teacher_share": round(share, 3), "collect_s": round(secs)}

    def settle(wait: bool) -> str | None:
        """Takes in the pending select's result (`wait`: once it is there); the stop reason, if any."""
        nonlocal best_score, best_round, pending
        if pending is None or not (wait or pending[2].done()):
            return None
        r, snap, fut = pending
        pending = None
        sel = fut.result()
        new_best = sel["successes"] > best_score
        if new_best:
            best_score, best_round = sel["successes"], r
            os.replace(snap, best)
            result["best"] = {"round": r, "select": sel}
        else:
            snap.unlink()
        stale = r - max(best_round, cfg["beta_rounds"] - 1) if r >= cfg["beta_rounds"] else 0
        result["rounds"][r].update(select=sel, new_best=new_best)
        (out / "log.json").write_text(json.dumps(result, indent=1))
        log(f"[opd {task}] select after round {r}: {sel['successes']}/{sel['episodes']}{' *' if new_best else ''} "
            f"({sel['wall_s']}s)")
        if sel["successes"] == sel["episodes"]:
            return "100% on select"
        if stale >= cfg["patience"] and r >= cfg["min_rounds"]:
            return f"no new best for {stale} rounds"
        return None

    try:
        with Collector(bench, task, cfg["slots"], runner.procs, runner.nice, runner.quiet) if cfg.get("slots") \
                else contextlib.nullcontext() as collector:
            for r in range(cfg["max_rounds"] + 1):
                b = beta(r, cfg)
                rec = {"round": r, "beta": round(b, 3)}
                ahead = cfg.get("overlap") and r > 0
                if ahead:   # this round's collection runs while the network trains on the data up to the last
                    job = collecting.submit(collect, collector, r, b)
                else:
                    rec.update(take(collect(collector, r, b)))
                if r == 0:
                    if buf.n == 0:
                        raise RuntimeError("round 0 collected no data: the teacher raised on every stored step")
                    for name, x in (("prop", buf.prop[: buf.n]), ("priv", buf.priv[: buf.n])):
                        getattr(net, f"{name}_mean").copy_(torch.tensor(x.mean(0), device=dev))
                        getattr(net, f"{name}_std").copy_(torch.tensor(np.maximum(x.std(0), cfg["std_floor"]), device=dev))
                t1 = time.time()
                rec["lr"] = learning_rate(r, cfg)
                rec["loss"] = train(cfg["warm_grad_steps"] if r == 0 else cfg["grad_steps"], rec["lr"])
                rec["train_s"] = round(time.time() - t1)
                if ahead:
                    rec.update(take(job.result()))
                rec["samples"] = buf.n
                result["rounds"].append(rec)
                stop = settle(wait=False)
                if not stop and (r % every == 0 or r == cfg["max_rounds"]):
                    stop = settle(wait=True)
                    if not stop:
                        snap = out / f"select{r}.pt"
                        shutil.copyfile(last, snap)
                        pending = (r, snap, selector.submit(evaluate, sel_runner, bench, task, snap, "select", n_eval))
                        if not background:
                            stop = settle(wait=True)
                rec["wall_s"] = round(time.time() - t0)
                (out / "log.json").write_text(json.dumps(result, indent=1))
                log(f"[opd {task}] round {r} beta {b:.2f} | teacher on {100 * rec['teacher_share']:.0f}% of steps, "
                    f"episodes ended {rec['collected']['successes']}/{rec['collected']['episodes']} successful | "
                    f"{buf.n} samples bc {rec['loss']['bc']:.4f} priv {rec['loss']['priv']:.3f} | "
                    f"collect {rec['collect_s']}s train {rec['train_s']}s total {rec['wall_s']}s")
                if stop:
                    result["stopped"] = stop
                    break
            else:
                result["stopped"] = settle(wait=True) or "max_rounds"
    finally:
        collecting.shutdown(wait=True, cancel_futures=True)
        selector.shutdown(wait=True, cancel_futures=True)
        if sel_runner is not runner:
            sel_runner.close()
        buf.close()
    if pending is not None:
        pending[1].unlink(missing_ok=True)
    result["wall_s"] = round(time.time() - t0)
    (out / "log.json").write_text(json.dumps(result, indent=1))
    last.unlink()
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="dexjoco")
    ap.add_argument("--task", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true", help="also run the test split with best.pt")
    args = ap.parse_args()
    cfg = config.method()
    rt = cfg["runtime"]
    n = cfg["protocol"]["episodes"]
    teacher = str(Path(args.teacher).resolve())
    with Runner(rt["procs"], rt["nice"], rt["egl_device"], rt["device"], quiet=True) as runner:
        distill(args.bench, args.task, teacher, Path(args.out), runner, cfg["opd"], rt["device"], n_eval=n)
        if args.test:
            test = evaluate(runner, args.bench, args.task, Path(args.out) / "best.pt", "test", n)
            (Path(args.out) / "test.json").write_text(json.dumps(test, indent=1))
            print(f"[opd {args.task}] test: mean {test['mean']} sd {test['sd']} per seed {test['per_seed']}")


if __name__ == "__main__":
    main()
