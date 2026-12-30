"""Episodes, run on a batch of environments, and the processes that run them.

Who drives is set per episode (`driver`): the teacher (optionally with execution noise), the
student, or both, step by step.

- Teacher drives: the teacher is asked at every step and its action is executed. If it raises,
  the episode ends and counts as a failure.
- Student drives, teacher observing (student reports, replays): the teacher is asked at every
  step for the label, the phase and the imitation error, but nothing it returns reaches the
  environment. If it raises, that step gets phase "error" and no label, and the student carries
  on. `takeover_at` hands the episode to the teacher at that step; from then on the teacher drives.
- Mixed (distillation data): at every step the teacher's action is executed with probability
  `beta` and the student's otherwise, drawn from the episode's seed; the teacher labels every
  step. If it raises, the student acts on that step.
- Student alone (`teacher=None`; the select and test splits): no teacher is loaded or asked.

Every episode returns the same record:

    ep, seed, driver, noise, success, steps
    teacher_steps steps on which the teacher's action was executed
    phases        run-length list [[phase, steps], ...]; end_phase ("-" without a teacher)
    err           {phase: {"steps": n, "<part> <metric>": sum over those steps}} between the
                  executed and the teacher's action (steps on which the student acted only)
    act_ms        mean and slowest teacher call, milliseconds (None without a teacher)
    markov        states asked twice whose answer changed (see cgpl.core.teacher)
    raised        steps on which the teacher raised; error: the first traceback

With `store`, every `store_every`-th labelled step also goes into img (one zstd-compressed blob of
all cameras per step), prop, priv and label.

`run_batch` runs a list of episodes on a `VecEnv`, starting the next one in a slot as soon as its
episode ends. CPU simulators are a batch of one per process, in a pool; a bench with `make_vec`
gets one worker process that holds the whole batch. `Collector` keeps distillation episodes
running across calls and returns what each call stored.
"""

from __future__ import annotations

import multiprocessing as mp
import multiprocessing.context  # noqa: F401
import os
import sys
import traceback

import numpy as np

from cgpl import config
from cgpl.benches.base import Multi, Single, batched, load
from cgpl.core import protocol
from cgpl.core.codec import Codec
from cgpl.core.teacher import Teacher

_W: dict = {}


def task_spec(bench: str, task: str):
    """The task's `TaskSpec`, without starting a simulator when the adapter can avoid it."""
    key = ("spec", bench, task)
    if key not in _W:
        adapter = load(bench)
        _W[key] = adapter.spec(task, config.task(bench, task)) if hasattr(adapter, "spec") else task_env(bench, task)[0].spec
    return _W[key]


def task_codec(bench: str, task: str) -> Codec:
    spec = task_spec(bench, task)
    return Codec(spec.parts, spec.objects)


def task_env(bench: str, task: str):
    """(TaskEnv, Codec) of this process."""
    key = ("env", bench, task)
    if key not in _W:
        env = load(bench).make(task, config.task(bench, task))
        _W[key] = (env, Codec(env.spec.parts, env.spec.objects))
    return _W[key]


def task_vec(bench: str, task: str, n: int = 1):
    """(VecEnv, Codec) of this process, `n` slots (one bench without batched environments: `n`
    of its environments, stepped one after another)."""
    key = ("vec", bench, task)
    if key not in _W:
        adapter = load(bench)
        if hasattr(adapter, "make_vec"):
            venv = adapter.make_vec(task, config.task(bench, task), n)
        elif n == 1:
            venv = Single(task_env(bench, task)[0])
        else:
            venv = Multi([adapter.make(task, config.task(bench, task)) for _ in range(n)])
        _W[key] = (venv, Codec(venv.spec.parts, venv.spec.objects))
    return _W[key]


def _teacher(path: str, overrides: dict | None, parts) -> Teacher:
    key = ("teacher", path, os.path.getmtime(path), repr(sorted((overrides or {}).items())))
    if key not in _W:
        _W[key] = Teacher(path, overrides, {p.name: p.cmd_dim for p in parts})
    return _W[key]


def _student(path: str, codec: Codec, n_cams: int, device: str = "cpu"):
    import torch

    from cgpl.opd.student import RgbPolicy

    key = ("student", path, os.path.getmtime(path), device)
    if key not in _W:
        for k in [k for k in _W if k[0] == "student"]:
            del _W[k]
        net = RgbPolicy(prop_dim=codec.prop_dim, priv_dim=codec.priv_dim, n_cams=n_cams, act_dim=codec.act_dim).eval()
        net.load_state_dict(torch.load(path, map_location="cpu"))
        _W[key] = net.to(device)
    return _W[key]


class _Episode:
    """One episode's bookkeeping. Per control step: `observe(state)` asks the teacher, then
    `act(img, out, frame)` (images and student output when `wants_images`) returns the action."""

    def __init__(self, job: dict, spec, codec: Codec):
        self.job, self.codec = job, codec
        driver = job.get("driver", "teacher")
        self.student_drives, self.mixed = driver == "student", driver == "mixed"
        if self.mixed:
            self.beta, self.mix_rng = float(job["beta"]), np.random.default_rng([job["seed"], 4242])
        self.teacher_turn, self.teacher_steps = True, 0
        self.takeover = job.get("takeover_at")
        self.store, self.every = job.get("store", False), job.get("store_every", 1)
        if self.store:
            import zstandard

            self.compress = zstandard.ZstdCompressor(level=1).compress
        self.trace, self.frames = job.get("trace"), job.get("frames")
        self.teacher = _teacher(job["teacher"], job.get("overrides"), spec.parts) if job.get("teacher") else None
        if self.teacher is None and not (self.student_drives and self.takeover is None and not self.store
                                         and not self.trace):
            raise ValueError("without a teacher only the student can drive, with no take-over, labels or trace")
        self.weights = job["weights"] if self.student_drives or self.mixed else None
        self.max_steps = job.get("max_steps") or spec.max_steps
        self.rng = np.random.default_rng([job["seed"], 31337])
        self.data = {"img": [], "prop": [], "priv": [], "label": []}
        self.phases, self.err, self.samples, self.rows, self.shots = [], {}, [], [], {}
        self.error, self.raised, self.fatal = None, 0, False
        self.calls, self.seconds, self.slowest = 0, 0.0, 0.0
        self.t = 0

    def by_student(self) -> bool:
        if self.mixed:
            return not self.teacher_turn
        return self.student_drives and (self.takeover is None or self.t < self.takeover)

    def wants_images(self) -> bool:
        return self.by_student() or self.store

    def observe(self, s) -> bool:
        """False: the teacher raised while driving and the episode is over."""
        self.s, self.a_teacher, self.y, self.ph = s, None, None, "-"
        if self.mixed:
            self.teacher_turn = self.mix_rng.random() < self.beta
        teacher = self.teacher
        if teacher is not None:
            sec = teacher.seconds
            try:
                self.a_teacher = teacher.act(s)
                dt = teacher.seconds - sec
                self.calls, self.seconds, self.slowest = self.calls + 1, self.seconds + dt, max(self.slowest, dt)
                self.ph = teacher.phase(s)
            except Exception:
                self.raised += 1
                self.error = self.error or traceback.format_exc(limit=6)
                self.a_teacher, self.ph = None, "error"
                if self.mixed:
                    self.teacher_turn = False
                elif not self.by_student():
                    self.fatal = True
                    return False
        if self.a_teacher is not None:
            self.y = self.codec.label(s, self.a_teacher)
            if self.t % 97 == 0 and len(self.samples) < 8:
                self.samples.append((s, self.a_teacher))
        if teacher is not None:
            if self.phases and self.phases[-1][0] == self.ph:
                self.phases[-1][1] += 1
            else:
                self.phases.append([self.ph, 1])
        return True

    def act(self, img, out, frame) -> dict:
        s, y, ph, t, codec = self.s, self.y, self.ph, self.t, self.codec
        by_student = self.by_student()
        if by_student:
            pred = out.astype(np.float64) * codec.scale
            if y is not None:
                e = self.err.setdefault(ph, {"steps": 0})
                e["steps"] += 1
                for k, v in codec.error(pred, y).items():
                    e[k] = e.get(k, 0.0) + v
            action = codec.action(s, pred)
        elif self.job.get("noise"):
            action = codec.action(s, y + self.rng.normal(0, 1, codec.act_dim) * codec.noise_std)
        else:
            action = self.a_teacher
        self.teacher_steps += not by_student

        if self.store and t % self.every == 0 and y is not None:
            self.data["img"].append(self.compress(np.ascontiguousarray(img, np.uint8)))
            self.data["prop"].append(codec.prop(s))
            self.data["priv"].append(codec.priv(s))
            self.data["label"].append(y)
        if self.trace and (t % self.trace["every"] == 0 or self.phases[-1][1] == 1):
            self.rows.append([t, ph, "S" if by_student else "T"] + [_show(x, s) for x in self.trace["exprs"]])
        if self.frames and t in self.frames["steps"]:
            self.shots[t] = {c: frame(c, self.frames["size"]) for c in self.frames["cams"]}
        return action

    def record(self, success: bool) -> dict:
        job, teacher = self.job, self.teacher
        act_ms = None
        if teacher is not None:
            act_ms = [round(1e3 * self.seconds / max(self.calls, 1), 3), round(1e3 * self.slowest, 3)]
        driver = "mixed" if self.mixed else "student" if self.student_drives else "teacher"
        out = {"ep": job["ep"], "seed": job["seed"], "driver": driver,
               "noise": bool(job.get("noise")) and driver == "teacher", "takeover_at": self.takeover,
               "success": bool(success) and not self.fatal, "steps": self.t + 1,
               "teacher_steps": self.teacher_steps, "phases": self.phases,
               "end_phase": self.phases[-1][0] if self.phases else "-", "err": self.err, "act_ms": act_ms,
               "markov": teacher.markov_violations(self.samples) if teacher is not None else 0,
               "raised": self.raised, "error": self.error}
        if self.store:
            out.update(self.take())
        if self.trace:
            out["trace"] = self.rows
        if self.frames:
            out["frames"] = self.shots
        return out

    def take(self) -> dict:
        """The steps stored since the last `take`, as img, prop, priv, label."""
        d, codec, k = self.data, self.codec, len(self.data["label"])
        out = {"img": d["img"], "prop": np.asarray(d["prop"], np.float32).reshape(k, codec.prop_dim),
               "priv": np.asarray(d["priv"], np.float32).reshape(k, codec.priv_dim),
               "label": np.asarray(d["label"], np.float32).reshape(k, codec.act_dim)}
        self.data = {"img": [], "prop": [], "priv": [], "label": []}
        return out


class _Slots:
    """Episodes on the slots of a `VecEnv`. `start(i, job)` begins one in slot i (and returns its
    record if the teacher raised on the first state); `step()` advances every live slot one control
    step and returns {slot: record} of the episodes that ended. `steps` / `teacher_steps`: control
    steps taken so far, and those on which the teacher's action was executed."""

    def __init__(self, venv, codec: Codec):
        self.venv, self.codec = venv, codec
        self.live: dict[int, _Episode] = {}
        self.steps = self.teacher_steps = 0

    def start(self, i: int, job: dict) -> dict | None:
        ep = _Episode(job, self.venv.spec, self.codec)
        self.venv.reset(i, job["seed"])
        if ep.observe(self.venv.state(i)):
            self.live[i] = ep
            return None
        return ep.record(False)

    def step(self) -> dict[int, dict]:
        import torch

        venv, codec, live = self.venv, self.codec, self.live
        ids = sorted(live)
        need = [i for i in ids if live[i].wants_images()]
        imgs = dict(zip(need, venv.images(need))) if need else {}
        outs, groups = {}, {}
        for i in ids:
            if live[i].by_student():
                groups.setdefault(live[i].weights, []).append(i)
        self.steps += len(ids)
        self.teacher_steps += len(ids) - sum(len(m) for m in groups.values())
        for w, members in groups.items():
            net = _student(w, codec, len(venv.spec.cams), venv.device)
            img = torch.from_numpy(np.stack([imgs[i] for i in members])).to(venv.device)
            prop = torch.from_numpy(np.stack([codec.prop(live[i].s) for i in members])).to(venv.device)
            with torch.no_grad():
                pred = net(img, prop).cpu().numpy()
            outs.update(zip(members, pred))
        actions = {i: live[i].act(imgs.get(i), outs.get(i), lambda c, size, i=i: venv.frame(i, c, size))
                   for i in ids}
        done = venv.step(actions, render=any(ep.store or ep.weights for ep in live.values()))
        ended = {}
        for i in ids:
            ep = live[i]
            if done[i] or ep.t + 1 >= ep.max_steps:
                ended[i] = ep.record(venv.success(i))
            else:
                ep.t += 1
                if not ep.observe(venv.state(i)):
                    ended[i] = ep.record(False)
        for i in ended:
            del live[i]
        return ended


def run_batch(jobs: list[dict], venv, codec: Codec) -> list[dict]:
    """The episodes of `jobs` (one task) on the slots of `venv`; records in job order."""
    slots, todo, out, owner = _Slots(venv, codec), list(enumerate(jobs)), [None] * len(jobs), {}

    def start(i: int) -> None:
        while todo:
            k, job = todo.pop(0)
            rec = slots.start(i, job)
            if rec is None:
                owner[i] = k
                return
            out[k] = rec
            if len(jobs) <= venv.n:   # every job has a slot of its own; keep it that way
                break

    for i in range(min(venv.n, len(jobs))):
        start(i)
    while slots.live:
        for i, rec in slots.step().items():
            out[owner.pop(i)] = rec
            start(i)
    return out


def collect_job(plan: dict, slot: int, j: int) -> dict:
    """Episode `j` of collection slot `slot`, mixed; its seed (and so its teacher/student draws)
    depends only on (run seed, slot, j), not on how slots are spread over processes."""
    return {"bench": plan["bench"], "task": plan["task"], "ep": f"collect/{slot}/{j}",
            "seed": protocol.collect_seed(plan["seed"], slot, j), "teacher": plan["teacher"],
            "weights": plan["weights"], "driver": "mixed", "beta": plan["beta"],
            "store": True, "store_every": plan["store_every"]}


def _advance(venv, codec: Codec, fresh: bool, ids: list[int], plan: dict, steps: int, count: dict) -> dict:
    """Advances this process's collection slots (global ids `ids`) `steps` control steps, starting
    episode count[slot] of a slot whenever one ends (with `fresh`, one episode per slot per process)."""
    slots, used = _W.setdefault(("slots",), _Slots(venv, codec)), _W.setdefault(("used",), set())
    records, chunks = [], []

    def ended(rec: dict) -> None:
        chunks.append({k: rec.pop(k) for k in ("img", "prop", "priv", "label")})
        records.append(rec)

    def begin(i: int) -> None:   # a slot whose teacher raises on the first state waits for the next call
        if fresh and i in used:
            return
        used.add(i)
        job = collect_job(plan, ids[i], count[ids[i]])
        count[ids[i]] += 1
        rec = slots.start(i, job)
        if rec is not None:
            ended(rec)

    for ep in slots.live.values():   # episodes carried over mix at this call's beta from now on
        ep.beta = plan["beta"]
    for i in range(len(ids)):
        if i not in slots.live:
            begin(i)
    s0, t0 = slots.steps, slots.teacher_steps
    for _ in range(steps):
        if not slots.live:
            break
        for i, rec in slots.step().items():
            ended(rec)
            begin(i)
    chunks += [slots.live[i].take() for i in sorted(slots.live)]
    return {"records": records, "chunks": chunks, "count": count, "spent": fresh and not slots.live,
            "steps": slots.steps - s0, "teacher_steps": slots.teacher_steps - t0}


def run_episode(job: dict) -> dict:
    venv, codec = task_vec(job["bench"], job["task"])
    return run_batch([job], venv, codec)[0]


def _show(expr: str, s):
    try:
        v = eval(expr, {"np": np}, {"s": s})  # the agent's own expression, in its own workspace
    except Exception as e:
        return f"<{type(e).__name__}: {e}>"
    if isinstance(v, (np.ndarray, np.generic, list, tuple, float)) and not isinstance(v, (np.bool_, np.integer)):
        return np.round(np.asarray(v, dtype=float), 4).tolist()
    return v.item() if isinstance(v, np.generic) else v


def _init(nice: int, quiet: bool = False) -> None:
    if nice:
        os.nice(nice)
    if quiet:
        _mute()
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def _mute() -> None:
    sys.stdout = open(os.devnull, "w")


def configure(egl_device: int | None = None, device: str | None = None) -> None:
    """Process environment for simulation and rendering. It has to be in place before the simulator
    is first imported, in this process and (by inheritance) in the workers. `device` (the run's
    torch device) becomes CGPL_DEVICE, which a GPU simulator uses unless its task config names one."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    if egl_device is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device)
    if device is not None:
        os.environ["CGPL_DEVICE"] = device
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")


class _Process(mp.context.SpawnProcess):
    """A spawned worker that does not re-import the parent's main script.

    Spawn normally re-runs `__main__` in every worker. The workers here only need this module,
    and the main script may be anything (an agent's probe without a `__main__` guard, stdin), in
    which case re-running it would start pools recursively."""

    def start(self):
        main = sys.modules["__main__"]
        hidden = {k: main.__dict__.pop(k) for k in ("__spec__", "__file__") if k in main.__dict__}
        main.__spec__ = None
        try:
            super().start()
        finally:
            main.__dict__.update(hidden)


class _Context(mp.context.SpawnContext):
    Process = _Process


def _vec_worker(conn, nice: int, quiet: bool, bench: str, task: str, n: int) -> None:
    """Holds one task's `VecEnv`. Requests: ("map", jobs) -> records, ("card",) -> task card,
    ("advance", ids, plan, steps, count) -> see `_advance`."""
    _init(nice)
    try:
        venv, codec = task_vec(bench, task, n)
        fresh = bool(getattr(load(bench), "fresh_episodes", lambda t: False)(task))
    except BaseException:
        conn.send(("error", traceback.format_exc()))
        return
    if quiet:
        _mute()   # after the build: the simulator's start-up may replace sys.stdout
    conn.send(("ok", None))
    while True:
        try:
            req = conn.recv()
        except EOFError:
            break
        try:
            if req[0] == "map":
                conn.send(("ok", run_batch(req[1], venv, codec)))
            elif req[0] == "card":
                conn.send(("ok", load(bench).card(venv)))
            elif req[0] == "advance":
                conn.send(("ok", _advance(venv, codec, fresh, *req[1:])))
        except BaseException:
            conn.send(("error", traceback.format_exc()))


class _Vec:
    """A worker process holding one task's batch of environments."""

    def __init__(self, bench: str, task: str, nice: int, n: int, quiet: bool = False, wait: bool = True):
        """`wait=False`: return once the process is started; `reply()` then waits for the build."""
        ctx = _Context()
        self.key, self.n = (bench, task), n
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_vec_worker, args=(child, nice, quiet, bench, task, n), daemon=True)
        self.proc.start()
        child.close()
        if wait:
            try:
                self.reply()
            except BaseException:
                self.close()
                raise

    def reply(self):
        try:
            status, value = self.conn.recv()
        except EOFError:
            raise RuntimeError(f"the {self.key} worker died (exit code {self.proc.exitcode})") from None
        if status == "error":
            raise RuntimeError(f"in the {self.key} worker:\n{value}")
        return value

    def ask(self, *req):
        self.conn.send(req)
        return self.reply()

    def close(self) -> None:
        self.conn.close()
        self.proc.terminate()
        self.proc.join(5)
        if self.proc.is_alive():   # Isaac's Kit ignores SIGTERM
            self.proc.kill()
            self.proc.join()


class Runner:
    """Episodes in parallel. A bench with `make_vec` runs in one worker process holding a batch of
    up to the task's `envs` environments (restarted larger when a call has more episodes than
    slots; with `fresh_episodes`, a new batch per wave of `envs` episodes); otherwise `procs`
    processes run one episode each (`procs <= 1`: in this process). `quiet` discards what the worker
    processes print (simulators and teachers printing per event, across a whole batch)."""

    def __init__(self, procs: int = 1, nice: int = 10, egl_device: int | None = None, device: str | None = None,
                 quiet: bool = False):
        configure(egl_device, device)
        self.procs, self.nice, self.quiet = procs, nice, quiet
        self.pool, self.vec = None, None

    def _vec(self, bench: str, task: str, n_jobs: int) -> _Vec:
        n = max(1, min(int(config.task(bench, task).get("envs", 1)), n_jobs))
        if self.vec is None or self.vec.key != (bench, task) or self.vec.n < n:
            self.release()
            self.vec = _Vec(bench, task, self.nice, n, self.quiet)
        return self.vec

    def map(self, jobs: list[dict]) -> list[dict]:
        if not jobs:
            return []
        keys = {(j["bench"], j["task"]) for j in jobs}
        if len(keys) == 1 and batched(next(iter(keys))[0]):
            bench, task = next(iter(keys))
            fresh = getattr(load(bench), "fresh_episodes", None)
            if not (fresh and fresh(task)):
                return self._vec(bench, task, len(jobs)).ask("map", jobs)
            n, out = max(1, int(config.task(bench, task).get("envs", 1))), []
            for start in range(0, len(jobs), n):   # one episode per slot, a new batch per wave
                self.release()
                try:
                    out += self._vec(bench, task, len(jobs[start:start + n])).ask("map", jobs[start:start + n])
                finally:
                    self.release()
            return out
        if any(batched(b) for b, _ in keys):
            raise ValueError("episodes of a batched bench run one task per call")
        if self.procs <= 1:
            return [run_episode(j) for j in jobs]
        if self.pool is None:
            self.pool = _Context().Pool(self.procs, initializer=_init, initargs=(self.nice, self.quiet))
        return self.pool.map(run_episode, jobs, chunksize=1)

    def card(self, bench: str, task: str) -> str:
        """The task card; a batched bench builds its environment in the worker."""
        if batched(bench):
            return self._vec(bench, task, 1).ask("card")
        return load(bench).card(task_env(bench, task)[0])

    def release(self) -> None:
        """Stop the batch worker (and free its GPU) until it is needed again."""
        if self.vec is not None:
            self.vec.close()
            self.vec = None

    def close(self) -> None:
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
        self.pool = None
        self.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Collector:
    """Distillation data from `slots` episodes that persist across `advance` calls, in worker
    processes of their own (a batched bench: one, holding at most the task's `envs`; otherwise up to
    `procs`, each holding several environments). Slot g's episode j is `collect_job(plan, g, j)` with
    the plan of the call it starts in. With `fresh_episodes`, a slot idles once its episode is over
    and a call that finds every slot idle starts a new batch."""

    def __init__(self, bench: str, task: str, slots: int, procs: int = 1, nice: int = 10, quiet: bool = False):
        if batched(bench):
            slots = max(1, min(slots, int(config.task(bench, task).get("envs", slots))))
            self.ids = [list(range(slots))]
        else:
            self.ids = [a.tolist() for a in np.array_split(np.arange(slots), max(1, min(procs, slots)))]
        self.key, self.nice, self.quiet, self.slots = (bench, task), nice, quiet, slots
        self.count, self.workers, self.spent = {g: 0 for g in range(slots)}, [], False
        self._start()

    def _start(self) -> None:
        self.close()
        try:
            self.workers = [_Vec(*self.key, self.nice, len(ids), self.quiet, wait=False) for ids in self.ids]
            for w in self.workers:
                w.reply()
        except BaseException:
            self.close()
            raise
        self.spent = False

    def advance(self, steps: int, plan: dict) -> tuple[list[dict], list[dict], float]:
        """Every slot `steps` control steps further: (records of the episodes that ended, stored data
        as {img, prop, priv, label} pieces, both in slot order within each process; the share of the
        steps taken on which the teacher's action was executed)."""
        if self.spent:
            self._start()
        for w, ids in zip(self.workers, self.ids):
            w.conn.send(("advance", ids, plan, steps, {g: self.count[g] for g in ids}))
        records, chunks, spent, n, by_teacher = [], [], [], 0, 0
        for w in self.workers:
            o = w.reply()
            records += o["records"]
            chunks += o["chunks"]
            self.count.update(o["count"])
            spent.append(o["spent"])
            n, by_teacher = n + o["steps"], by_teacher + o["teacher_steps"]
        self.spent = all(spent)
        return records, chunks, by_teacher / max(1, n)

    def close(self) -> None:
        for w in self.workers:
            w.close()
        self.workers = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def jobs(bench: str, task: str, eps: list[tuple[str, int]], teacher, **kw) -> list[dict]:
    """`teacher=None`: the student alone (pass driver="student" and weights)."""
    t = str(teacher) if teacher else None
    return [{"bench": bench, "task": task, "ep": ep, "seed": seed, "teacher": t, **kw} for ep, seed in eps]
