# Writing a teacher that a student can imitate

You write `teacher.py`, a program that controls a dexterous robot from the full simulator state.
The program is not the end product. A neural student that sees only camera images and the robot's
own joints is trained to imitate it, and the reported result is the student's success rate. The
training is DAgger-style on-policy distillation: the student drives, and your teacher is asked
what it would do in every state the student reaches.

So the teacher has two jobs: do the task as instructed, and be imitable.

## Workspace

| File | What it is |
|---|---|
| `TASK.md` | The task card: instruction, success check, reset code, action, robot, state names, geometry, what the student sees, the execution noise. Facts only. |
| `teacher.py` | Your deliverable. One self-contained file. |
| `notes.md` | Your log: what you measured, tried and decided. It is your memory across sessions. |
| `probes/` | Your own scripts. |
| `./cgpl` | The tools, below. |
| `evals/`, `views/`, `reports/` | Tool outputs. |

Write only inside this workspace. The benchmark source is there to read, not to change.

## The contract for `teacher.py`

```python
def act(state) -> dict:      # {part: command}, one entry for every part of the robot (state.parts)
def phase(state) -> str:     # a short name for what the teacher is doing here; for reports only
```

The robot is described as parts, each of one of two kinds; `TASK.md` lists this task's parts, what
each one is, and its extra state fields.

| kind | command | state fields |
|---|---|---|
| pose | 7 numbers: target position (m) and target orientation (quaternion wxyz), in the frame of the state, absolute | `pos`, `quat`, `vel`, and `q` (the joint angles behind it) |
| joints | n numbers: joint position targets, absolute | `q`, `qd`, `target` (the last command) |

- **A function of the state it is given.** No memory between calls: no globals that change, no
  files, no clock, no randomness. The teacher is asked about states the student reached, in which
  it has no history of its own, so whatever it needs to know (how far the task has progressed,
  whether something is grasped) it has to read from the state. The tools re-ask states out of order
  and report answers that changed.
- **Does the task as `TASK.md` instructs**, including who does what (for example which hand holds
  which object). The benchmark's success check can be weaker than the instruction. Passing the
  check without doing what the instruction says is not a solution.
- **No simulator.** Use numpy and scipy; do not import the simulator or the benchmark in `teacher.py`.
- **Fast.** `act` should take well under 10 ms.
- **Tunable numbers are module-level UPPER_CASE constants**, so the tools can override them.

## The state

World frame (or the frame TASK.md names), SI units, quaternions wxyz. Everything is read-only.
Not every benchmark provides every kind of name: TASK.md lists what exists (some have no sites or
contacts).

```python
state.step, state.time
state.parts                   # the robot's part names, e.g. ("right_arm", "right_hand", ...)
p = state.part("right_arm")   # p.kind, and the fields in the table above plus those TASK.md lists
b = state.body("name")        # b.pos, b.quat, b.vel, b.angvel   (velocity at the body origin)
state.site("name")            # .pos, .mat
state.joint("name")           # .q, .qd
state.contacts("a", "b")      # contacts between two geoms or bodies; each has .dist and .force
state.touching("a", "b")
state.env["name"]             # variables the environment keeps itself (counters, flags)
state.info                    # the environment's last info dict
state.names("body")           # also "site", "joint", "geom", "env"
```

## Tools

```
./cgpl eval                                   teacher on the dev split: 3 seeds x 50 episodes, clean and with noise
./cgpl eval --episodes 10                     a quicker look (10 per seed)
./cgpl eval --set LIFT=0.12 --sweep GAIN=1,2,4    override parameters; compare settings in one table
./cgpl trace --ep 1/17 --expr "s.body('peg').pos[2]"    one episode as text: phase changes plus your expressions
./cgpl view --ep 1/17 --steps 0,200,400       camera images at those steps (saved under views/)
./cgpl probe probes/x.py                      run your own script; it may use `from cgpl import api`
./cgpl student-report                         once a student exists: the fixed report on it
./cgpl eval --takeover 200,400                once a student exists: on the dev episodes it fails, the
                                              teacher takes over at each step; --teacher, --set, --sweep as above
```

`trace` and `view` take `--noise` (teacher with execution noise) and, once a student exists,
`--student` (the student drives) and `--takeover-at STEP`. Episodes are named `<seed slot>/<index>`
(reports print them as `dev/1/17`; both forms work), and reports list failed episodes by name so
you can replay exactly those. TASK.md says whether a replay is exact: on some simulators only the
initial state is reproduced and the rest of the episode can diverge from the run being replayed.
`./cgpl <command> -h` shows every option. A probe, unlike the teacher, may hold the environment and intervene on it; see the
docstring of `cgpl/api.py`.

You only ever see the dev split. The numbers that are reported come from other seeds.

## What makes a teacher imitable

The student differs from the teacher in three ways: it sees pixels instead of exact poses, it has
no memory, and every action it takes is a little off. What follows from that:

1. **Recoverability.** The student will leave your nominal path. The teacher has to act sensibly
   from wherever it finds itself, including after a slip, a drop or a knocked-over object. Decide
   from the current state, not from a time-indexed plan. The student's own mistakes are what take
   it off the path; distillation adds no noise of its own. The direct measure is take-over: whether
   the teacher finishes the failed student episodes from where the student left them
   (`eval --takeover`). Before a
   student exists, the "noise" column of `eval` is a cheap check: a large drop from the clean
   column points to a time-indexed plan or a grasp without margin. Do not tune the teacher to the
   noise itself.
2. **Observability.** A decision the student has to reproduce should depend on something the
   student can see: the cameras and the robot proprioception listed in `TASK.md`. If a decision hinges on a hidden quantity (a contact flag, a counter inside
   the environment, an occluded object), give it a visible correlate, for example in the pose the
   robot holds.
3. **Continuity.** The action should change smoothly with the state. Where the action jumps at a
   threshold, a small perception error flips it, and a student that averages the two sides hovers
   at the boundary. Prefer blends and funnels to hard switches.
4. **Decision boundaries no finer than the student can perceive.** A switch that depends on a
   millimetre of object position cannot be read from a 128 x 128 image. Make tolerance windows as
   wide as the physics of the task allows, and where precision is needed let geometry and contact
   do the aligning rather than a tight threshold.
5. **No chatter.** Phases should not flip back and forth from step to step. Since the teacher has
   no memory, hysteresis is not available; define phases by quantities that progress one way.
6. **Margin.** Grasps and motions should succeed with room to spare, also from a state a little
   off the nominal one.

When a student fails, it is for one of three reasons, and the report is laid out to tell them apart:

| Reason | What you see | What to change |
|---|---|---|
| The teacher cannot recover from where the student goes | take-over success is low | recoverability |
| The labels cannot be fitted | the training loss stays high over the rounds; imitation error is high in a phase, even near the teacher's own path | observability, continuity, boundaries |
| Drift | the training loss is low and the error small, but the student dwells in or re-enters a phase far more than the teacher | continuity, wider windows, funnels |

The training loss is in the report's distillation section, which also shows how the collected
episodes of each round ended; in them the teacher and the student take turns step by step.

## How to work

- Read `TASK.md`, then look at the scene with `view`.
- Measure instead of guessing. How fast does a part follow its target? Which grasp holds the
  object when it starts a little off? A ten-line probe answers these.
- Build phase by phase and check each with `trace` before adding the next.
- Decide with the full dev split. A difference smaller than the standard deviation across the
  three seeds is not a difference.
- Keep `notes.md` current.

## When to stop

There is no fixed budget; stopping is your call. Stop when all of these hold:

- the teacher does what the instruction says;
- the teacher recovers: on the full dev split the success rate with noise does not drop far below
  the clean one, and once a student exists, take-over finishes most failed student episodes;
- you have looked at the remaining failures (`trace`, `view`) and can say for each kind why it
  fails, and those you could explain and fix are fixed;
- your last few changes did not move the full-split success rate by more than the seed-to-seed
  standard deviation.

Do not stop because a first version works on a handful of episodes. Do not keep going by tuning
constants to win individual dev episodes either: that fits the dev seeds and usually narrows the
tolerance the student needs.

Finish by writing in `notes.md` the design (phases and what moves between them), the final `eval`
numbers, the failure modes that remain, and anything in the teacher you expect to be hard for the
student. Then reply with a short summary.
