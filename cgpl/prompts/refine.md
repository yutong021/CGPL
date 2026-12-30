Task: `{task}`.

> {instruction}

Your teacher was distilled into the student. `teacher.py` is unchanged; the copy the student learned from is `{teacher_snapshot}`. The report on the student is below and in `reports/{name}.md`, with the per-episode records in `reports/{name}.json`.

Revise `teacher.py` so that a student distilled from it succeeds more often. A new student will be trained from scratch on the revised teacher; you cannot train one yourself, so reason from evidence:

- Start from the report: which of the three failure reasons in `AGENTS.md` does it point to, and in which phase?
- Replay failed student episodes: `./cgpl trace --student --ep <name>`, `./cgpl view --student --ep <name> --steps ...`, with `--takeover-at STEP` to see whether the teacher can still finish from there.
- Write probes for what the fixed report does not show, for example how the teacher's action changes across a decision boundary the student keeps hovering at, or whether the quantity a decision depends on is visible in the student's cameras.
- Measure a revision on the states this student reaches: `./cgpl eval --takeover STEP1,STEP2,...` runs the student on dev and, on the episodes it fails, lets `teacher.py` take over at each step; `--teacher {teacher_snapshot}` gives the same for the teacher it learned from, so the two can be compared.
- Check that a change does not cost the teacher itself: `./cgpl eval`.

The stopping rule in `AGENTS.md` applies. Record in `notes.md` what the student's failures were, what you changed and why.

{report}
