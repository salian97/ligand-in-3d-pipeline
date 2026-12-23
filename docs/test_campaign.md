# Test campaign — the runs that need real hardware

Most of this project is tested without a cluster: the suite runs in about two
minutes on a laptop, with a stand-in predictor standing in for Boltz. What it
cannot test is a scheduler, a GPU, a shared filesystem, or a failure that only
happens when something is killed halfway through.

This file is the checklist for those runs, and the place their results are
recorded. **A negative result recorded here is worth as much as a pass** — the
point is that a reader can see what is proven and what is merely expected.

## How to run one

Each row names the resources to request. Request only those: walltimes are
upper bounds to ask for, not predictions, and an over-large request waits
longer in the queue and takes capacity from other people.

```sh
# the account is yours to supply; nothing in this repository assumes one
export LN3DP_SLURM_ACCOUNT=<your-account>
export LN3DP_VENV_PATH=~/envs/ln3d-pipeline
```

Use a CPU allocation for the rows marked **CPU only** — the alignment and
docking stages use no GPU, and charging them to a GPU allocation wastes it.

Record the outcome in the row's **Result** cell: the date, the wall time it
actually took, and what it proved or disproved. Keep failures.

---

## The example input

Rows C1–C10 use `examples/mini_databases/example_database.csv`: a small mixed
input covering small molecules, protein ligands, an antibody, DNA and RNA,
with one target long enough to be filtered out by the default length cap. It
is deliberately small — these runs test the machinery, not the science.

Two rows need more than it provides:

- **C7** needs an input carrying an epitope. The shipped example has none, so
  docking there falls back to co-folding and the HADDOCK3 route is not
  exercised.
- **C11** needs a real dataset of a few thousand pairs.

---

## The campaign

| ID | Run | Resources | Walltime to request | Status | Result |
|---|---|---|---|---|---|
| **C1** | Default path, META-Farm | GPU farm: 1 MIG, 4 cores, 32 GB. Stage A 4c/8 GB. Stage C 1c/2 GB. Stage D 2c/8 GB | 2 h farm, 30 m A, 10 m C, 1 h D | ◐ mostly, via C11 | C11 exercised this path at 462 tasks: Stage A → farm → **four** Stage C rounds → Stage D, 483/483 jobs COMPLETED. Not run at the 12-row size, and the MIG profile was not used — C11 took whole H100s |
| **C2** | Plain Slurm executor | as C1 | as C1 | ☐ not run | |
| **C3** | Local executor | interactive: 1 MIG, 4 cores, 32 GB | 2 h | ☐ not run | |
| **C4** | Container output + materialised inputs | as C1 | as C1 | ☐ not run | |
| **C5** | Local MMseqs2 alignments | venv build on a login node; MSA job 16 cores, 128 GB, **CPU only** | **days, not hours** | ✗ failed | Timed out at 3 h with **zero** alignments written, for 14 sequences. Not broken — moving normally through MMseqs2's stages, just far slower than budgeted. Retry with ≥1 day. ColabFold did 462 sequences in ~8 min |
| **C6** | AlphaFold2 through a farm | 1 GPU, 8 cores, 64 GB | 4 h | ☐ not run | |
| **C7** | HADDOCK3 through a farm | 16 cores, 32 GB, **CPU only** | 4 h | ☐ not run | needs an input with an epitope |
| **C8** | Kill a farm mid-batch | as C1, plus a cancellation | 2 h | ☐ not run | |
| **C9** | Dependency never satisfied | C7's input, folding farm given a deliberately tiny walltime | 1 h | ☐ not run | |
| **C10** | Quota guard fires | as C1, threshold set to zero | 1 h | ☐ not run | |
| **C11** | Scale | a few thousand pairs; 1 GPU × N metajobs | size with `ln3dp-estimate` | ✔ done | **610 pairs, 600 succeeded (98.4 %), 4 h 46 m wall, 15.1 GPU-hours, 2.9 GB, 10,054 inodes.** Median confidence 0.935, ipTM 0.968. 462 array tasks, mean 2.0 min, but **422 finished under 30 s** — META-Farm's dynamic pull means the ~40 that start first drain the table, so array width should track workers, not cases. Every failure was a bare metal ion (see D-81) |

### Suggested order

**C1 first and alone.** Everything else assumes its path works, and it is the
one that has been deferred longest: the default submission path, with Stage C
chained behind the farm, has never met a real scheduler.

C2–C4 can share a sitting. C5–C7 each need an install or an input prepared
first. C8–C10 are the failure paths and are cheap. C11 is a real allocation
ask and should wait until the estimator's projections can be trusted
(see D-63, D-64 in [`known_issues.md`](known_issues.md)).

---

## What each row proves

**C1** — the chained Stage C on the path every run takes; Stage C to Stage D
hand-off; the QA report.

**C2** — a plain `sbatch --array` with no META-Farm: array throttling,
per-task output paths, striding.

**C3** — no scheduler at all: GPU pinning and in-process chaining, the path a
workstation takes.

**C4** — containers plus per-batch input rebuilding. D-60 would surface here.

**C5** — the local alignment path end to end. It had never worked: D-06 meant
it aligned nothing, ever, and D-07 meant a packed cache lost each alignment's
format. Both are fixed, so this row is now worth running; before they were, it
could only have confirmed the bug.

**C6** — AlphaFold2 driven by the farm rather than by hand. D-32, D-40 and
D-41 all land here.

**C7** — the docking route end to end, including D-44, which would mean a
successful docking produces no consolidated structure at all.

**C8** — the retry set after an interrupted batch.

**C9** — that an unsatisfiable dependency is cancelled rather than held
forever. The flag that does this was taken from documentation and has never
been observed working.

**C10** — the quota-deferral path, without having to fill a filesystem to see
it. Also whether the guard reports anything usable on a shared parallel
filesystem at all (D-54).

**C11** — files per case, GPU-minutes against projection, and whether
aggregation holds the file count down. The only row that produces numbers a
paper could cite about scale.

---

## Recording a result

Replace the status box and fill the result cell. For example:

> | **C1** | Default path, META-Farm | … | … | ☑ passed | 2026-12-22, 41 min. Stage C chained and ran; QA report complete. Stage D took 4 min. |

If a run fails, say so and leave it failed until it is fixed:

> | **C6** | AlphaFold2 through a farm | … | … | ☒ failed | 2026-12-22. Every batch reported `AF` as its reason (D-32); Stage C stopped. Not retried. |
