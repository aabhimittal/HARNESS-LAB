# M3 pilot summary: Nemotron-3.5-Lightning, hard suite, 1 seed

**Setup**
- Model: `nim:nvidia/nemotron-3.5-lightning-30b-a3b`. This is not Claude, so the results say nothing directly about
  Claude.
- Design: 2^(7−3) design (E=BCD, F=ABC, G=ACD), 16 configs × 11 hard tasks × 1 seed = **176 runs**.
- Harness: the version at `952ef9e`, which has no truncation-continue fix.
- Execution: 10 retry passes for HTTP 429 `run_error`s. Every run finally ended in `run_end`.
- Raw traces are backed up on branch `claude/pilot-traces-backup`. They are not in this branch.

## Headline
**73/176 runs passed (41%). No factor effect is distinguishable from zero.** With 1 seed, the 95% CI half-width is
about ±21 pp, so only effects of roughly 20 pp or more could have shown up. The pilot did its real job, which was to
find harness and task problems.

## Success effects
The model is a binomial GLM with task fixed effects. It uses 144 runs from 9 tasks; api-rename and shard-merge are
dropped because they passed 0%.

| term | aliases | effect (pp) | 95% CI | p |
|---|---|---|---|---|
| E Ralph loop | — | +17 | [−5, +36] | 0.13 |
| BD | BD = CE = FG | +17 | [−5, +36] | 0.13 |
| C planning file | — | +12 | [−9, +32] | 0.27 |
| B offload | — | +12 | [−10, +32] | 0.28 |
| F subagents | — | −12 | [−32, +9] | 0.28 |
| D self-verify | — | −11 | [−31, +10] | 0.31 |
| G skills disclosure | — | −7 | [−28, +14] | 0.51 |
| A compaction | — | −2 | [−23, +18] | 0.82 |

- **Two-factor-interaction (2FI) chains:** apart from BD, every chain is under ±8 pp.
- **Identical rows are expected:** E and BD have the same estimate, and so do A and AC. Each pair splits the
  successes identically (E and BD 40/33; A and AC 36/37). With an orthogonal design, those splits are the sufficient
  statistics of the logistic fit, so the estimates coincide. The design matrix itself has full rank.

## Secondary effects
These are OLS fits on log1p of the metric; CIs are 95%.
- **A (query-aware compaction):** −39% tokens [−53, −20] and −26% steps [−37, −15]. This is the clearest result: it
  is cheaper at no detectable cost in success.
- **C (planning file):** +41% tokens [+7, +84] and +23% steps [+6, +42], with no detectable success gain.
- **Wall time is not reported.** A+ runs ran mostly during heavy throttling, so wall time is confounded.

## Why runs failed
The table below is the outcome by success, over all 176 runs.

| outcome | pass | fail |
|---|---|---|
| end_turn | 32 | 22 |
| max_steps | 37 | 32 |
| max_tokens | 4 | 49 |

- **Truncation is the largest cause of failure.** 49 of 103 failures (48%) are replies cut off at the 4,096-token
  output cap, which ended the run.
  - They cluster in rotate-script (15/15 failures), ledger-spec (14/15) and config-migration (12/12).
  - This is a harness limit, not a factor effect.
- **max_steps does not mean failure:** 37 runs passed while hitting max_steps, because the work was done and the
  final turn simply never came.
- **api-rename (0/16):** 15 runs hit max_steps. 120 files do not fit in 30 steps.
- **shard-merge (0/16):** this was a wording bug in the task.
  - Agents got the right event and skipped counts.
  - They wrote *lists of keys* for `live` and `deleted`, because the spec said `<live keys>` while the check
    wanted counts.
- **repo-bugs (15/16):** close to a ceiling, so it carries almost no information.

## Task pass rates
| task | pass rate |
|---|---|
| repo-bugs | .94 |
| sql-report | .81 |
| pipeline-chain | .75 |
| service-audit | .69 |
| sales-cleaning | .56 |
| log-incident | .44 |
| config-migration | .25 |
| ledger-spec | .06 |
| rotate-script | .06 |
| api-rename | 0 |
| shard-merge | 0 |

## What changed because of this
These changes are in the same PR:
- **Truncation:** a truncated reply now gets a continue nudge instead of ending the run.
- **Rate limits:** 429 backoff is jittered and capped at 300 s.
- **shard-merge:** the spec is fixed to ask for counts.
- **api-rename:** cut to 32 files.
- **repo-bugs:** made harder with two extra hidden spec points.
- **Main run:** pre-registered at 4 seeds (`docs/prereg.md`).

The main run is therefore **not poolable** with this pilot.
