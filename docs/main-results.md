# M4 main run: Nemotron-3.5-Lightning, hard suite, 4 seeds

**Setup**
- **Model:** `nim:nvidia/nemotron-3.5-lightning-30b-a3b`. This is **not Claude**; nothing here transfers to Claude
  without a replication.
- **Design:** 2^(7−3) Resolution IV design (E=BCD, F=ABC, G=ACD), 16 configs × 11 hard tasks × 4 seeds = **704 runs**,
  as pre-registered in `docs/prereg.md`.
  - The generators cleanly separate every main effect from the two-factor interactions (2FIs).
  - Each 2FI is aliased with two others, so it is reported as a chain.
- **Harness:** the code merged in PR #6 (`9e68bd7`).
  - Settings: `max_steps=40`, `max_tokens=4096`, truncation-continue nudges, `-j 4 --rpm 30` shared rate limiter.
- **Completion:** all 704 runs ended in `run_end`, with **0 `run_error`s**.
- **Data:** raw traces are on branch `claude/pilot-traces-backup` (`main-traces.tgz`, commit `9e32ad1`), not in this
  branch.
- **Interim looks:** none were taken. Monitoring tracked done and error counts only, as the prereg requires.

Factors: A compaction · B tool-output offload · C planning file · D self-verification hook · E Ralph continuation
loop · F subagents · G skills progressive disclosure.

## Headline
**479/704 runs passed (68%). No main effect survives the pre-registered Holm correction.**
- G (skills progressive disclosure) has a nominal p of 0.035, but its Holm-adjusted p is 0.25.
- The 95% CI half-width is about ±8.6 pp. The run could therefore detect effects of roughly 9 pp or more, and none of
  the seven factors moves success by that much for this model on this suite.

## Primary endpoint: success
Model: a binomial GLM with task fixed effects, fitted on all 704 runs from 11 tasks. No task was all-pass or
all-fail, so none was dropped. Effects are high-vs-low differences in percentage points for a task of average
difficulty.

| term | aliases | effect (pp) | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|
| G skills disclosure | — | −9.3 | [−17.8, −0.6] | 0.035 | 0.25 |
| A compaction | — | −7.6 | [−16.2, +1.0] | 0.083 | 0.50 |
| C planning file | — | +5.7 | [−2.9, +14.3] | 0.19 | 0.96 |
| F subagents | — | +4.3 | [−4.4, +12.8] | 0.33 | 1.0 |
| E Ralph loop | — | −2.2 | [−10.8, +6.5] | 0.62 | 1.0 |
| B offload | — | +1.3 | [−7.3, +9.9] | 0.77 | 1.0 |
| D self-verify | — | −1.2 | [−9.8, +7.4] | 0.78 | 1.0 |

### 2FI alias chains (exploratory, no correction)
| chain | effect (pp) | 95% CI | p |
|---|---|---|---|
| BD = CE = FG | −3.4 | [−12.0, +5.2] | 0.43 |
| AF = BC = DE | −3.2 | [−11.8, +5.4] | 0.46 |
| AB = CF = EG | −1.9 | [−10.5, +6.7] | 0.66 |
| AC = BF = DG | −1.5 | [−10.1, +7.2] | 0.74 |
| AE = BG = DF | −0.4 | [−9.0, +8.2] | 0.93 |
| AD = CG = EF | +0.1 | [−8.5, +8.8] | 0.98 |
| AG = BE = CD | +0.1 | [−8.6, +8.7] | 0.99 |

- Every chain is within ±3.5 pp.
- The pilot's BD = CE = FG signal (+17 pp at 1 seed) did not replicate. It is now −3.4 pp, which suggests it was
  noise.

**Reading G honestly:** the direction (disclosing skills progressively *hurts*) and its size (~9 pp) are worth a
targeted follow-up. Under the pre-registered rule, however, it is not a finding. One nominally significant result in
seven tests is roughly what chance produces (expected false positives ≈ 0.35).

## Secondary endpoints: cost
These are OLS fits on log1p of each metric, with task fixed effects (`fit_secondary`). They are descriptive and not
multiplicity-corrected.

| factor | tokens % [95% CI] | steps % [95% CI] |
|---|---|---|
| A compaction | −6 [−13, +2] | −2 [−6, +3] |
| B offload | **−27 [−32, −21]** | +3 [−1, +8] |
| C planning file | **+22 [+12, +32]** | **+11 [+6, +16]** |
| D self-verify | **+36 [+26, +47]** | **+24 [+19, +30]** |
| E Ralph loop | **+25 [+15, +35]** | **+21 [+16, +27]** |
| F subagents | +3 [−5, +11] | 0 [−4, +5] |
| G skills disclosure | **−24 [−30, −18]** | **−13 [−16, −9]** |

**Main conclusions:**
- **B (offload) is the clear win:** it uses 27% fewer tokens at no detectable cost in success.
- **D and E are the clear losses:** they cost 25–36% more tokens and 21–24% more steps with no success gain.
  - Under a 40-step ceiling, the extra steps are partly self-defeating.
- **G saves tokens and steps** but may cost success. That fits a "quits earlier / sees less" mechanism.
- **A (compaction)** saved 39% of tokens in the pilot, but here its saving is not distinguishable from zero.
  - The pilot ran without truncation-continue and with 30 steps, so the two runs are not comparable. Still, A's
    pilot cost claim should be treated as unreplicated.
- **Wall time is not reported** because of the endpoint drift described under Threats to validity.

## Why runs failed
The table below is the outcome by success, over all 704 runs.

| outcome | pass | fail |
|---|---|---|
| end_turn | 241 | 63 |
| max_steps | 238 | 162 |

- **max_tokens no longer ends any run.** The pilot had 53 such runs; now 473 truncation nudges spread over 200 runs
  carried the work on.
- **max_steps is the binding constraint:** 400/704 runs (57%) hit it.
  - 162 of the 225 failures (72%) are max_steps runs, against 63 that ended on their own (end_turn).
  - The step-limit share is above the <50% re-validation target, which was missed and accepted before launch.
  - So the 40-step ceiling still caps success on the long tasks, and factors that add steps (C, D, E) are penalised by
    it.

| task | pass rate | truncation nudges / run | hit max_steps |
|---|---|---|---|
| repo-bugs | .97 | 0.0 | 34% |
| shard-merge | .97 | 0.0 | 27% |
| sql-report | .91 | 0.0 | 36% |
| service-audit | .86 | 0.5 | 53% |
| pipeline-chain | .83 | 0.0 | 34% |
| sales-cleaning | .73 | 0.1 | 48% |
| config-migration | .66 | 2.4 | 88% |
| rotate-script | .66 | 2.7 | 91% |
| log-incident | .47 | 0.0 | 41% |
| ledger-spec | .41 | 1.2 | 88% |
| api-rename | .03 | 0.3 | 86% |

- **Fixes that worked:**
  - shard-merge went from 0 to .97 after the spec fix.
  - rotate-script went from .06 to .66 and config-migration from .25 to .66, after truncation-continue.
- **api-rename** is still near zero (2/64) even at 12 files. Agents run out of steps, so the task measures the step
  budget rather than the harness.
- **repo-bugs and shard-merge** are near the ceiling and carry little information about factor effects.

## Threats to validity
- **Model:** the model is Nemotron-3.5-Lightning, a small MoE model, not Claude. Effects of harness features very
  likely depend on the model.
- **Step ceiling:** with 40 steps, 57% of runs hit the limit.
  - Effects are "effect under a 40-step budget", not the effect of the feature on its own.
- **Time confounds:** the container restarted six times. Each restart killed the runner, and the in-flight runs were
  re-run from scratch.

  | pass | runs finished | median s/step | pass rate |
  |---|---|---|---|
  | 1 (12-14) | 305 | 7.5 | .69 |
  | 2 (12-16 15:44) | 89 | 50.4 | .72 |
  | 3 (12-17 03:17) | 175 | 55.9 | .63 |
  | 4 (12-18 00:01) | 0 | — | — |
  | 5 (12-18 06:10) | 1 | 43.2 | — |
  | 6 (12-18 06:45) | 19 | 58.4 | .68 |
  | 7 (12-19 06:31) | 115 | 7.6 | .71 |

  - Restart gaps:
    - 12-14 23:55 → 12-16 15:44
    - 12-17 ~00:25 → 03:17
    - 12-17 ~23:59 → 12-18 00:01
    - 12-18 ~00:05 → 06:10
    - 12-18 ~06:37 → 06:45
    - 12-18 ~09:20 → 12-19 06:31
  - **The endpoint slowed about 7×** (from ~7.5 to ~50 s per step) in passes 2–6, then recovered in pass 7.
  - Pass rate stays within .63–.72 across passes. This argues against a large drift in model behaviour. It cannot
    rule out a silent model swap behind the endpoint.
  - **Factor levels are not balanced across passes.** Run order follows the runner's queue, so, for example, pass 7
    is 88 A+ vs 27 A− runs. A time-varying endpoint could therefore leak into the A estimate.
  - A per-pass block term was not in the prereg and is not fitted here.
- **Shared tasks:** the 11 tasks are fixed effects. The results generalise to these tasks, not to coding agents in
  general.

## What this suggests next
1. Before adding more seeds, **raise `max_steps`** (e.g. 60), or drop api-rename, so the step ceiling stops dominating.
   Then re-test C, D and E, whose costs show up mainly as steps.
2. Run **a confirmatory test of G alone** (G+ vs G−, more seeds, pre-registered one-sided). This would show whether
   the −9 pp is real.
3. Adopt **B (offload) as the default.** It is the only factor with a large, clean cost saving and no sign of hurting
   success.
4. **Replicate on a Claude model** once API credits are available. This is the question the harness was built for.

Full report: `report/main/index.html` (per-factor pages in `report/main/factor_*.html`, numbers in
`report/main/effects.csv`).
