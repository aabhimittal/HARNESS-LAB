# Main run pre-registration (M4)

Written before any main-run data exists. Change it only by appending a dated amendment.

## Question
Which of the 7 harness factors (A–G, see `hlab/middleware/__init__.py` FACTORS) change the success rate of an
agent on the `hard` suite?

## Model and harness
- **Model:** `nim:nvidia/nemotron-3.5-lightning-30b-a3b` via NVIDIA NIM. This is an open-weight model, not Claude.
  Effects may not transfer to other models.
- **Harness:** the commit that carries this document. It includes two fixes the pilot lacked:
  - A reply truncated at the output cap is nudged to continue instead of ending the run.
  - 429 backoff now has jitter and caps at 300 s.
- **Settings:** `max_steps=40` (see the amendment below), `max_tokens=4096`.

## Design
- 2^(7−3) Resolution IV fractional factorial (`hlab.design.fractional_factorial`; E=BCD, F=ABC, G=ACD).
- 16 configs × 11 tasks × **4 seeds = 704 runs**, run with `-j 4 --rpm <tuned>` (shared rate limiter).
- Main effects are clear of two-factor interactions (2FIs). The 2FIs are aliased in 7 chains: AB=CF=EG, AC=BF=DG,
  AD=CG=EF, AE=BG=DF, AF=BC=DE, AG=BE=CD, BD=CE=FG.
- Expected minimum detectable effect is about 10 pp. The pilot at 1 seed gave about ±20 pp.

## Analysis
- **Primary endpoint:** run success. The model is a binomial GLM with task fixed effects, fitted on main effects
  plus the 7 alias chains (`hlab.analysis.fit_success`).
- **Testing:** the 7 main effects are tested with a Holm correction at family-wise alpha 0.05 (`p_holm` in
  `fit_success`; the report colours main effects by it). Alias-chain terms are exploratory.
- **Secondary endpoints:** total tokens and steps, fitted as OLS on log1p (`hlab.analysis.fit_secondary`). These
  are descriptive only.
- **Excluded:** wall time, because it is confounded by API throttling, as the pilot showed.
- **Exclusions:**
  - Runs without `run_end` (API/infra errors) are retried until done and are never analysed as failures.
  - Tasks with 0% or 100% pass rates drop out of the GLM automatically and are reported.
- **Follow-up:** if an alias chain has p < 0.01, run a foldover on the factor it most plausibly involves
  (`hlab.design.foldover`) before claiming an interaction.

## Stopping
- **Stop condition:** all 704 runs end in `run_end`.
- **No interim looks:** no peeking at effects before completion. Monitoring counts of done, error and outcome is
  allowed.

## Amendment 1 (2026-12-14, before any main-run data)
Made after the 24-run validation mini-run (results on PR #6), not after any main-run data:
- **`max_steps` raised from 30 to 40.** With truncation fixed, 20 of 24 validation runs ended at 30 steps, so the
  step limit had become the main ceiling.
- **api-rename cut from 32 to 12 files.** It passed 0/4 at 32 files because agents edit file by file. Every snippet
  pattern is kept.
- **Holm correction and failure tags are now computed in code.** The tags are `outcome`, `nudges` and
  `hit_max_steps`.
- **A shared rate limiter (`--rpm`) is added.** It is purely an infrastructure change.
