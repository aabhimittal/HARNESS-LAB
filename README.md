# HARNESS-LAB

Which harness component actually earns its keep? See [SPEC.md](SPEC.md).

## Status

| Milestone | State |
|---|---|
| M0 harness, Docker sandbox, JSONL traces | done |
| M1 seven middlewares, each with tests that its toggle changes behavior | done |
| M2 design matrix generator, alias structure, fold-over, power calculator | done |
| Experiment runner over configs × tasks × seeds, analysis, effect cards | done; tested on oracle runs and planted-effect synthetic data |
| M3 pilot (176 runs, 1 seed) | done: [docs/pilot-summary.md](docs/pilot-summary.md) |
| M4 main run (704 runs, 4 seeds, pre-registered) | done: [docs/main-results.md](docs/main-results.md) |
| M5 cross-model (Claude) | not started: needs API credits |

## Results (M4 main run)

**Model:** Nemotron-3.5-Lightning via NVIDIA NIM, **not Claude**. **Design:** 2<sup>7−3</sup> Resolution IV design
(E=BCD, F=ABC, G=ACD), 16 configs × 11 hard tasks × 4 seeds = **704 runs**, 0 errors, `max_steps=40`.
Pre-registration: [docs/prereg.md](docs/prereg.md). Full analysis: [docs/main-results.md](docs/main-results.md).
Plain-language explainer: [Hugging Face Space](https://huggingface.co/spaces/abhimittal/harness-lab)
(source in `site/index.html`, also deployed to GitHub Pages).

**479/704 runs passed (68%). No main effect on success survives the pre-registered Holm correction.**
The 95% CI half-width is about ±8.6 pp, so the run would have detected effects of roughly 9 pp or more.

| factor | success effect (pp) [95% CI] | p (Holm) | tokens % [95% CI] | steps % [95% CI] |
|---|---|---|---|---|
| A compaction | −7.6 [−16.2, +1.0] | 0.50 | −6 [−13, +2] | −2 [−6, +3] |
| B tool-output offload | +1.3 [−7.3, +9.9] | 1.0 | **−27 [−32, −21]** | +3 [−1, +8] |
| C planning file | +5.7 [−2.9, +14.3] | 0.96 | **+22 [+12, +32]** | **+11 [+6, +16]** |
| D self-verification hook | −1.2 [−9.8, +7.4] | 1.0 | **+36 [+26, +47]** | **+24 [+19, +30]** |
| E Ralph continuation loop | −2.2 [−10.8, +6.5] | 1.0 | **+25 [+15, +35]** | **+21 [+16, +27]** |
| F subagents | +4.3 [−4.4, +12.8] | 1.0 | +3 [−5, +11] | 0 [−4, +5] |
| G skills progressive disclosure | −9.3 [−17.8, −0.6] | 0.25 | **−24 [−30, −18]** | **−13 [−16, −9]** |

The success effects come from a binomial GLM with task fixed effects. The cost effects come from OLS on log1p with
task fixed effects; they are descriptive and not multiplicity-corrected. Bold marks a 95% CI that excludes zero.

**What it means**
- **On success, nothing shows up.** For this model on these tasks, none of the seven components moves success by
  9 pp or more.
  - G has a nominal p of 0.035, but one hit in seven tests is about what chance gives. It is a lead for a
    confirmatory test, not a finding.
  - The two-factor-interaction chains are all within ±3.5 pp. The pilot's +17 pp BD = CE = FG signal did not
    replicate.
- **On cost, the components differ clearly.**
  - **B (offload) is the clean win:** 27% fewer tokens with no sign of hurting success.
  - **D (self-verify) and E (Ralph loop) are clean losses:** 25–36% more tokens and 21–24% more steps for no
    success gain.
  - **G saves tokens and steps** but may cost success.
  - **A (compaction)** saved 39% of tokens in the pilot, but its saving is not distinguishable from zero here.
- **The step budget is the binding constraint.** 57% of runs hit 40 steps, and they account for 72% of failures.
  - Truncation no longer ends any run: 473 continue nudges, down from 53 truncated runs in the pilot.
  - api-rename passed 2/64, so it measures the step budget, not the harness.

**Caveats**
- The model is not Claude, so these results say nothing directly about Claude.
- Effects are measured under a 40-step ceiling.
- The container restarted six times, and the endpoint ran about 7× slower in the middle passes. Pass rate stayed
  within .63–.72 per pass, but factor levels are not balanced across passes.
- Details: [docs/main-results.md](docs/main-results.md#threats-to-validity).

## Usage

```bash
pip install -e '.[dev]'
pytest                                       # needs a running docker daemon; ~30s

python -m hlab.design                        # the 16 configs and their alias chains
python -m hlab.design power --tasks 20 40 80 --seeds 1 2 3   # minimum detectable effect table

python -m hlab.run --model oracle --tasks core -j 8          # sanity: every task solvable
python -m hlab.run --design --tasks core --seeds 2 -j 8 --model claude-haiku-5-5   # the experiment
python -m hlab.run --design --tasks core --seeds 2 -j 3 --model nim:nvidia/nemotron-3-ultra-550b-a55b  # open model via NVIDIA NIM (NVIDIA_API_KEY)
python -m hlab.report traces/ --out report/  # effects.csv + index.html + one effect card per factor
```

The runner skips runs whose trace already ends in `run_end`, so an interrupted sweep resumes. An API or infra
error ends the trace with `run_error` instead: the run is left out of the analysis and retried when you rerun the
same command. Before a sweep the runner makes one 1-token call, so a bad key or empty balance fails fast.

## Layout

- `hlab/core/`: the ReAct loop (`run_agent`), tools, and the `Middleware` hook points
  (`setup`, `before_model`, `after_tool`, `on_stop`).
- `hlab/middleware/`: the seven factors (`factors.py`) and the registry that turns a config into a stack.
- `hlab/sandbox/`: one throwaway container per run. No network, CPU, memory and pid limits, in-container
  timeouts, and host-side output caps.
- `hlab/tasks/`: `smoke.toml` (5 trivial tasks), `core.toml` (15 tasks) and `hard.toml` (11 long-horizon tasks:
  huge outputs, long specs with partial visible tests, many-part audits, chained failures). Capable open models
  solve about 14/15 of `core` at baseline, which leaves almost nothing for the analysis, so the pilot uses
  `hard`. Each task has `setup`, `check` (exit 0 = success) and a reference `solution`.
- `hlab/skills/`: the skill library factor G discloses.
- `hlab/design.py`, `hlab/analysis.py`, `hlab/report.py`: experiment design, effect estimation, effect cards.

Trace events: `run_start` (config, task, seed, model), `prompt`, `model`, `tool`, `compact`, `ralph_restart`,
`continue`, `sub_*` (subagent), `check`, `run_end` (success, outcome, steps, usage, wall time).
