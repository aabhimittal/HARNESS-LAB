# HARNESS-LAB — which harness component actually earns its keep?

## 1. Thesis

"Agent = model + harness", and harness changes alone can move benchmark rankings dramatically. But nobody publishes component-level causal attribution: how much does compaction strategy, a planning file, a self-verification hook or a Ralph loop contribute, and which components interact? HARNESS-LAB is a modular harness plus a fractional factorial experiment design that answers that with effect sizes and confidence intervals.

Analogy: a Formula 1 team's wind tunnel. You don't redesign the whole car and hope; you change one wing element at a time (or in a designed combination) and measure the downforce each change buys.

## 2. Why now

- LangChain reports moving its coding agent from Top 30 to Top 5 on Terminal-Bench 2.0 by changing only the harness, and notes the same frontier model scores very differently across harnesses (https://www.langchain.com/blog/the-anatomy-of-an-agent-harness).
- The same post names "agents that analyze their own traces to identify and fix harness-level failure modes" as an open problem.
- Harness components are now well-defined enough to toggle: compaction, tool-output offloading, skills disclosure, planning files, verification hooks, Ralph loops, subagents.

## 3. Factors (each a toggle or small set of levels)

| Factor | Levels |
|---|---|
| A Compaction | summarize / query-aware keep |
| B Tool-output offload | off / head+tail with file offload |
| C Planning file | off / on |
| D Self-verification hook (run tests, loop on failure) | off / on |
| E Ralph continuation loop | off / on |
| F Subagents for independent subtasks | off / on |
| G Skills progressive disclosure | off / on |

## 4. Core method

- 7 binary factors → full factorial 2^7 = 128 configs. Use a resolution IV fractional factorial 2^(7−3) = 16 configs: main effects are unconfounded with two-factor interactions.
- Response: task success (binary) per (config, task, seed). Fit a mixed-effects logistic model:
  `logit P(success) = β0 + Σ_j β_j x_j + Σ_{j<k} β_jk x_j x_k + u_task`
  with a random intercept per task (tasks differ in difficulty far more than configs do).
- Secondary responses: tokens, wall time, cost. Report effects with CIs; follow up with a full-factorial fold-over only on the factors that matter.

Power check before spending money: with T tasks, S seeds and 16 configs, estimate the minimum detectable effect on success rate; if it's larger than plausible effects, increase T rather than S.

## 5. Scope

- MVP: modular Python harness + 40-task subset (Terminal-Bench subset or a repo-specific suite) + one cheap model.
- v1: second model to test whether effects transfer across models (the co-training-with-harness question).
- Non-goals: beating leaderboards.

## 6. Architecture

```
harness core (ReAct loop) + middleware stack (each factor = a middleware with on/off)
        ▼
experiment runner (config matrix × tasks × seeds) in sandboxes (Docker)
        ▼
trace store (JSONL per run) ─▶ analysis (statsmodels mixed model) ─▶ effect cards (HTML)
```

"Effect card": one page per factor showing its main effect, top interactions, cost delta, and example traces where it helped and hurt.

## 7. Milestones

- **M0** Minimal harness with bash + file tools in Docker sandbox; deterministic task runner. Acceptance: 5 tasks run end to end with traces.
- **M1** All 7 middlewares implemented with tests that each toggle actually changes behavior.
- **M2** Design matrix generator + power calculator.
- **M3** Pilot run (16 configs × 10 tasks × 2 seeds); sanity-check variance.
- **M4** Full run + mixed-model analysis + effect cards.
- **M5** Cross-model transfer study.

## 8. Repo layout & stack

`hlab/ {core/, middleware/, sandbox/, tasks/, design/, analysis/, report/}`; Python, Docker, statsmodels, pandas.

## 9. Risks & honest weaknesses

- Cost: 16 × 40 × 3 = 1,920 agent runs; budget and choose the model accordingly.
- Your implementation of a component may be worse than a production one, so effects measure your variant.
- Task-set choice drives conclusions; report results per task category.

## 9b. Design decisions taken while building (M1–M2)

- **Design generators: E=BCD, F=ABC, G=ACD** (resolution IV). The textbook E=ABC aliases A×B with C×E. These
  generators put the six interactions most likely to be real in six different alias chains: D×E (verification ×
  Ralph), A×B, A×E, C×E, A×C and E×F.
- **Not all 21 two-factor interactions are estimable.** 16 configs give 15 contrasts: 7 main effects plus 7
  alias chains of three 2FIs each (and one chain of higher-order terms only). The model fits one term per chain
  and reports it as the sum of the chain, e.g. `AB = CF = EG`. To split a chain, fold over on one factor.
- **Fixed task effects instead of a random intercept.** statsmodels has no frequentist binomial mixed model.
  Because every task sees every config, a task fixed effect targets the same within-task effect, with ordinary
  Wald CIs. Tasks that always pass or always fail carry no within-task information and are dropped from the fit.
- **Factor A has no "off" level** (both levels are compaction strategies), so its effect is summarize vs
  query-aware keep, not compaction vs none. Below the threshold (60k estimated tokens) both levels are inert.
- **Compaction and Ralph never edit history in place.** Both restart a fresh conversation with a handoff, because
  current Claude models reject edited histories that replay thinking blocks.
- **Factor G "off" inlines every skill** (rather than giving no skills), so the factor isolates the disclosure
  mechanism, not access to the knowledge.
- **Factor D never runs the hidden task check.** It asks the model to verify its own work, so the grader never
  leaks into the agent.
- **One step budget for everything.** Subagent steps, verification rounds and Ralph restarts all count against
  `max_steps`, so loop factors can't win by buying extra compute.
- **Seeds are replicates, not sampling seeds.** Current Claude models reject `temperature`.
- **Open models are a methods pilot, not a result about Claude.** `OpenAIModel` drives the same loop through any
  OpenAI-compatible endpoint (NVIDIA NIM by default), translating the Anthropic-format history on each call. A
  harness effect measured on one model need not transfer to another (a factor × model interaction), so such runs
  validate the pipeline, task difficulty and costs; claims about Claude need M3/M4 on Claude (M5 tests transfer).
- **Compaction measures context with the API's own token count** (the larger of that and chars/4). chars/4
  undercounted dense data by ~2.5x, so in the first hard-suite scout compaction never fired even at 137k tokens.
- **Tool output cap is 30k chars, not 100k.** At 100k a single dense result (~68k tokens) exceeded the 60k
  compaction threshold by itself: compaction re-fired every step (thrash), which would have made A x B an
  artefact of the cap. With 30k, compaction fires only when context accumulates, as in real long sessions.
- **The pilot uses `hard.toml`.** Capable open models pass ~14/15 `core` tasks at baseline (ceiling); on
  `hard` they pass ~45-60%, and runs are long enough for offload and compaction to fire.
- **Power:** with τ (SD of a factor's effect across tasks) = 0.2, 40 tasks × 3 seeds detects about 8 pts at
  p0 = 0.5. At equal cost more tasks beat more seeds (80×1 < 40×2), because τ only shrinks with tasks.

## 10. Verify before building

Terminal-Bench task licensing and harness interface; sandbox resource limits; model pricing.
