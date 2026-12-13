# Pilot trace backup (data only — not for merging)

`traces-backup.tgz` is a snapshot of the `traces/` directory from the M3 pilot work, taken 2026-12-13 18:25 UTC, after the pilot completed:

- `traces/pilot/` — Nemotron-3.5-Lightning pilot, complete: 176/176 runs (73 pass)
- `traces/pilot-ultra/` — Nemotron-3-Ultra attempt, stopped by rate limits (20 runs)
- `traces/pilot-laguna/` — Laguna-XS attempt, stopped by rate limits (44 runs)
- `traces/scout/` — 3-model scout (9 runs)

Restore with `tar -xzf traces-backup.tgz` from the repository root. The runner skips runs whose trace already ends in `run_end`, so a restored pilot resumes where it stopped.
