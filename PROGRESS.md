# PROGRESS

**Goal:** RL-ACRGNet v2 (`docs/OBJECTIVE.md`), done the `docs/WORKFLOW.md` way. Decisions, made and open: OBJECTIVE §8.

**State (2026-12-15):** 64 tests pass; GitHub main = b4fe13f; d311139 and 4277eae are local only. Kaggle:
- `chexreport-v2-full`: full run, seed 0, session 1 of 3 (X19), T4, from 8fc5332.
- `rl-acrgnet-r2gen`: done (X21); its `external.json` goes into session 2.
- `baselines-r2gen` v2: R2Gen + R2GenCMN on a CPU (X23), from 953c452.
- `baselines-chexagent` v3: full test set on a T4 (X27), since 07:23 UTC.
- `baselines-medgemma` v1: canary, 3 studies on a CPU (X28).
GPU quota: 26.87 h left at 2026-12-15 midday; refresh 2026-12-19 00:00 UTC. Two GPU sessions at most at once.
**Until the full run's 3 sessions finish, notebook changes stay additive and off by default.**

**Next:** `docs/TODO.md` (committed) holds every open item: runs in progress with their commands, what needs the
user, code not built, checks owed. Tick items there as they finish.

**Where things are recorded:** `docs/EXPERIMENTS.md` (X01–X28), `docs/TODO.md`, `docs/reports/`, `docs/METHOD_LOG.md` (M0–M31, F1–F12).
