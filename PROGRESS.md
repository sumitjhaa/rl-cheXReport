# PROGRESS

**Goal:** RL-ACRGNet v2 (`docs/OBJECTIVE.md`), done the `docs/WORKFLOW.md` way. Decisions, made and open: OBJECTIVE §8.

**State (2026-12-15 15:10 IST):** 65 tests pass. GitHub main = 9de3efa; later commits are on `smallrl-study`, local.
Kaggle:
- `chexreport-v2-full`: full run, seed 0, session 1 of 3 (X19), T4, from 8fc5332, since 05:37 UTC.
- `baselines-r2gen` v2: R2Gen + R2GenCMN on a CPU (X23), from 953c452, since 06:01 UTC.
- Done: `rl-acrgnet-r2gen` (X21) and `baselines-chexagent` v3 (X27, 590 reports); both go into session 2.
- `baselines-medgemma` v3: canary passed (X28); the full test set waits for the quota refresh.
GPU quota: 20.39 h left at 09:35 UTC; session 1 needs ~8 more and session 2 ~12, so no other GPU run this week.
Refresh 2026-12-19 00:00 UTC. Two GPU sessions at most at once.
**Until the full run's 3 sessions finish, notebook changes stay additive and off by default.**

**Next:** `docs/TODO.md` holds every open item: runs in progress with their commands, what needs the user, code not
built, checks owed. Tick items there as they finish. In progress: pictures for every method in `docs/METHOD_LOG.md`
(asked 2026-12-15: a picture per method, right-floated when small, ASCII where it is clearer).

**Where things are recorded:** `docs/EXPERIMENTS.md` (X01–X28), `docs/TODO.md`, `docs/reports/`, `docs/METHOD_LOG.md` (M0–M31, F1–F12).
