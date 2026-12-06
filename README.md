# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dita-nih/roblox-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dita-nih/roblox-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A ranking program for make.fun's "Undervisited Radar: Rank the Next Roblox
Breakout" bounty ($500 in USDC). Given one snapshot of Roblox games (total
visits, favorites, average session length, days since release, and the last
14 days of daily visits), it ranks the games below 25,000 total visits most
likely to pass 100,000 visits within the next 30 days.

## Approach

A logistic regression fitted on the 12 public practice snapshots, with the
weights hard-coded in `main.py`:

- **Sustained growth, not spikes.** The log-linear slope of daily visits
  (and its interactions with level, favorites share and session length)
  carries the signal; the spike feature (biggest day vs median day) is
  penalized, so a one-day spike that fades does not rank.
- **Staying power.** Favorites share and average session length modulate
  the growth signal — steady growers with loyal players break out far more
  often than look-alikes with weak retention.
- **New launches are special.** Games with only a few days of history get
  their own level / favorites / session terms, because a launch's first
  days behave differently from a steady grower's history.
- **Platform drift gate.** The established games' (≥25,000 visits) last-3
  days vs first-3 days cleanly separates the regimes: falling weeks
  (drift < 0.93) get an **empty list** — nothing breaks out — while viral
  weeks (drift ≥ 1.15) allow up to 10 picks instead of 6.

Leave-one-case-out on the 12 practice snapshots: 10/12 pass at bar 0.4
(mean score 0.63); all three no-breakout weeks score 1.00 via the empty
list. In-sample: 80/96 practice points (plus the 4-point ex1 case).

## Run it

```sh
python3 main.py <snapshot.in> <answer.out>
```

The grader runs `main.py` (Python 3.13, standard library only) once per test
case: it reads `/input/<id>.in` and writes `/output/<id>.out`. Pure stdlib,
fully deterministic — no randomness, no clock, no network — so two runs
always write identical bytes. Runs in well under the 2-second cap.
