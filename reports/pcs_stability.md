# PCS stability and predictability of the character results

Generated 2026-11-29 14:46 by `src/11_pcs_stability.py`. Character strength = skill-adjusted log-odds per game (see `src/pcs.py`).

## 1. Stability to cleaning judgment calls

Every cleaning choice is an argument of `clean.load_clean()` (defaults = main analysis). All 32 combinations of the five alternatives were re-run from the raw tables.

**One call changed at a time:**

| Judgment call (default -> alternative) | Games | Ranking vs main analysis | Agreement with experts | Held-out gain from characters |
| --- | --- | --- | --- | --- |
| None (main analysis) | 1,366,906 | 1.00 | 0.33 | 0.0008 |
| Events kept: 32+ entrants -> 64+ | 410,002 | 0.87 | 0.47 | -0.0000 |
| Years: all -> after final patch (Dec 2021) | 1,245,281 | 0.96 | 0.20 | 0.0008 |
| Events: all -> 80%+ of sets report characters | 987,499 | 0.96 | 0.36 | 0.0008 |
| Sets: partial character reports kept -> only fully reported | 1,363,175 | 1.00 | 0.33 | 0.0008 |
| Bad game numbers: drop the set -> drop only the game | 1,366,953 | 1.00 | 0.33 | 0.0008 |

**All 32 combinations:** ranking vs main analysis 0.78 to 1.00 (median 0.90); agreement with experts 0.20 to 0.47 (median 0.31); held-out gain from characters -0.0000 to 0.0009, above zero in 28 of 32. Full grid: `reports/tables/pcs_judgment_calls.csv`.

## 2. Stability to algorithm choices

| Method | Ranking vs main analysis | Agreement with experts | Top 5 |
| --- | --- | --- | --- |
| Raw win rate (no skill adjustment) | 0.69 | 0.59 | Snake, Steve, R.O.B., Kazuya, Min Min |
| Ridge, penalty 1 | 1.00 | 0.33 | Kazuya, Min Min, Steve, Luigi, Ken |
| Ridge, penalty 10 (main PCS analysis) | 1.00 | 0.33 | Kazuya, Min Min, Steve, Luigi, Ken |
| Ridge, penalty 100 | 1.00 | 0.33 | Kazuya, Min Min, Steve, Luigi, Snake |
| Ridge, each player capped at 50 games per character | 0.85 | 0.38 | Min Min, Steve, Kazuya, Olimar, Snake |
| Ridge, each player capped at 20 games per character | 0.74 | 0.34 | Min Min, Steve, Kazuya, Mii Gunner, Olimar |
| Main step-05 model (with matchup + player-on-character terms) | 0.90 | 0.40 | Steve, Min Min, Kazuya, Snake, Olimar |
| Game 1 only (characters chosen before any counterpick) | 0.95 | 0.27 | Min Min, Steve, Kazuya, Pac-Man, Ken |
| Only games between multi-character players (17,637 players) | 0.60 | 0.08 | Min Min, Steve, Ken, Kazuya, Ryu |
| Skill = plain Elo instead of Glicko-2 | 0.98 | 0.28 | Min Min, Steve, Kazuya, Luigi, Ken |
| Skill = a fitted term per player (16,888 players) instead of ratings | 0.88 | 0.19 | Min Min, Steve, Kazuya, Snake, Ken |

## 3. Stability to data perturbations (event bootstrap)

100 datasets made by resampling whole events (step 10). Median agreement between two bootstrap rankings: 0.93. Median width of a character's 95% rank interval: 21 places (widest 50). Characters in the data's top 10 in at least half of the bootstrap samples: Luigi (100%), Kazuya (100%), Steve (100%), Min Min (100%), Snake (90%), Ken (81%), Terry (80%), Pac-Man (76%), Wii Fit Trainer (56%).

## 4. Representativeness: which sets report characters?

| | Sets without characters | Sets with characters |
| --- | --- | --- |
| Sets | 2,292,709 | 491,283 |
| Mean player rating | 1332 | 1384 |
| Median event size | 57 | 45 |
| Share from 2024 on | 18% | 70% |
| Both players 10+ earlier sets | 60% | 76% |
| Higher-rated player wins | 75.2% | 76.2% |

**Same rating gap, same outcome?** Share of sets won by the higher-rated player, both players established:

| Rating gap | Without characters | With characters | Sets with characters |
| --- | --- | --- | --- |
| (-0.001, 50.0] | 54.3% | 54.2% | 50,328 |
| (50.0, 100.0] | 63.2% | 62.4% | 48,457 |
| (100.0, 200.0] | 74.0% | 72.8% | 85,384 |
| (200.0, 400.0] | 87.8% | 86.6% | 111,456 |
| (400.0, 5000.0] | 97.4% | 97.0% | 79,376 |

If reporting depended on who won, the favourite's win rate would differ between the two columns at the same rating gap.

## 5. Predictability

- **Over time:** strengths fitted on 2024 games vs strengths fitted on 2025 games: rank correlation **0.62**. Using 2024 strengths to predict 345,019 games in 2025: log loss 0.5671 (ratings only) -> 0.5671, accuracy 0.699 -> 0.699.
- **Against experts by year:** 2024 strengths vs tier list 0.13; 2025 strengths 0.24.
- **Negative control:** with characters shuffled across games, the held-out gain from characters is -0.00004 on average over 5 shuffles (range -0.00006 to -0.00002), against 0.0008 with the real characters.
