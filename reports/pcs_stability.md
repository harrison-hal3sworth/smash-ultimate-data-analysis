# PCS stability and predictability of the character results

Generated 2026-11-29 21:37 by `src/11_pcs_stability.py`. Character strength = skill-adjusted log-odds per game (see `src/pcs.py`).

## 1. Stability to cleaning judgment calls

Every cleaning choice is an argument of `clean.load_clean()` (defaults = main analysis). All 32 combinations of the five alternatives were re-run from the raw tables.

**One call changed at a time:**

| Judgment call (default -> alternative) | Games | Ranking vs main analysis | Agreement with experts | Held-out gain from characters |
| --- | --- | --- | --- | --- |
| None (main analysis) | 1,412,988 | 1.00 | 0.33 | 0.0008 |
| Events kept: 32+ entrants -> 64+ | 420,091 | 0.86 | 0.47 | 0.0002 |
| Years: all -> after final patch (Dec 2021) | 1,291,363 | 0.97 | 0.20 | 0.0009 |
| Events: all -> 80%+ of sets report characters | 1,025,992 | 0.97 | 0.36 | 0.0008 |
| Sets: partial character reports kept -> only fully reported | 1,409,210 | 1.00 | 0.33 | 0.0008 |
| Bad game numbers: drop the set -> drop only the game | 1,413,035 | 1.00 | 0.33 | 0.0008 |

**All 32 combinations:** ranking vs main analysis 0.77 to 1.00 (median 0.90); agreement with experts 0.20 to 0.47 (median 0.31); held-out gain from characters 0.0002 to 0.0010, above zero in 32 of 32. Full grid: `reports/tables/pcs_judgment_calls.csv`.

## 2. Stability to algorithm choices

| Method | Ranking vs main analysis | Agreement with experts | Top 5 |
| --- | --- | --- | --- |
| Raw win rate (no skill adjustment) | 0.69 | 0.58 | Snake, Steve, R.O.B., Kazuya, Min Min |
| Ridge, penalty 1 | 1.00 | 0.33 | Kazuya, Steve, Min Min, Luigi, Snake |
| Ridge, penalty 10 (main PCS analysis) | 1.00 | 0.33 | Kazuya, Steve, Min Min, Luigi, Snake |
| Ridge, penalty 100 | 1.00 | 0.33 | Kazuya, Steve, Min Min, Luigi, Snake |
| Ridge, each player capped at 50 games per character | 0.84 | 0.38 | Min Min, Steve, Kazuya, Olimar, Snake |
| Ridge, each player capped at 20 games per character | 0.72 | 0.32 | Min Min, Steve, Mii Gunner, Kazuya, Olimar |
| Main step-05 model (with matchup + player-on-character terms) | 0.91 | 0.39 | Steve, Min Min, Kazuya, Snake, Olimar |
| Game 1 only (characters chosen before any counterpick) | 0.96 | 0.26 | Min Min, Steve, Kazuya, Pac-Man, Duck Hunt |
| Only games between multi-character players (18,038 players) | 0.61 | 0.10 | Min Min, Steve, Kazuya, Ken, Ryu |
| Skill = plain Elo instead of Glicko-2 | 0.98 | 0.27 | Steve, Min Min, Kazuya, Ice Climbers, Luigi |
| Skill = a fitted term per player (17,271 players) instead of ratings | 0.88 | 0.18 | Min Min, Steve, Kazuya, Snake, Ken |

## 3. Stability to data perturbations (event bootstrap)

100 datasets made by resampling whole events (step 10). Median agreement between two bootstrap rankings: 0.93. Median width of a character's 95% rank interval: 21 places (widest 51). Characters in the data's top 10 in at least half of the bootstrap samples: Luigi (100%), Kazuya (100%), Steve (100%), Min Min (100%), Snake (83%), Ken (72%), Terry (69%), Ice Climbers (67%), Pac-Man (62%).

## 4. Representativeness: which sets report characters?

| | Sets without characters | Sets with characters |
| --- | --- | --- |
| Sets | 2,303,860 | 507,535 |
| Mean player rating | 1332 | 1383 |
| Median event size | 57 | 45 |
| Share from 2024 on | 18% | 71% |
| Both players 10+ earlier sets | 60% | 76% |
| Higher-rated player wins | 75.2% | 76.2% |

**Same rating gap, same outcome?** Share of sets won by the higher-rated player, both players established:

| Rating gap | Without characters | With characters | Sets with characters |
| --- | --- | --- | --- |
| (-0.001, 50.0] | 54.3% | 54.3% | 51,839 |
| (50.0, 100.0] | 63.2% | 62.4% | 49,930 |
| (100.0, 200.0] | 74.0% | 72.8% | 88,099 |
| (200.0, 400.0] | 87.8% | 86.5% | 115,269 |
| (400.0, 5000.0] | 97.4% | 97.0% | 82,547 |

If reporting depended on who won, the favourite's win rate would differ between the two columns at the same rating gap.

## 5. Predictability

- **Over time:** strengths fitted on 2024 games vs strengths fitted on 2025 games: rank correlation **0.62**. Using 2024 strengths to predict 345,019 games in 2025: log loss 0.5671 (ratings only) -> 0.5671, accuracy 0.699 -> 0.699.
- **Against experts by year:** 2024 strengths vs tier list 0.13; 2025 strengths 0.24.
- **Negative control:** with characters shuffled across games, the held-out gain from characters is -0.00003 on average over 5 shuffles (range -0.00005 to -0.00002), against 0.0008 with the real characters.
