# Judgment calls and PCS documentation

A record of every choice in the analysis that could reasonably have been made differently (Veridical Data
Science, ch. 2-3 and 5), the alternatives, and whether the conclusions depend on it. "Checked" points to where
the alternative was actually run.

## Problem formulation

| Choice | Made | Alternatives | Why | Checked |
| --- | --- | --- | --- | --- |
| Expert source for character strength | UltRank tier list #4 (May 2026, 73-player panel) | Earlier UltRank lists; editorial lists (game8 etc.) | Official, panel-based, current | Agreement with lists #1-#3 (`reports/expert_comparison.md`): 0.21, 0.23, 0.30 vs 0.33 for #4 |
| Expert source for matchups | Tier-list-implied (higher tier should be favoured) | A community matchup chart | None exists for Ultimate (SmashWiki); the Luminosity results-based chart is data, not opinion, and is only published as images | Stated as a limitation |
| "Character strength" | Skill-adjusted log-odds per game | Raw win rate; matchup-weighted spread | The question asks for skill to be accounted for | Raw vs adjusted, with a diagnosis of why they differ (below) |
| Unit of analysis | Game | Set | Characters are recorded per game and can change within a set | Game-1-only version (no counterpicks) |

## Data collection (fixed by the pull; documented in `docs/data_collection.md`)

| Choice | Made | Consequence |
| --- | --- | --- |
| Region | US events only | Non-US players appear only at US events |
| Format | Offline singles, 32+ entrants, played | No locals under 32, no online play |
| Characters | As self-reported on start.gg (first selection per game) | 17.6% of sets; mostly 2024-2026 and small events |

## Cleaning (`clean.load_clean()` arguments; all 32 combinations re-run in `reports/pcs_stability.md`)

| Choice | Default | Alternative | Effect on the character ranking (rank corr. with main) | Effect on agreement with experts |
| --- | --- | --- | --- | --- |
| Smallest events | 32+ entrants | 64+ | 0.87 | 0.33 -> **0.47** (bigger, stronger fields agree more) |
| Balance era | All years (2019-2026) | After the final patch, Dec 2 2021 on | 0.96 | 0.33 -> **0.20** |
| Events by reporting | All | Only events where 80%+ of sets report characters | 0.96 | 0.33 -> 0.36 |
| Partial character reports | Kept | Only fully reported sets | 1.00 | 0.33 (99.7% of sets are fully reported) |
| Impossible game numbers | Drop the whole set | Drop only the bad game | 1.00 | 0.33 |
| Echo fighters | Pooled as on the tier list | Separate | n/a | Needed to compare like with like |
| "Random Character" picks | Dropped | Kept as a character | n/a | Not a real character |

Across all 32 combinations: ranking 0.78-1.00 (median 0.90), agreement with experts 0.20-0.47 (median 0.31).

## Preprocessing and modelling

| Choice | Default | Alternatives | Effect (rank corr. with main / agreement with experts) | Checked |
| --- | --- | --- | --- | --- |
| Skill measure | Glicko-2 rating going into the week | Plain Elo; a fitted term per player | 0.98 / 0.28; 0.88 / 0.19 | `pcs_stability.md` §2 |
| Ridge penalty on strengths | 10 | 1, 100 | 1.00 / 0.33 for both | §2 |
| Weight per player | Every game counts once | Cap each player at 50 or 20 games per character | 0.85 / 0.38; 0.74 / 0.34 | §2 |
| Model terms | Strengths only (PCS analysis) | Main step-05 model with matchup + player-on-character terms | 0.90 / 0.40 | §2 |
| Counterpicks | All games | Game 1 only | 0.95 / 0.27 | §2 |
| Players | All | Only games between multi-character players | 0.60 / 0.08 | §2 |
| Glicko-2 volatility (tau) | 0.5 | 0.3-1.2 | Held-out log loss spread 0.00001 | `reports/validation.md` |
| Newcomer starting rating | Learned from first-event results (before July 2025) | Everyone at 1500 | 2026 accuracy 75.8% -> 76.2% | `data/models/model_report.txt` |
| Main-model penalties | Chosen on 2026 hold-out | 4 character and 4 player-on-character settings | Log loss 0.5656-0.5662 (characters) | `model_report.txt` |
| Sufficient games per matchup | 100 | | Matchups below it are not tested | `expert_comparison.md` §B |

## Evaluation

| Choice | Made | Why |
| --- | --- | --- |
| Data split | Time-based: fit before 2026, test on 2026 | Mirrors the real use (predicting future events); no future information leaks into ratings |
| Uncertainty | Bootstrap over whole events (100 replicates) | Games within an event are not independent |
| Multiple testing | Benjamini-Hochberg false discovery rate, q < 0.05 | 82 characters and 3,039 matchups are tested |
| Agreement measure | Spearman rank correlation | Tier lists are rankings; robust to the scale of strength |
| Negative controls | Shuffled tier lists; shuffled characters | Shows the agreement and the predictive gain are not artefacts of the method |

## The judgment call that matters most

**Adjusting for skill with ratings.** Experts' top characters are mostly played by strong players (rank correlation
0.63 between tier placement and the average rating of a character's players), and half of all games are played by
someone on their 90%+ character, whose rating already contains the character's strength. Raw win rates therefore
overstate character effects and rating-adjusted strengths understate them: agreement with the experts is 0.59 raw
and 0.33 adjusted. Observational data cannot separate the two further without a measure of skill that does not
depend on character choice. The conclusions are reported as this range, not as one number.

## Errors found and fixed during the PCS checks

- start.gg's `total_games` field is the maximum set length (5), not games played; the "fully reported sets" filter
  first used it and kept only 15% of games. It now parses the score (`clean.games_played`), test added.
- The strengths-only model was first described as agreeing ~0.99 with the main model; measured, it is 0.90.
