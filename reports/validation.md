# Validation and robustness report

Generated 2026-11-29 20:03 from `data/processed` and `data/models`. Held-out period: sets from 2026-01-01.

| Check | Result | Value |
| --- | --- | --- |
| Raw Glicko-2 probabilities calibrated (mean error < 0.02) | pass | 0.019 |
| Recalibrated probabilities calibrated (mean error < 0.02) | pass | 0.008 (k = 1.16) |
| Results insensitive to Glicko tau (log-loss spread < 0.005) | pass | 0.00001 |
| Characters improve held-out predictions (bootstrap CI above 0) | pass | 0.0016 [0.0014, 0.0018] |
| Player-on-character term improves held-out predictions (bootstrap CI above 0) | pass | 0.0054 [0.0049, 0.0059] |
| Character ranking reproducible across random halves (Spearman > 0.8) | pass | 0.86 |

## 1. Rating calibration

Held-out sets (from 2026-01-01) grouped by the favourite's predicted chance. Raw Glicko-2 probabilities are **underconfident (favourites win more often than predicted)**: weighted mean error 0.019. Scaling the log-odds by k = 1.16, fitted only on the two years before the test period, brings the error to **0.008**. The dashboard is unaffected (its matchup model learns its own scale from the data); the auto-seeder should use the recalibrated probabilities.

| favourite's predicted chance | sets | raw predicted | raw observed | recal. predicted | recal. observed |
| --- | --- | --- | --- | --- | --- |
| 0.50-0.55 | 28209 | 0.518 | 0.542 | 0.517 | 0.541 |
| 0.55-0.60 | 20201 | 0.575 | 0.585 | 0.575 | 0.577 |
| 0.60-0.65 | 20633 | 0.625 | 0.629 | 0.625 | 0.610 |
| 0.65-0.70 | 21013 | 0.675 | 0.691 | 0.675 | 0.663 |
| 0.70-0.75 | 20197 | 0.725 | 0.738 | 0.725 | 0.713 |
| 0.75-0.80 | 20015 | 0.775 | 0.803 | 0.775 | 0.765 |
| 0.80-0.85 | 20509 | 0.825 | 0.854 | 0.825 | 0.819 |
| 0.85-0.90 | 21659 | 0.875 | 0.906 | 0.876 | 0.874 |
| 0.90-0.95 | 23188 | 0.925 | 0.952 | 0.926 | 0.928 |
| 0.95-1.00 | 26251 | 0.976 | 0.985 | 0.978 | 0.979 |

![calibration](figures/calibration.png)

## 2. Where the ratings work

Every prediction uses only ratings from before that week, so each year is out-of-sample. Early years are weaker because nobody has a rating history yet.

**By year (all sets):**

| year | sets | accuracy | log_loss |
| --- | --- | --- | --- |
| 2019 | 589125 | 0.675 | 0.554 |
| 2020 | 190288 | 0.661 | 0.546 |
| 2021 | 336030 | 0.746 | 0.498 |
| 2022 | 485982 | 0.756 | 0.479 |
| 2023 | 432169 | 0.765 | 0.468 |
| 2024 | 308228 | 0.763 | 0.468 |
| 2025 | 247698 | 0.768 | 0.462 |
| 2026 | 221875 | 0.763 | 0.466 |

**By event size (sets from 2026):**

| size_bucket | sets | accuracy | log_loss |
| --- | --- | --- | --- |
| 32-63 | 154248 | 0.759 | 0.473 |
| 64-127 | 38507 | 0.763 | 0.461 |
| 128-255 | 15573 | 0.760 | 0.455 |
| 256-511 | 4398 | 0.819 | 0.400 |
| 512-1023 | 4346 | 0.785 | 0.429 |
| 1024+ | 4803 | 0.816 | 0.402 |

**By player experience (sets from 2026):**

| prior sets (less experienced player) | sets | accuracy | log_loss |
| --- | --- | --- | --- |
| 0-4 | 45728 | 0.628 | 0.598 |
| 5-19 | 25830 | 0.829 | 0.381 |
| 20-99 | 53144 | 0.820 | 0.397 |
| 100+ | 97173 | 0.778 | 0.464 |

## 3. Glicko-2 sensitivity

Held-out accuracy for different volatility settings (the model uses tau = 0.5). Log-loss spread across settings: **0.00001**.

| tau | sets | accuracy | log_loss |
| --- | --- | --- | --- |
| 0.3 | 221875 | 0.7581 | 0.47150 |
| 0.5 | 221875 | 0.7582 | 0.47150 |
| 0.8 | 221875 | 0.7582 | 0.47151 |
| 1.2 | 221875 | 0.7582 | 0.47152 |

## 4. Do characters add predictive value?

Fit on games before 2026-01-01, scored on 356,011 later games from 1,991 events. Confidence interval from 500 bootstrap resamples of whole events.

| | log loss | accuracy |
| --- | --- | --- |
| ratings only | 0.5669 | 0.698 |
| ratings + characters | 0.5653 | 0.700 |
| ratings + characters + player-on-character | 0.5599 | 0.703 |

Log-loss gain from characters: **0.0016** (95% CI 0.0014 to 0.0018). The gain is small but reliably above zero.

Further gain from the player-on-character term (how familiar each player is with the character they picked, plus how much better or worse they do on it than on their other characters): **0.0054** (95% CI 0.0049 to 0.0059).

Games where a player is on a character that makes up under half of their earlier games (124,244 games, 35% of the test set), accuracy: ratings only 0.707, + characters 0.708, + player-on-character 0.713.

## 5. Is the character-strength ranking stable?

The skill-adjusted character strengths (the data-driven tier list) refitted on different slices of the data. High correlation between random halves means the ranking is not noise; a lower before/after-2025 correlation can reflect genuine meta change (patches ended in 2021, but play styles kept evolving).

| comparison | spearman | top10_overlap |
| --- | --- | --- |
| random half A vs half B (by event) | 0.86 | 6 / 10 |
| before 2025 vs 2025 onward | 0.70 | 5 / 10 |
| penalty 10/100 vs 100/1000 | 0.90 | 7 / 10 |

Full per-split strengths: `reports/tables/strengths_by_split.csv`.
