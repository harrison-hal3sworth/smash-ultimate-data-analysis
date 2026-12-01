# Codebook

Observational unit and meaning of every column in the tables the analysis uses. IDs are start.gg IDs.

## data/processed/sets.csv — one row per set (bracket match)

| Column | Meaning |
| --- | --- |
| event_id, tournament_id | start.gg event and tournament |
| set_id | start.gg set |
| round | Bracket round label as entered on start.gg (e.g. "Winners Round 1", "Grand Final") |
| status | complete, dq, bye_or_incomplete or unplayed (assigned in step 04) |
| p1_id, p2_id, p1_tag, p2_tag | The two players (player IDs are stable across tag changes) |
| winner_id | Player ID of the winner |
| display_score | Score string as shown on start.gg, e.g. "Ling 0 - BlitzLuigy 3" |
| total_games | start.gg's `totalGames` field: the maximum set length (5 for nearly every set), **not** the games played; use the score instead (`clean.games_played`) |
| n_games_reported, n_games_with_chars | Games reported, and reported with both characters |
| has_games, has_chars | Whether any game / any character data exists for the set |
| tournament_name, event_name | Names as entered by the organizer |
| date | Event start date (UTC) |
| state | US state of the venue |
| num_entrants | Entrants in the event |

## data/processed/games.csv — one row per game with both characters reported

| Column | Meaning |
| --- | --- |
| event_id, set_id, round | As in sets.csv |
| game_num | Game number within the set (1 = first game; sets are best of 3 or 5) |
| p1_id, p1_tag, p1_char, p2_id, p2_tag, p2_char | Players and the character each used (first selection) |
| stage | Stage name, when reported |
| winner_id | Winner of the game |
| p1_score, p2_score | Stocks/score fields when reported (often 0) |
| tournament_id, tournament_name, event_name, date, state, num_entrants | As in sets.csv |

Derived by `clean.py`: `year`, `size_bucket` (32-63, 64-127, ... entrants), `is_mirror` (same character),
`char_lo`/`char_hi` (matchup key in alphabetical order).

## data/models/ — built by step 05

| File | Unit | Columns |
| --- | --- | --- |
| players.csv | player | tag (current), first_date, last_date, last_event, sets (all time), state (most frequent), other_tags (past tags), sets_last_12m, rating, rd (rating deviation, uncertainty), volatility, sets_rated, rank (among players with 10+ sets in 12 months and RD <= 100) |
| ratings_current.csv | player | tag, rating, rd, rank, sets_last_12m |
| sets_rated.csv.gz | set | set_id, event_id, date, p1_id, p2_id, winner_id, p1_r/p2_r and p1_rd/p2_rd (Glicko-2 rating and RD going into the week of the set), p1_prior_sets/p2_prior_sets (sets played before), p1_won |
| usage.csv | player x character | window (last 12 months, or all time if no recent data), games, share |
| player_char.csv | player x character | games (all time), adj (player-on-character adjustment, log-odds) |
| char_strength.csv | character | strength_logit, win_pct_vs_average, rank (main matchup model) |
| matchup_matrix.csv | character x character | Win % of the row character against the column character between equal players |
| matchup_raw.csv | matchup (unordered pair) | char_lo, char_hi (alphabetical), games (non-mirror games observed), wins_lo (games won by char_lo); unadjusted, for the dashboard |
| expert_characters.csv | character | tier_entry (tier-list entry; echo fighters share one), tier_2026, expert_rank, data_rank with its 95% bootstrap interval (data_rank_lo, data_rank_hi), verdict (is the expert rank inside that interval?) — written by step 10 |
| matchup_model.json | model | beta (rating-gap coefficient), scale, experience_coef (familiarity), penalty, validation scores, characters, strength, interaction (matchup terms), games per matchup, newcomer_prior |

## data/external/ — expert data (see its README)

| File | Unit | Columns |
| --- | --- | --- |
| ultrank_tier_list.csv | tier-list entry (82) | rank_2026, character, score_2026, rank_list1_2023, rank_list2_2024, rank_list3_2025 |
| ultrank_half_year_2026.csv | player (150) | rank, tag, country |

## Scales

- **Ratings** are Glicko-2 on the familiar 1500/350 scale. Only differences matter; a 100-point gap between two
  settled players is roughly a 64% chance for the higher-rated player to win a set.
- **Log-odds** (strength, matchup terms, adjustments): 0 = no effect; +0.1 is about +2.5 percentage points of game
  win chance near 50%.
