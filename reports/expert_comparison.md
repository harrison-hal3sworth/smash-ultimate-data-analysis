# Experts vs tournament data

Generated 2026-11-29 15:03 by `src/10_expert_comparison.py`. Expert sources and caveats: `data/external/README.md`.

## A. Character strength vs the UltRank tier list (#4, May 2026)

Skill-adjusted strength per character, from 1,366,906 non-mirror games with both characters reported (rating gap + one strength per character; echo fighters pooled as on the tier list).

| Comparison | Rank correlation (Spearman) |
| --- | --- |
| Skill-adjusted strength vs tier list | **0.33** (95% event-bootstrap interval 0.26 to 0.39) |
| Raw win rate (no skill adjustment) vs tier list | 0.59 |
| Negative control: shuffled tier lists (95th percentile of 10,000) | 0.18 (real list beats it: p = 0.0013) |

**Agreement with each tier list** (same data strengths):

| Tier list | Rank correlation |
| --- | --- |
| list 1 (Feb 2023) | 0.21 |
| list 2 (Feb 2024) | 0.23 |
| list 3 (Feb 2025) | 0.30 |
| list 4 (May 2026) | 0.33 |

**By skill level** (tier lists describe top-level play):

| Games included | Games | Rank correlation (95% interval, 30 event bootstraps) |
| --- | --- | --- |
| all games | 1,366,906 | 0.33 (0.26 to 0.40) |
| weaker player in top half | 684,932 | 0.24 (0.15 to 0.32) |
| weaker player in top 10% | 136,964 | 0.28 (0.13 to 0.31) |
| weaker player in top 2% | 27,380 | 0.33 (0.15 to 0.42) |

**Why does adjusting for skill lower the agreement?** Three checks:

- Experts' top characters are played by stronger players: rank correlation 0.63 between tier placement and the average rating of a character's players. The adjustment moves exactly those characters down (rank correlation 0.57 between the size of the move and the players' average rating).
- 50% of all games are played by someone using that character in 90%+ of their games. For these players the rating *is* skill plus character, so adjusting for the rating also removes much of the character's effect.
- Counterpicks are not the explanation: game 1 only, before anyone switches (480,351 games), gives 0.27 adjusted and 0.54 raw.

So the two measures bracket the truth. Raw win rates overstate character effects (better players choose the characters experts rate highly) and rating-adjusted strengths understate them (ratings absorb the character). The agreement between experts and data lies between about 0.33 and 0.59; observational data cannot pin it down further without a skill measure that is independent of character choice.


**Where data and experts disagree.** Each character's strength is compared with what its tier-list score predicts (straight-line fit), in units of its bootstrap standard error; p-values are adjusted for testing all 82 characters (Benjamini-Hochberg, q < 0.05). 24 characters do better in the data than their tier placement suggests and 24 do worse; the other 34 are consistent with the experts.

*Stronger in the data than experts rate:*

| Character | Expert rank | Data rank (95% interval) | Games | q |
| --- | --- | --- | --- | --- |
| Kazuya | 7 | 1 (1-3) | 60,761 | 0 |
| Min Min | 6 | 2 (1-3) | 40,653 | 0 |
| Steve | 1 | 3 (1-3) | 66,213 | 0 |
| Wii Fit Trainer | 58 | 9 (5-19) | 30,932 | 0 |
| King Dedede | 78 | 21 (12-31) | 29,622 | 0 |
| Terry | 35 | 8 (5-15) | 40,966 | 0 |
| Bowser Jr. | 62 | 10 (4-21) | 24,635 | 0 |
| Luigi | 10 | 4 (4-8) | 48,957 | 0 |
| Zelda | 73 | 19 (9-31) | 28,841 | 0 |
| Pac-Man | 40 | 7 (4-18) | 32,983 | 0 |
| Little Mac | 81 | 30 (18-40) | 30,777 | 0 |
| Lucas | 57 | 17 (8-30) | 32,128 | 0 |
| Ken | 38 | 5 (4-15) | 18,006 | 0 |
| Greninja | 34 | 13 (7-22) | 43,219 | 3e-05 |
| Snake | 3 | 6 (4-12) | 75,293 | 0.00011 |
| Zero Suit Samus | 39 | 16 (8-27) | 35,392 | 0.00017 |
| Banjo & Kazooie | 61 | 24 (9-38) | 18,403 | 0.00048 |
| Duck Hunt | 54 | 14 (4-31) | 11,638 | 0.00265 |
| Ice Climbers | 45 | 12 (5-33) | 15,638 | 0.00741 |
| Pokémon Trainer | 36 | 29 (20-39) | 53,082 | 0.0369 |
| Isabelle | 55 | 31 (14-49) | 16,796 | 0.0382 |
| Inkling | 48 | 28 (15-45) | 28,721 | 0.0382 |
| Simon/Richter | 80 | 44 (22-57) | 14,992 | 0.0386 |
| Yoshi | 12 | 18 (11-28) | 58,296 | 0.0484 |

*Weaker in the data than experts rate:*

| Character | Expert rank | Data rank (95% interval) | Games | q |
| --- | --- | --- | --- | --- |
| Pyra/Mythra | 9 | 74 (66-78) | 56,666 | 0 |
| Cloud | 28 | 66 (61-73) | 65,210 | 0 |
| Marth | 74 | 82 (81-82) | 14,909 | 0 |
| Joker | 14 | 64 (58-72) | 66,430 | 0 |
| Lucina | 37 | 78 (72-80) | 28,167 | 0 |
| Kirby | 69 | 81 (78-81) | 22,304 | 0 |
| Sonic | 2 | 59 (44-69) | 35,061 | 0 |
| Roy | 20 | 61 (51-69) | 63,653 | 0 |
| Fox | 13 | 54 (43-61) | 52,324 | 0 |
| Pit/Dark Pit | 43 | 71 (62-77) | 30,430 | 1e-05 |
| Captain Falcon | 33 | 62 (53-70) | 52,348 | 4e-05 |
| Young Link | 42 | 69 (57-75) | 27,728 | 5e-05 |
| Corrin | 30 | 65 (52-75) | 27,835 | 0.00015 |
| Ganondorf | 82 | 80 (78-81) | 17,909 | 0.00017 |
| Sheik | 50 | 76 (61-79) | 18,732 | 0.00037 |
| Byleth | 51 | 70 (60-76) | 26,337 | 0.00159 |
| Samus/Dark Samus | 15 | 50 (39-61) | 39,590 | 0.00173 |
| Dr. Mario | 75 | 79 (71-80) | 14,458 | 0.0023 |
| Wolf | 24 | 46 (37-58) | 64,187 | 0.00615 |
| Mr. Game & Watch | 4 | 36 (22-49) | 47,883 | 0.0104 |
| Piranha Plant | 70 | 75 (61-79) | 16,011 | 0.0125 |
| Mega Man | 26 | 56 (41-69) | 23,063 | 0.0211 |
| Pichu | 47 | 67 (46-75) | 13,627 | 0.0454 |
| Sora | 27 | 47 (33-63) | 31,852 | 0.0499 |

Full table: `reports/tables/expert_character_comparison.csv`; figure: `reports/figures/expert_strength_vs_tier.png`.

## B. Matchups vs what the tier list implies

No expert matchup chart exists for Ultimate (see `data/external/README.md`), so each matchup is compared with the tier list's implication that the higher-ranked character should be favoured.

- Matchups with 100+ skill-adjusted games: **3,039** (median 345 games each).
- The higher-tier character is favoured by the data in **55%** of them (shuffled tier lists: 50% on average, 95th percentile 53%; p = 0.0030).
- Rank correlation between the tier-score gap and the data's matchup estimate: 0.17.
- Matchups whose tier-score gap is 2+ points: higher tier favoured in 58% of 1,644.
- 455 matchups differ from even after the false-discovery-rate correction; of those, the higher-tier character is the one favoured in **66%**.

**Clear exceptions** (154: the lower-tier character is significantly favoured, q < 0.05):

| Matchup | Favoured by the data | Higher-tier character's win % | Games | q |
| --- | --- | --- | --- | --- |
| Duck Hunt vs Samus/Dark Samus | Duck Hunt | 32.5% | 148 | 0.0041 |
| King Dedede vs Lucario | King Dedede | 32.6% | 113 | 0.021 |
| Joker vs Mii Gunner | Mii Gunner | 32.6% | 139 | 0.0059 |
| Ice Climbers vs Mario | Ice Climbers | 32.9% | 307 | 3.1e-06 |
| King K. Rool vs Marth | King K. Rool | 33.8% | 146 | 0.01 |
| Olimar vs Sonic | Olimar | 33.9% | 223 | 0.00026 |
| Falco vs Ice Climbers | Ice Climbers | 34.4% | 317 | 4.7e-05 |
| Diddy Kong vs Pac-Man | Pac-Man | 34.5% | 507 | 1.1e-07 |
| Donkey Kong vs Duck Hunt | Duck Hunt | 34.9% | 171 | 0.0053 |
| Ken vs Wolf | Ken | 35.0% | 491 | 7.8e-07 |
| Pac-Man vs Ryu | Pac-Man | 35.4% | 251 | 0.0014 |
| Ridley vs Shulk | Ridley | 35.4% | 187 | 0.0068 |
| Bowser Jr. vs Ridley | Bowser Jr. | 35.4% | 201 | 0.0043 |
| Dr. Mario vs Ganondorf | Ganondorf | 35.5% | 157 | 0.0096 |
| Duck Hunt vs Peach/Daisy | Duck Hunt | 35.6% | 166 | 0.011 |
| ... 139 more in `reports/tables/expert_matchups.csv` | | | | |

## C. Player ratings vs the UltRank Half Year 2026 ranking

UltRank ranks the world's top 150 players from 2025-12-16 to 2026-07-12. 72 of them appear in our US data in that period and 68 played 10+ US sets there.

- Rank correlation between UltRank's order and our ratings for those 68 players: **0.78**.
- UltRank top 50 with 10+ US sets: 31. Among all 5,757 players with 10+ US sets in the window, their median position in our ratings is 25, and 30 of them are in our top 100.

This is predictability evidence for the rating system: an independent, expert-curated ranking built mostly from major results worldwide largely agrees with ratings built from every US set.
