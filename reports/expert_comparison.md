# Experts vs tournament data

Generated 2026-11-29 21:07 by `src/10_expert_comparison.py`. Expert sources and caveats: `data/external/README.md`.

## A. Character strength vs the UltRank tier list (#4, May 2026)

Skill-adjusted strength per character, from 1,412,988 non-mirror games with both characters reported (rating gap + one strength per character; echo fighters pooled as on the tier list).

| Comparison | Rank correlation (Spearman) |
| --- | --- |
| Skill-adjusted strength vs tier list | **0.33** (95% event-bootstrap interval 0.26 to 0.37) |
| Raw win rate (no skill adjustment) vs tier list | 0.58 |
| Negative control: shuffled tier lists (95th percentile of 10,000) | 0.18 (real list beats it: p = 0.0011) |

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
| all games | 1,412,988 | 0.33 (0.28 to 0.37) |
| weaker player in top half | 708,043 | 0.25 (0.12 to 0.30) |
| weaker player in top 10% | 141,597 | 0.26 (0.14 to 0.31) |
| weaker player in top 2% | 28,298 | 0.34 (0.21 to 0.38) |

**Why does adjusting for skill lower the agreement?** Three checks:

- Experts' top characters are played by stronger players: rank correlation 0.64 between tier placement and the average rating of a character's players. The adjustment moves exactly those characters down (rank correlation 0.57 between the size of the move and the players' average rating).
- 49% of all games are played by someone using that character in 90%+ of their games. For these players the rating *is* skill plus character, so adjusting for the rating also removes much of the character's effect.
- Counterpicks are not the explanation: game 1 only, before anyone switches (496,150 games), gives 0.26 adjusted and 0.53 raw.

So the two measures bracket the truth. Raw win rates overstate character effects (better players choose the characters experts rate highly) and rating-adjusted strengths understate them (ratings absorb the character). The agreement between experts and data lies between about 0.33 and 0.58; observational data cannot pin it down further without a skill measure that is independent of character choice.


**Where data and experts disagree.** Each character's strength is compared with what its tier-list score predicts (straight-line fit), in units of its bootstrap standard error; p-values are adjusted for testing all 82 characters (Benjamini-Hochberg, q < 0.05). 24 characters do better in the data than their tier placement suggests and 22 do worse; the other 36 are consistent with the experts.

*Stronger in the data than experts rate:*

| Character | Expert rank | Data rank (95% interval) | Games | q |
| --- | --- | --- | --- | --- |
| Kazuya | 7 | 1 (1-3) | 63,440 | 0 |
| Steve | 1 | 2 (1-3) | 68,845 | 0 |
| Min Min | 6 | 3 (1-3) | 42,265 | 0 |
| King Dedede | 78 | 21 (11-32) | 30,551 | 0 |
| Zelda | 73 | 19 (10-30) | 29,679 | 0 |
| Wii Fit Trainer | 58 | 10 (5-23) | 32,145 | 0 |
| Bowser Jr. | 62 | 11 (5-25) | 25,594 | 0 |
| Pac-Man | 40 | 9 (5-18) | 34,128 | 0 |
| Terry | 35 | 8 (5-17) | 42,430 | 0 |
| Luigi | 10 | 4 (4-8) | 50,794 | 0 |
| Lucas | 57 | 18 (8-32) | 33,401 | 0 |
| Little Mac | 81 | 34 (20-44) | 32,133 | 0 |
| Ken | 38 | 7 (4-18) | 18,467 | 6e-05 |
| Greninja | 34 | 14 (7-24) | 44,678 | 0.00021 |
| Zero Suit Samus | 39 | 16 (9-28) | 36,476 | 0.00044 |
| Snake | 3 | 5 (5-13) | 77,680 | 0.00068 |
| Banjo & Kazooie | 61 | 22 (9-39) | 19,224 | 0.00103 |
| Ice Climbers | 45 | 6 (4-30) | 16,304 | 0.00206 |
| Duck Hunt | 54 | 12 (4-31) | 12,081 | 0.00815 |
| Inkling | 48 | 30 (17-43) | 29,666 | 0.02 |
| Shulk | 32 | 17 (8-31) | 22,840 | 0.0211 |
| Pokémon Trainer | 36 | 27 (20-37) | 54,492 | 0.0296 |
| Yoshi | 12 | 20 (13-29) | 60,221 | 0.0435 |
| Simon/Richter | 80 | 45 (27-60) | 15,189 | 0.0498 |

*Weaker in the data than experts rate:*

| Character | Expert rank | Data rank (95% interval) | Games | q |
| --- | --- | --- | --- | --- |
| Pyra/Mythra | 9 | 74 (68-78) | 58,436 | 0 |
| Marth | 74 | 82 (82-82) | 15,289 | 0 |
| Kirby | 69 | 81 (79-81) | 23,331 | 0 |
| Joker | 14 | 65 (56-74) | 68,543 | 0 |
| Lucina | 37 | 78 (71-80) | 28,908 | 0 |
| Cloud | 28 | 66 (59-74) | 67,196 | 0 |
| Sonic | 2 | 60 (46-68) | 36,014 | 0 |
| Roy | 20 | 61 (52-68) | 65,541 | 0 |
| Fox | 13 | 55 (44-63) | 53,652 | 1e-05 |
| Captain Falcon | 33 | 62 (53-71) | 54,151 | 3e-05 |
| Pit/Dark Pit | 43 | 71 (58-76) | 31,329 | 4e-05 |
| Corrin | 30 | 64 (52-72) | 28,872 | 4e-05 |
| Ganondorf | 82 | 80 (77-81) | 18,428 | 8e-05 |
| Young Link | 42 | 68 (57-74) | 28,461 | 0.00021 |
| Samus/Dark Samus | 15 | 54 (40-63) | 40,754 | 0.00043 |
| Sheik | 50 | 76 (62-80) | 19,261 | 0.00061 |
| Dr. Mario | 75 | 79 (72-80) | 14,716 | 0.00184 |
| Byleth | 51 | 70 (58-77) | 27,171 | 0.00233 |
| Wolf | 24 | 46 (36-55) | 66,007 | 0.00258 |
| Mr. Game & Watch | 4 | 36 (24-47) | 49,578 | 0.00485 |
| Piranha Plant | 70 | 75 (63-79) | 16,630 | 0.0069 |
| Mega Man | 26 | 56 (41-66) | 23,968 | 0.0146 |

Full table: `reports/tables/expert_character_comparison.csv`; figure: `reports/figures/expert_strength_vs_tier.png`.

## B. Matchups vs what the tier list implies

No expert matchup chart exists for Ultimate (see `data/external/README.md`), so each matchup is compared with the tier list's implication that the higher-ranked character should be favoured.

- Matchups with 100+ skill-adjusted games: **3,058** (median 354 games each).
- The higher-tier character is favoured by the data in **56%** of them (shuffled tier lists: 50% on average, 95th percentile 53%; p = 0.0015).
- Rank correlation between the tier-score gap and the data's matchup estimate: 0.17.
- Matchups whose tier-score gap is 2+ points: higher tier favoured in 59% of 1,651.
- 483 matchups differ from even after the false-discovery-rate correction; of those, the higher-tier character is the one favoured in **66%**.

**Clear exceptions** (164: the lower-tier character is significantly favoured, q < 0.05):

| Matchup | Favoured by the data | Higher-tier character's win % | Games | q |
| --- | --- | --- | --- | --- |
| Duck Hunt vs Samus/Dark Samus | Duck Hunt | 32.8% | 150 | 0.0042 |
| Ice Climbers vs Mario | Ice Climbers | 32.8% | 309 | 2.2e-06 |
| King Dedede vs Lucario | King Dedede | 33.1% | 116 | 0.024 |
| Joker vs Mii Gunner | Mii Gunner | 33.5% | 141 | 0.0083 |
| King K. Rool vs Marth | King K. Rool | 33.6% | 151 | 0.0076 |
| Falco vs Ice Climbers | Ice Climbers | 33.7% | 334 | 9.3e-06 |
| Olimar vs Sonic | Olimar | 34.0% | 223 | 0.00024 |
| Diddy Kong vs Pac-Man | Pac-Man | 34.8% | 530 | 9.1e-08 |
| Jigglypuff vs Joker | Jigglypuff | 35.3% | 494 | 1.1e-06 |
| Dr. Mario vs Ganondorf | Ganondorf | 35.3% | 158 | 0.008 |
| Ike vs Isabelle | Ike | 35.3% | 153 | 0.014 |
| Ken vs Wolf | Ken | 35.4% | 499 | 1.2e-06 |
| Sheik vs Wii Fit Trainer | Wii Fit Trainer | 35.5% | 145 | 0.017 |
| Cloud vs Ken | Ken | 35.9% | 385 | 9e-05 |
| Ridley vs Shulk | Ridley | 36.0% | 196 | 0.0078 |
| ... 149 more in `reports/tables/expert_matchups.csv` | | | | |

## C. Player ratings vs the UltRank Half Year 2026 ranking

UltRank ranks the world's top 150 players from 2025-12-16 to 2026-07-12. 72 of them appear in our US data in that period and 67 played 10+ US sets there.

- Rank correlation between UltRank's order and our ratings for those 67 players: **0.78**.
- UltRank top 50 with 10+ US sets: 31. Among all 5,757 players with 10+ US sets in the window, their median position in our ratings is 25, and 30 of them are in our top 100.

This is predictability evidence for the rating system: an independent, expert-curated ranking built mostly from major results worldwide largely agrees with ratings built from every US set.
