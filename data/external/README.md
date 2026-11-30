# External expert data

Retrieved 2026-11-29 from SmashWiki (community wiki that mirrors the official UltRank releases).

## ultrank_tier_list.csv
UltRank official Super Smash Bros. Ultimate tier list #4 (released May 6, 2026; panel of 73 top players,
one ballot discarded, plus one combined Patreon ballot). `rank_2026` and `score_2026` are from list #4;
`rank_list1_2023` (Feb 24, 2023), `rank_list2_2024` (Feb 15, 2024) and `rank_list3_2025` (Feb 17, 2025)
are each character's rank on the earlier lists.
Source: https://www.ssbwiki.com/List_of_SSBU_tier_lists (comparison table and list #4 table).

Notes
- Echo fighters are combined as on the list: Peach/Daisy, Samus/Dark Samus, Pit/Dark Pit, Simon/Richter.
  Ryu/Ken and Marth/Lucina, Roy/Chrom are ranked separately.
- Ranks come from the page's comparison table (each list column is a full permutation of 1-82, which we
  check on load). Scores were transcribed from the list #4 table; ranks are the primary measure.
- `tier_2026` is the tier letter (S+, S-, A+, A, A-, B+, B-, C+, C-, D+, D-, E) read off the official graphic
  ("The 4th Official Tier List", shown on the Data slide of the PM pitch). The graphic's order was checked against
  `rank_2026` for all 82 characters and matches.

## ultrank_half_year_2026.csv
UltRank Half Year 2026 (UltRank 2026.1) player power ranking, top 150, covering Dec 16, 2025 to July 12, 2026.
Source: https://www.ssbwiki.com/UltRank_Half_Year_2026
Tags are as written on SmashWiki (romanized for Japanese players, e.g. Doramigi, acola); the matching to
start.gg players is done in src/10_expert_comparison.py.

## No expert matchup chart
The Smash community does not publish a unified matchup chart for Ultimate ("The Smash community no longer
produces unified matchup charts for any game", https://www.ssbwiki.com/Matchup). The results-based charts
from Luminosity (https://luminosity.gg/news/smash-ultimate-results-based-matchup-charts) are estimated from
tournament results (offline, post-patch, single-character sets between highly ranked players), not expert
opinion, so they do not answer the expert question; they were left out of scope. Matchups are therefore compared
with what the expert tier list implies (see the report).
