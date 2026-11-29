# Auto-seeder validation

Generated 2026-11-29 13:30. 49 events from 2026-01-01 onward, 9,818 entrants. Each event is seeded using only information from before it (ratings from before that week, a matchup model fitted on pre-2026 games, and each player's pre-2026 main). About 74% of entrants had a known main.

## Results

Mean over events, 95% bootstrap interval in brackets.

| method | seed vs placement (Spearman) | top-8 seeds in top 8 | sets won by better seed |
| --- | --- | --- | --- |
| organizer | 0.808 [0.743, 0.858] | 5.35 [5.00, 5.67] | 0.793 [0.766, 0.813] |
| ratings only | 0.729 [0.653, 0.795] | 5.16 [4.73, 5.55] | 0.773 [0.746, 0.795] |
| ratings + characters | 0.728 [0.645, 0.797] | 5.20 [4.78, 5.59] | 0.773 [0.747, 0.797] |
| + player-on-character | 0.733 [0.653, 0.804] | 5.20 [4.82, 5.57] | 0.774 [0.748, 0.797] |
| random | -0.001 [-0.007, 0.004] | 0.44 [0.38, 0.51] | 0.499 [0.498, 0.501] |

Best Spearman: **organizer**.

## Head-to-head

Per-event difference (first method minus second), with the number of events each way.

| comparison | Spearman difference | top-8 difference | set-accuracy difference |
| --- | --- | --- | --- |
| + player-on-character vs organizer | -0.075 [-0.131, -0.027]; better in 7, worse in 42 | -0.143 [-0.469, +0.164]; better in 11, worse in 12 | -0.019 [-0.040, -0.000]; better in 16, worse in 27 |
| ratings + characters vs organizer | -0.080 [-0.141, -0.033]; better in 7, worse in 42 | -0.143 [-0.429, +0.122]; better in 9, worse in 12 | -0.020 [-0.041, -0.002]; better in 18, worse in 30 |
| ratings only vs organizer | -0.079 [-0.137, -0.032]; better in 7, worse in 42 | -0.184 [-0.510, +0.102]; better in 7, worse in 11 | -0.020 [-0.040, -0.003]; better in 18, worse in 29 |
| ratings + characters vs ratings only | -0.001 [-0.005, +0.002]; better in 22, worse in 25 | +0.041 [-0.061, +0.163]; better in 5, worse in 3 | +0.000 [-0.002, +0.002]; better in 20, worse in 16 |
| + player-on-character vs ratings + characters | +0.005 [+0.002, +0.009]; better in 32, worse in 15 | +0.000 [-0.184, +0.184]; better in 8, worse in 9 | +0.001 [-0.002, +0.004]; better in 23, worse in 20 |

## Newcomers

Share of sets won by the better seed, split by whether a player with fewer than 5 prior sets was involved.

| sets | organizer | ratings only | ratings + characters | + player-on-character |
| --- | --- | --- | --- | --- |
| established players only | 0.815 | 0.821 | 0.82 | 0.82 |
| involves a newcomer | 0.783 | 0.636 | 0.636 | 0.645 |

![auto-seeder vs organizer](figures/seeding_vs_organizer.png)

## Reading these numbers

- **Placement favours the organizer.** The organizer's seeding decides the bracket, so it decides who meets whom and which placements are reachable. A seeding that was never used is judged against a bracket built on another seeding. Set accuracy is less affected than Spearman or top-8.
- **Organizers know things the data doesn't**: recent online results, regional reputation, players from outside the US data. Roughly matching them from tournament data alone shows the model has real competency.
- Per-event results: `reports/tables/seeding_per_event.csv`.