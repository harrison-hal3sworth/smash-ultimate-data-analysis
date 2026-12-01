# How the data was collected, and what that means for the results

## Source

Every tournament result comes from **start.gg**, the bracket platform most US Smash Ultimate events run on,
through its public GraphQL API (`src/data_pull.py`). start.gg is "live" data in the course's sense: organizers
keep correcting brackets after events, so the pipeline re-pulls recent months on each update (`src/update.py`).

What start.gg records is what tournament organizers (TOs) and players entered:

- **Sets** (who played whom, who won, the score) are recorded for essentially every bracket match, because the
  bracket cannot advance without them.
- **Games inside a set, and the characters used in each game,** are optional. They are entered by players
  reporting their own sets on start.gg or by TOs at stations. Most events skip them.

## Pipeline and filters

| Step | Script | What it keeps |
| --- | --- | --- |
| 01 | `01_pull_tournaments.py` | US tournaments with a Smash Ultimate event, month by month, Jan 2019 to today |
| 02 | `02_filter_events.py` | Offline events; singles only (roster size 1); 32+ entrants; already played; names without side-event words (doubles, crew, amateur, redemption, ladder, squad strike, 2v2, teams, low tier, arcadian) |
| 03 | `03_pull_sets.py` | Every set of every kept event, with games and character selections when reported |
| 04 | `04_build_dataset.py` | Flat tables; a set is "complete" if it has two entrants and a winner and is not a DQ |
| clean | `clean.py` | Completed sets; games from completed sets; duplicate games removed; sets with impossible game numbers removed; "Random Character" removed; games whose winner is not one of the two players removed |

Numbers at the last full build (`data/processed/audit.txt`): 27,013 events, 3,032,218 sets, of which 2,811,475
completed (194,770 DQs). 18.1% of completed sets report characters, giving 1,444,359 games with both characters.

## What the collection process implies

1. **Characters are reported for a minority of sets, and not at random.** Reporting rose from about 1% of sets in
   2019 to 57% in 2026, and is highest at small (32-63 entrant) events. The character results therefore describe
   mostly 2024-2026 events, weighted toward smaller events. `reports/pcs_stability.md` (section 4) checks whether
   reported sets differ in player skill or in outcomes at the same rating gap.
2. **Only US offline events with 32+ entrants.** Players from other regions appear only when they travel to US
   events; local weeklies under 32 entrants and online play are absent. Player ratings for non-US players are
   based on few sets.
3. **Self-reported characters.** A player who switches characters mid-game, or reports only their main, is recorded
   with the first selection for each game. Errors are possible but unverifiable.
4. **Pooled echo fighters.** For the expert comparison, characters the UltRank tier list ranks together (Peach and
   Daisy, Samus and Dark Samus, Pit and Dark Pit, Simon and Richter) are pooled.
5. **One balance era.** The final balance patch (13.0.1) shipped on December 1, 2021. Earlier games were played on
   slightly different versions of the characters; the stability analysis re-runs everything on post-patch games only.
6. **Observational data.** Players choose their characters. Stronger players gravitate toward characters experts
   rate highly, which is why skill and character strength cannot be fully separated (`reports/expert_comparison.md`).

## External expert data

See `data/external/README.md`: the UltRank tier list #4 (May 2026) and earlier lists, and the UltRank Half Year 2026
player ranking, transcribed from SmashWiki on 2026-11-29. No community matchup chart exists for Ultimate.
