# Maintaining the project

Handover notes for whoever keeps the data current. The README explains what the project does and how to
run the dashboard; this file covers keeping it running with as little work as possible.

**The short version:** one computer runs a weekly job that pulls new tournaments, rebuilds the models and
pushes them to GitHub. Everyone else just runs `git pull`. If the weekly job stops, nothing breaks: the
dashboard keeps working on the last data that was pushed.

---

## 1. One-time setup on the computer that does the updates

1. **Clone and install** (Python 3.12):
   ```bash
   git clone https://github.com/harrison-hal3sworth/smash-ultimate-data-analysis.git
   cd smash-ultimate-data-analysis
   python -m venv .venv
   .venv\Scripts\activate            # Windows   (macOS / Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
2. **start.gg API token.** Log in at start.gg, open *Developer Settings*, create a personal access token,
   and save it as a single line in `secrets/key.txt` (the folder is gitignored, so the token never reaches
   GitHub). Alternatively set the environment variable `STARTGG_TOKEN`. A token allows about 80 requests a
   minute, so only one pull should run at a time.
3. **Check it works:** `python src/update.py --dry-run` lists what would be refreshed and changes nothing.
4. **Sign Git in to GitHub** on this computer (a normal `git push` must work without typing a password),
   because the weekly job pushes the new models.
5. **Schedule the weekly job** (Mondays 03:00):
   - Windows, in PowerShell from the project folder:
     `powershell -ExecutionPolicy Bypass -File scripts\register_weekly_task.ps1`
   - macOS / Linux: `chmod +x scripts/update_weekly.sh`, then `crontab -e` and add
     `0 3 * * 1 /full/path/to/smash-ultimate-data-analysis/scripts/update_weekly.sh`.
     cron skips runs while a laptop is asleep; on a Mac, a launchd job with `StartCalendarInterval`
     catches up after sleep, or simply run the script by hand now and then.
6. **Only one computer should run the weekly job.** If it moves to a new computer, turn it off on the old
   one (Windows: `schtasks /change /tn "Smash data update" /disable`).

The first run after a long gap re-pulls every month since the last update, so it can take several hours.
Later weekly runs take well under an hour, plus about 15 minutes for the expert comparison.

## 2. What happens every week, automatically

`scripts/update_weekly.bat` (or `.sh`) runs `python src/update.py --experts --commit --commit-interval 28`, which:

1. re-pulls tournaments and sets since the last update (at least the last two months, because organizers
   add results late) and rebuilds the tables and models (steps 01-05);
2. runs the data checks (`pytest -m data`); **if anything fails, the previous models are restored**, so the
   dashboard never ends up on a broken build;
3. refreshes the *Data vs experts* ranks (step 10); if that step fails, the new models are kept and the
   panel keeps its previous ranks;
4. adds a row to `reports/update_history.csv` and writes `logs/update_<date>.log`;
5. commits `data/models`, `data/interim` and `reports`, pulls anyone else's commits, and pushes, but at most once every
   28 days (`--commit-interval 28`). Each commit stores new copies of the player tables (tens of MB), so pushing
   monthly instead of weekly keeps the repository small enough to clone quickly for years. Use `--commit-interval 0`
   to push every run.

**How to tell it's working:** the newest row of `reports/update_history.csv` (on the update computer) says `ok`
after each Monday, and a "Data update YYYY-MM-DD" commit appears on GitHub about once a month. Raw pulls (`data/raw/`) stay on the update computer;
commit them now and then if you want a fresh clone to start from recent raw data.

## 3. Occasional jobs (none are required)

| Job | When | How |
|---|---|---|
| New UltRank tier list | When UltRank publishes one | Put its ranks, scores and tier letters in the `rank_2026`, `score_2026` and `tier_2026` columns of `data/external/ultrank_tier_list.csv` (keep the column names; each rank column must be a full 1-82 ranking), move the old ranks to a new `rank_listN_YYYY` column if you want the year-by-year comparison, note the source in `data/external/README.md`, update the "#4, May 2026" labels in `src/app.py` and `src/10_expert_comparison.py`, then run step 10. |
| Refresh the reports | Whenever you want current numbers | `python src/07_validate.py`, `src/11_pcs_stability.py` (about 10 min), `src/12_eda_figures.py`; seeding validation needs `src/08_pull_seeding.py` then `src/09_validate_seeding.py`. |
| Move the test year | Once a year, optional | `TEST_FROM` in `src/05_build_models.py` (now 2026-01-01) is the hold-out start used to pick penalties and report accuracy. The app's model is always refit on all data, so leaving it is fine. |
| Upgrade packages | Only if you need to | Change versions in `requirements.txt`, reinstall, run `pytest -m "not data"` and `pytest -m data`, then commit. Pinned versions are why nothing breaks on its own. |

## 4. When something goes wrong

Start with the newest `logs/update_<date>.log`, then `logs/scheduler.log`.

| Symptom | Likely cause | Fix |
|---|---|---|
| `scheduler.log` has a start line but no "exit code" | The computer slept or shut down mid-run | Nothing to fix; the next run catches up. To run now: `schtasks /run /tn "Smash data update"` or run the script. |
| "Another update started less than 12 h ago" | A run crashed and left `data/.update.lock` | Delete `data/.update.lock` (it is ignored automatically after 12 hours). |
| HTTP 401 / authentication errors | The start.gg token was revoked or expired | Create a new token and replace `secrets/key.txt`. |
| HTTP 429 or slow pulls | Rate limit (another pull running with the same token) | Let it finish; the client waits and retries on its own. |
| `push failed` or `pull before push failed` | Git isn't signed in, or a conflicting edit | The commit is kept locally; fix the login or resolve with `git pull --rebase`, then `git push`. |
| `UPDATE FAILED: data checks failed` | A check in `tests/test_data_integrity.py` failed on the new data; the old models were restored | Read which check failed in the log. Often a start.gg data oddity; `python src/update.py` again a week later usually clears it. |
| Step 01 or 03 errors mentioning fields or GraphQL | start.gg changed its API | Update the queries in `src/data_pull.py` / `src/01_pull_tournaments.py` / `src/03_pull_sets.py`; the docs are at developer.start.gg. The dashboard keeps working on the last good data meanwhile. |
| Character icons missing in the app | start.gg moved its images, or no internet | Cosmetic only; `python src/06_fetch_icons.py` refreshes the links. |

To undo a bad update that was pushed: `git revert <commit>` and push, or copy `data/models_backup/` (the
models from before the last update) back over `data/models/`.

## 5. Rebuilding everything from scratch

Only needed if the raw data is lost. Run steps 01-12 in order as listed in the README
("Reproduce everything from scratch"); step 03 takes about 50 hours for the full history and can be
stopped and restarted at any time.

## 6. Where to look

- `README.md`: what each script does and how the methods work.
- `docs/judgment_calls.md`: every analysis choice and its alternative; `docs/codebook.md`: every column.
- `reports/`: validation, expert comparison, PCS stability, seeding validation, update history.
- `tests/`: `pytest -m "not data"` (fast unit tests) and `pytest -m data` (checks on the real outputs).
