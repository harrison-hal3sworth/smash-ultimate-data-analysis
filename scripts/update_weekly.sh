#!/usr/bin/env bash
# Contains Claude generated code
# Weekly data refresh on macOS / Linux: the same job as scripts/update_weekly.bat on Windows.
# One-time setup:  chmod +x scripts/update_weekly.sh, then add this line with `crontab -e`
# (Mondays 03:00; replace the path):
#   0 3 * * 1 /path/to/smash-ultimate-data-analysis/scripts/update_weekly.sh
# cron skips runs while the computer is asleep or off; see MAINTAINING.md for laptops.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
echo "==== $(date) ====" >> logs/scheduler.log
.venv/bin/python src/update.py --experts --commit --commit-interval 28 >> logs/scheduler.log 2>&1
code=$?
echo "exit code $code" >> logs/scheduler.log
exit $code
