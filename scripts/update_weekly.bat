@echo off
REM Weekly data refresh: pulls new start.gg events, rebuilds the models and the data-vs-experts ranks, commits + pushes them (at most every 28 days).
REM Scheduled with Windows Task Scheduler (one-time setup: scripts\register_weekly_task.ps1; see MAINTAINING.md).
REM Output goes to logs\update_<date>.log (written by update.py) and logs\scheduler.log.

cd /d "%~dp0.."
if not exist logs mkdir logs
echo ==== %date% %time% ==== >> logs\scheduler.log
".venv\Scripts\python.exe" src\update.py --experts --commit --commit-interval 28 >> logs\scheduler.log 2>&1
echo exit code %errorlevel% >> logs\scheduler.log
exit /b %errorlevel%
