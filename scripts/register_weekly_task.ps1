# Contains Claude generated code
# One-time setup on Windows: registers the weekly "Smash data update" task (Mondays 03:00).
# Run once from the project folder, in PowerShell:
#   powershell -ExecutionPolicy Bypass -File scripts\register_weekly_task.ps1
# The task runs as you, only while you're logged in (so git can use your saved GitHub login),
# wakes the computer if it can, and catches up as soon as possible after a missed run.
$root = Split-Path -Parent $PSScriptRoot
$bat  = Join-Path $root "scripts\update_weekly.bat"
$action   = New-ScheduledTaskAction -Execute $bat -WorkingDirectory $root
$trigger  = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday -At 3am
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries `
            -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 12)
Register-ScheduledTask -TaskName "Smash data update" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Weekly start.gg refresh for the Smash Ultimate project (scripts\update_weekly.bat)" -Force
Get-ScheduledTask -TaskName "Smash data update" | Get-ScheduledTaskInfo | Format-List NextRunTime, LastRunTime, LastTaskResult
