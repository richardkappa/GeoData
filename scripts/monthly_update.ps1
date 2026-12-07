# Monthly GeoData update check, for Windows Task Scheduler.
#   powershell -ExecutionPolicy Bypass -File scripts\monthly_update.ps1 [-CheckOnly]
# Uses the conda env "GeoData" (set GEODATA_CONDA_ENV to its folder if it isn't under ~\anaconda3\envs).
# Register it once with:  powershell -ExecutionPolicy Bypass -File scripts\monthly_update.ps1 -Register
param([switch]$CheckOnly, [switch]$Register, [int]$Day = 2, [string]$At = "02:00")
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot

if ($Register) {
    $action = New-ScheduledTaskAction -Execute "powershell.exe" `
        -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`"" -WorkingDirectory $Repo
    $trigger = New-ScheduledTaskTrigger -Monthly -DaysOfMonth $Day -At $At
    $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Hours 12)
    Register-ScheduledTask -TaskName "GeoData monthly update" -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
    Write-Host "Registered 'GeoData monthly update': day $Day of each month at $At"
    exit 0
}

$envdir = if ($env:GEODATA_CONDA_ENV) { $env:GEODATA_CONDA_ENV } else { Join-Path $HOME "anaconda3\envs\GeoData" }
$env:PATH = "$envdir;$envdir\Library\bin;$envdir\Scripts;$env:PATH"
$env:GDAL_DATA = "$envdir\Library\share\gdal"
$env:PROJ_DATA = "$envdir\Library\share\proj"
$env:PROJ_LIB = $env:PROJ_DATA
$env:PYTHONIOENCODING = "utf-8"

Set-Location $Repo
$extra = @(if ($CheckOnly) { "--check-only" })   # @(...) keeps it a list; PowerShell 5.1 would unroll it to a string
& "$envdir\python.exe" scripts\check_updates.py @extra
exit $LASTEXITCODE
