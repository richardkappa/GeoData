# Monthly GeoData update check, for Windows Task Scheduler.
#   powershell -ExecutionPolicy Bypass -File scripts\monthly_update.ps1 [-CheckOnly]
# Uses the conda env "GeoData" (set GEODATA_CONDA_ENV to its folder if it isn't under ~\anaconda3\envs).
# Register it once with:  powershell -ExecutionPolicy Bypass -File scripts\monthly_update.ps1 -Register
# Add -ShowXml to print the task instead of registering it.
param([switch]$CheckOnly, [switch]$Register, [switch]$ShowXml, [int]$Day = 2, [string]$At = "02:00")
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot

if ($Register) {
    # as XML: New-ScheduledTaskTrigger has no monthly option
    if ($Day -lt 1 -or $Day -gt 28) { throw "-Day must be 1 to 28 (every month has those)" }
    $start = (Get-Date -Day 1 -Hour 0 -Minute 0 -Second 0).Add([TimeSpan]::Parse($At)).ToString("s")
    $months = -join ((1..12) | ForEach-Object { "<" + [cultureinfo]::InvariantCulture.DateTimeFormat.GetMonthName($_) + " />" })
    $esc = { param($s) [Security.SecurityElement]::Escape($s) }
    $xml = @"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers><CalendarTrigger><StartBoundary>$start</StartBoundary><Enabled>true</Enabled>
    <ScheduleByMonth><DaysOfMonth><Day>$Day</Day></DaysOfMonth><Months>$months</Months></ScheduleByMonth>
  </CalendarTrigger></Triggers>
  <Settings><StartWhenAvailable>true</StartWhenAvailable><WakeToRun>true</WakeToRun>
    <DisallowStartIfOnBatteries>true</DisallowStartIfOnBatteries><StopIfGoingOnBatteries>true</StopIfGoingOnBatteries>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy><ExecutionTimeLimit>PT12H</ExecutionTimeLimit></Settings>
  <Actions><Exec><Command>powershell.exe</Command>
    <Arguments>$(& $esc "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`"")</Arguments>
    <WorkingDirectory>$(& $esc $Repo)</WorkingDirectory></Exec></Actions>
</Task>
"@
    if ($ShowXml) { $xml; exit 0 }
    Register-ScheduledTask -TaskName "GeoData monthly update" -Xml $xml -Force | Out-Null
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
