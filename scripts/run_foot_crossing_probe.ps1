param(
    [string]$Checkpoint = "",
    [string]$Task = "Isaac-Velocity-Flat-RoboCat-GallopLegs4xLoose69",
    [string]$Speeds = "7.0,8.0,9.0",
    [string]$Out = ""
)

$ErrorActionPreference = "Stop"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$argsList = @(
    (Join-Path $robocatDir "scripts\foot_crossing_probe.py"),
    "--checkpoint", $Checkpoint,
    "--task", $Task,
    "--speeds", $Speeds,
    "--num_envs", "256",
    "--num_steps", "250",
    "--skip", "50",
    "--device", "cuda:0",
    "--out", $Out
)

& $python @argsList
exit $LASTEXITCODE
