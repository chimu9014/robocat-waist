param(
    [string]$Checkpoint = "",
    [string]$Task = "Isaac-Velocity-Flat-RoboCat-Gallop",
    [float]$Speed = 3.0,
    [string]$OutDir = "",
    [int]$Every = 4,
    [float]$Slow = 0.4,
    [float]$Dist = 4.0,
    [float]$CamZ = 0.55,
    [float]$TargetZ = 0.3
)

$ErrorActionPreference = "Stop"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$argsList = @(
    (Join-Path $robocatDir "scripts\capture_run.py"),
    "--checkpoint", $Checkpoint,
    "--task", $Task,
    "--speed", "$Speed",
    "--num_steps", "300",
    "--every", "$Every",
    "--slow", "$Slow",
    "--dist", "$Dist",
    "--cam_z", "$CamZ",
    "--target_z", "$TargetZ",
    "--device", "cuda:0",
    "--out_dir", $OutDir
)

& $python @argsList
exit $LASTEXITCODE
