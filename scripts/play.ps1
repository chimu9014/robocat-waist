param(
    [string]$Task = "Isaac-Velocity-Flat-RoboCat-ImplicitFast",
    [string]$Checkpoint = "latest",
    [int]$NumEnvs = 16,
    [switch]$Video,
    [float]$VideoLength = 6.0,
    [ValidateSet("isaacsim_physx", "newton_mjwarp")]
    [string]$Physics = "isaacsim_physx"
)

$ErrorActionPreference = "Stop"

# Project root (this script lives in workspace\robocat\scripts).
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))

. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"

# Make ``robocat_tasks`` importable for --external_callback registration.
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$argsList = @(
    "-m", "isaaclab", "play",
    "--rl_library", "rsl_rl",
    "--task", $Task,
    "--num_envs", "$NumEnvs",
    "--checkpoint", $Checkpoint,
    "--device", "cuda:0",
    "--external_callback", "robocat_tasks.register_tasks"
)

if ($Video) {
    # Headless capture: --video auto-creates a headless Kit visualizer to record from.
    $argsList += @("--video", "--video_length", "$VideoLength", "--viz", "none")
} else {
    # Interactive viewer on the desktop.
    $argsList += @("--viz", "kit", "--real-time", "--max_visible_envs", "1")
}

$argsList += @("physics=$Physics")

& $python @argsList
exit $LASTEXITCODE
