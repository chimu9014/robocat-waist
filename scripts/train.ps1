param(
    [int]$Iterations = 100,
    [int]$NumEnvs = 4096,
    [int]$Seed = -1,
    [string]$Task = "Isaac-Velocity-Flat-RoboCat",
    [string]$ExperimentName = "",
    [string]$Checkpoint = "",
    [switch]$NoResumeOptimizer,
    [ValidateSet("isaacsim_physx", "newton_mjwarp")]
    [string]$Physics = "isaacsim_physx"
)

$ErrorActionPreference = "Stop"

# Project root (this script lives in workspace\robocat\scripts).
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))

. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"

# Make ``robocat_tasks`` importable for the --external_callback registration.
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$argsList = @(
    "-m", "isaaclab", "train",
    "--task", $Task,
    "--rl_library", "rsl_rl",
    "--num_envs", "$NumEnvs",
    "--max_iterations", "$Iterations",
    "--viz", "none",
    "--device", "cuda:0",
    "--external_callback", "robocat_tasks.register_tasks",
    "physics=$Physics"
)
if ($Seed -ge 0) {
    $argsList += @("--seed", "$Seed")
}
if ($ExperimentName) {
    $argsList += @("--experiment_name", $ExperimentName)
}
if ($Checkpoint) {
    $argsList += @("--checkpoint", $Checkpoint)
}
if ($NoResumeOptimizer) {
    $argsList += @("--no-resume_optimizer_state")
}

& $python @argsList
exit $LASTEXITCODE
