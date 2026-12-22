param(
    [int[]]$Seeds = @(42),
    [int]$Stage1Iters = 600,
    [int]$Stage2Iters = 3000
)

$ErrorActionPreference = "Continue"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$trainPy = Join-Path $robocatDir "scripts\train_mocap_deferred.py"
$ablationProbe = Join-Path $robocatDir "scripts\waist_ablation_probe.py"
$gaitProbe = Join-Path $robocatDir "scripts\waist_gait_phase_probe.py"

$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "no_pitch_reward_log.txt"
$resultsFile = Join-Path $reportDir "no_pitch_reward_results.tsv"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

function Record($key, $seed, $line) {
    Add-Content -Path $resultsFile -Value ("{0}`t{1}`t{2}" -f $key, $seed, $line)
}

function Find-LatestModel($expName) {
    return Get-ChildItem -Path (Join-Path $runsRoot $expName) -Recurse -Filter "model_*.pt" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
}

function Invoke-DeferredTrain($task, $expName, $checkpoint, $seed, $iters) {
    $args = @(
        $trainPy, "--task", $task, "--num_envs", "4096", "--max_iterations", "$iters",
        "--experiment_name", $expName, "--seed", "$seed",
        "--physics", "isaacsim_physx", "--device", "cuda:0"
    )
    if ($checkpoint) { $args += @("--checkpoint", $checkpoint) }
    & $python @args 2>&1 | ForEach-Object {
        $s = "$_"
        if ($s -match "Logging experiment|Training time|Failed|fatal|ERROR|Traceback|Unable to process|Permission") {
            Log "  [train] $s"
        }
    }
}

function Run-Probes($key, $task, $checkpoint, $seed) {
    $speed = 8.4
    $ablationArgs = @(
        $ablationProbe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$speed",
        "--num_envs", "1024", "--num_steps", "300", "--skip", "50",
        "--seed", "$seed", "--device", "cuda:0"
    )
    & $python @ablationArgs 2>&1 | ForEach-Object {
        if ("$_" -match "^\[RESULT\]") { Record $key $seed $_ }
    }

    $gaitArgs = @(
        $gaitProbe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$speed",
        "--num_envs", "256", "--num_steps", "400", "--skip", "50",
        "--seed", "$seed", "--device", "cuda:0"
    )
    & $python @gaitArgs 2>&1 | ForEach-Object {
        if ("$_" -match "^\[GAIT\]|^\[PHASE\]") { Record $key $seed $_ }
    }
}

$stage1Task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xNoPitchRew"
$stage2Task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendNoPitchRew"

Log "=== no-pitch-reward control start, seeds=$($Seeds -join ',') ==="
foreach ($s in $Seeds) {
    $e1 = "robocat_nopitch_stage1_s$s"
    $e2 = "robocat_nopitch_high_s$s"

    Log "train stage1 seed=$s (6-9 m/s, no pitch reward, $Stage1Iters iters)"
    Invoke-DeferredTrain $stage1Task $e1 "" $s $Stage1Iters
    $m1 = Find-LatestModel $e1
    if (-not $m1) { Log "FAIL stage1 seed=${s}: no checkpoint"; continue }

    Log "train stage2 seed=$s (8-11 m/s, no pitch reward, $Stage2Iters iters)"
    Invoke-DeferredTrain $stage2Task $e2 $m1 $s $Stage2Iters
    $m2 = Find-LatestModel $e2
    if (-not $m2) { Log "FAIL stage2 seed=${s}: no checkpoint"; continue }

    Log "eval seed=$s"
    Run-Probes "nopitch" $stage2Task $m2 $s
}
Log "=== no-pitch-reward control done ==="
