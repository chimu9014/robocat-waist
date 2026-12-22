param(
    [int]$RetrainIters = 600
)

$ErrorActionPreference = "Continue"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$trainPy = Join-Path $robocatDir "scripts\train_mocap_deferred.py"
$ablationProbe = Join-Path $robocatDir "scripts\waist_ablation_probe.py"

$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "review8_batch_log.txt"
$resultsFile = Join-Path $reportDir "review8_batch_results.tsv"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

$mainlineCkpt = Join-Path $runsRoot "robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

function Record($key, $seed, $line) {
    Add-Content -Path $resultsFile -Value ("{0}`t{1}`t{2}" -f $key, $seed, $line)
}

function Find-LatestModel($runDir) {
    return Get-ChildItem -Path $runDir -Recurse -Filter "model_*.pt" -ErrorAction SilentlyContinue |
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

function Run-AblationProbe($key, $task, $checkpoint, $speed, $seed) {
    $args = @(
        $ablationProbe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$speed",
        "--num_envs", "1024", "--num_steps", "300", "--skip", "50",
        "--seed", "$seed", "--device", "cuda:0"
    )
    & $python @args 2>&1 | ForEach-Object {
        if ("$_" -match "^\[RESULT\]") { Record $key $seed $_ }
        if ("$_" -match "ERROR|Traceback|fatal|Unable to process|Permission") { Log "  [probe $key] $_" }
    }
}

if (-not (Test-Path $mainlineCkpt)) {
    Log "FAIL: mainline checkpoint not found: $mainlineCkpt"
    exit 1
}

Log "=== review8 supplementary batch start (pitch reward symmetry + seed expansion) ==="

# Phase A (reviewer 8, issue 2): only-pitch without the waist-pitch reward, warm-start +600 iters.
$phaseA = @(
    @{ key = "OnlyPitchNoPitchRew"; task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyPitchNoPitchRew"; seeds = @(101, 202, 303) }
)

foreach ($a in $phaseA) {
    foreach ($s in $a.seeds) {
        $exp = "robocat_review8_$($a.key)_s$s"
        Log "$($a.key) seed=$s train (+$RetrainIters iters, warm-start)"
        Invoke-DeferredTrain $a.task $exp $mainlineCkpt $s $RetrainIters
        $ck = Find-LatestModel (Join-Path $runsRoot $exp)
        if (-not $ck) { Log "FAIL $($a.key) seed=${s}: no checkpoint"; continue }
        Run-AblationProbe $a.key $a.task $ck 8.4 $s
    }
}

# Phase B (reviewer 8, issue 4): expand only-pitch/only-roll/only-yaw toward 10 training seeds.
# only-pitch already has 101/202/303; only-roll/only-yaw already have 101/202/303/404/505.
$phaseB = @(
    @{ key = "OnlyPitch"; task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyPitch"; seeds = @(404, 505, 606, 707, 808, 909, 1000) },
    @{ key = "OnlyRoll";  task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyRoll";  seeds = @(606, 707, 808, 909, 1000) },
    @{ key = "OnlyYaw";   task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyYaw";   seeds = @(606, 707, 808, 909, 1000) }
)

foreach ($a in $phaseB) {
    foreach ($s in $a.seeds) {
        $exp = "robocat_review8_$($a.key)_s$s"
        Log "$($a.key) seed=$s train (+$RetrainIters iters, warm-start)"
        Invoke-DeferredTrain $a.task $exp $mainlineCkpt $s $RetrainIters
        $ck = Find-LatestModel (Join-Path $runsRoot $exp)
        if (-not $ck) { Log "FAIL $($a.key) seed=${s}: no checkpoint"; continue }
        Run-AblationProbe $a.key $a.task $ck 8.4 $s
    }
}

Log "=== review8 supplementary batch done ==="
