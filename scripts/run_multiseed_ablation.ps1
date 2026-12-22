param(
    [ValidateSet("eval", "retrain", "all")]
    [string]$Mode = "all"
)

$ErrorActionPreference = "Continue"

# Project root (this script lives in workspace\robocat\scripts).
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$trainDeferredPy = Join-Path $robocatDir "scripts\train_mocap_deferred.py"
$ablationProbe = Join-Path $robocatDir "scripts\waist_ablation_probe.py"
$gaitProbe = Join-Path $robocatDir "scripts\waist_gait_phase_probe.py"

$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "multiseed_ablation_log.txt"
$resultsFile = Join-Path $reportDir "multiseed_ablation_results.tsv"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

function Record($phase, $key, $seed, $line) {
    Add-Content -Path $resultsFile -Value ("{0}`t{1}`t{2}`t{3}" -f $phase, $key, $seed, $line)
}

function Find-LatestModel($runDir) {
    return Get-ChildItem -Path $runDir -Recurse -Filter "model_*.pt" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
}

function Invoke-DeferredTrain($task, $expName, $checkpoint, $seed) {
    $args = @(
        $trainDeferredPy, "--task", $task, "--num_envs", "4096", "--max_iterations", "600",
        "--experiment_name", $expName, "--checkpoint", $checkpoint, "--seed", "$seed",
        "--physics", "isaacsim_physx", "--device", "cuda:0"
    )
    $out = & $python @args 2>&1
    foreach ($l in $out) {
        $s = "$l"
        if ($s -match "Environment seed|Logging experiment|Training time|Failed|fatal|ERROR|Traceback") {
            Log "  [train] $s"
        }
    }
    return $LASTEXITCODE
}

function Run-Probes($phase, $key, $task, $checkpoint, $seed) {
    $speed = 8.4
    $ablationArgs = @(
        $ablationProbe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$speed",
        "--num_envs", "1024", "--num_steps", "300", "--skip", "50",
        "--seed", "$seed", "--device", "cuda:0"
    )
    $ablationOut = & $python @ablationArgs 2>&1
    foreach ($l in $ablationOut) {
        $s = "$l"
        if ($s -match "^\[RESULT\]") { Record $phase $key $seed $s }
    }

    $gaitArgs = @(
        $gaitProbe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$speed",
        "--num_envs", "256", "--num_steps", "400", "--skip", "50",
        "--seed", "$seed", "--device", "cuda:0"
    )
    $gaitOut = & $python @gaitArgs 2>&1
    foreach ($l in $gaitOut) {
        $s = "$l"
        if ($s -match "^\[GAIT\]|^\[PHASE\]") { Record $phase $key $seed $s }
    }
}

$mainlineTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextend"
$mainlineCkpt = Join-Path $runsRoot "robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt"

$variants = @(
    @{ key = "locked";   task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLocked";   run = "robocat_mocap_cheetah_fullextend_locked_ws" },
    @{ key = "lockpitch"; task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockPitch"; run = "robocat_mocap_cheetah_fullextend_lockpitch_ws" },
    @{ key = "lockroll"; task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockRoll"; run = "robocat_mocap_cheetah_fullextend_lockroll_ws" },
    @{ key = "lockyaw";  task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockYaw";  run = "robocat_mocap_cheetah_fullextend_lockyaw_ws" },
    @{ key = "onlypitch"; task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyPitch"; run = "robocat_mocap_cheetah_fullextend_onlypitch_ws" },
    @{ key = "onlyroll"; task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyRoll"; run = "robocat_mocap_cheetah_fullextend_onlyroll_ws" },
    @{ key = "onlyyaw";  task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyYaw";  run = "robocat_mocap_cheetah_fullextend_onlyyaw_ws" }
)

$evalSeeds = @(101, 202, 303, 404)
$trainSeeds = @(101, 202, 303)

Log "=== multiseed ablation start, mode=$Mode ==="

# Phase A: multi-seed evaluation of the existing (seed-42) checkpoints.
if ($Mode -in @("eval", "all")) {
    Log "--- Phase A: multi-seed eval of existing checkpoints ---"
    $mainCkpt = Find-LatestModel (Join-Path $runsRoot "robocat_cheetah_body2x_fullextend")
    if (-not $mainCkpt) { $mainCkpt = $mainlineCkpt }
    foreach ($s in $evalSeeds) {
        Log "eval mainline seed=$s"
        Run-Probes "eval" "mainline" $mainlineTask $mainCkpt $s
    }
    foreach ($v in $variants) {
        $ckpt = Find-LatestModel (Join-Path $runsRoot $v.run)
        if (-not $ckpt) { Log "skip eval $($v.key): no checkpoint in $($v.run)"; continue }
        foreach ($s in $evalSeeds) {
            Log "eval $($v.key) seed=$s"
            Run-Probes "eval" $v.key $v.task $ckpt $s
        }
    }
}

# Phase B: re-train each single-lock/single-free variant from the mainline warm start,
# three fresh seeds each, then evaluate with the matched seed.
if ($Mode -in @("retrain", "all")) {
    Log "--- Phase B: multi-seed warm-start retrain + eval ---"
    foreach ($v in $variants) {
        foreach ($s in $trainSeeds) {
            $expName = "robocat_mocap_cheetah_fullextend_$($v.key)_s$s"
            Log "train $($v.key) seed=$s experiment=$expName"
            $null = Invoke-DeferredTrain $v.task $expName $mainlineCkpt $s
            $ckpt = Find-LatestModel (Join-Path $runsRoot $expName)
            if (-not $ckpt) { Log "FAIL train $($v.key) seed=${s}: no checkpoint"; continue }
            Log "eval-after-retrain $($v.key) seed=$s"
            Run-Probes "retrain" $v.key $v.task $ckpt $s
        }
    }
}

Log "=== multiseed ablation done ==="
