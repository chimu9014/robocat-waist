param(
    [ValidateSet("cot", "train", "all")]
    [string]$Mode = "all",
    [int[]]$Seeds = @(101, 202, 303),
    [int]$Stage0Iters = 1200,
    [int]$Stage1Iters = 600,
    [int]$Stage2Iters = 600
)

$ErrorActionPreference = "Continue"

# Project root (this script lives in workspace\robocat\scripts).
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$trainPy = Join-Path $robocatDir "scripts\train_mocap_deferred.py"
$cotProbe = Join-Path $robocatDir "scripts\cot_probe_deferred.py"
$reportDir = Join-Path $robocatDir "reports"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

$logFile = Join-Path $reportDir "routeA_baseline_log.txt"
$resultsFile = Join-Path $reportDir "routeA_baseline_results.tsv"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

function Record($phase, $key, $seed, $line) {
    Add-Content -Path $resultsFile -Value ("{0}`t{1}`t{2}`t{3}" -f $phase, $key, $seed, $line)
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
        if ($s -match "Logging experiment|Learning iteration|Training time|Failed|fatal|ERROR|Traceback|Unable to process|Permission") {
            Log "  [train $expName] $s"
        }
    }
}

function Run-CotProbe($key, $task, $checkpoint, [double[]]$speeds, $outBase) {
    foreach ($sp in $speeds) {
        $outJson = "${outBase}_${sp}.json"
        $args = @(
            $cotProbe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$sp",
            "--num_envs", "2048", "--num_steps", "300", "--skip", "50",
            "--device", "cuda:0", "--out", $outJson
        )
        & $python @args 2>&1 | ForEach-Object {
            $s = "$_"
            if ($s -match "cmd=") { Record "probe" $key "n/a" $s }
            if ($s -match "ERROR|Traceback|fatal|Unable to process|Permission") { Log "  [probe $key] $s" }
        }
    }
}

$mainlineTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextend"
$lockedTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLocked"
$mainlineCkpt = Join-Path $runsRoot "robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt"
$lockedCkpt = Join-Path $runsRoot "robocat_mocap_cheetah_fullextend_locked_ws\2026-10-28_10-23-01\model_4544.pt"

$arms = @(
    @{ key = "rigid";    stage0 = "Isaac-Velocity-Flat-RoboCat-RigidMocapFootBody2xFullextendStage0"; stage1 = "Isaac-Velocity-Flat-RoboCat-RigidMocapFootBody2xFullextend";    stage2 = "Isaac-Velocity-Flat-RoboCat-RigidMocapFootBody2xFullextendHigh" },
    @{ key = "flexfoot"; stage0 = "Isaac-Velocity-Flat-RoboCat-MocapFootBody2xFullextendStage0";     stage1 = "Isaac-Velocity-Flat-RoboCat-MocapFootBody2xFullextend";        stage2 = "Isaac-Velocity-Flat-RoboCat-MocapFootBody2xFullextendHigh" }
)

Log "=== route A baseline start, mode=$Mode seeds=$($Seeds -join ',') ==="

if ($Mode -in @("cot", "all")) {
    Log "--- Phase COT: flexible mainline vs soft-locked at 7.5-9.0 m/s ---"
    if (Test-Path $mainlineCkpt) {
        Run-CotProbe "flex_mainline" $mainlineTask $mainlineCkpt @(7.5, 8.0, 8.4, 8.5, 9.0) (Join-Path $reportDir "routeA_cot_flex")
    } else { Log "skip flex COT: mainline checkpoint missing" }
    if (Test-Path $lockedCkpt) {
        Run-CotProbe "locked" $lockedTask $lockedCkpt @(7.5, 8.0, 8.4, 8.5, 9.0) (Join-Path $reportDir "routeA_cot_locked")
    } else { Log "skip locked COT: checkpoint missing" }
}

if ($Mode -in @("train", "all")) {
    Log "--- Phase TRAIN: from-scratch rigid vs flex-foot, 3-stage curriculum, seeds=$($Seeds -join ',') ---"
    foreach ($s in $Seeds) {
        foreach ($arm in $arms) {
            $key = $arm.key
            $stage0Exp = "robocat_${key}_foot_stage0_s$s"
            $stage1Exp = "robocat_${key}_foot_stage1_s$s"
            $stage2Exp = "robocat_${key}_foot_high_s$s"

            Log "train stage0 $key seed=$s (0-4 m/s, from scratch, $Stage0Iters iters)"
            $null = Invoke-DeferredTrain $arm.stage0 $stage0Exp "" $s $Stage0Iters
            $s0 = Find-LatestModel $stage0Exp
            if (-not $s0) { Log "FAIL stage0 $key seed=${s}: no checkpoint"; continue }

            Log "train stage1 $key seed=$s (6-8 m/s, warm-start, $Stage1Iters iters)"
            $null = Invoke-DeferredTrain $arm.stage1 $stage1Exp $s0 $s $Stage1Iters
            $s1 = Find-LatestModel $stage1Exp
            if (-not $s1) { Log "FAIL stage1 $key seed=${s}: no checkpoint"; continue }

            Log "train stage2 $key seed=$s (8-11 m/s, warm-start, $Stage2Iters iters)"
            $null = Invoke-DeferredTrain $arm.stage2 $stage2Exp $s1 $s $Stage2Iters
            $s2 = Find-LatestModel $stage2Exp
            if (-not $s2) { Log "FAIL stage2 $key seed=${s}: no checkpoint"; continue }

            Log "probe $key seed=$s at 8.0-9.0 m/s"
            Run-CotProbe "${key}_s$s" $arm.stage2 $s2 @(8.0, 8.4, 8.5, 9.0) (Join-Path $reportDir "routeA_${key}_high_s$s")
        }
    }
}

Log "=== route A baseline done ==="
