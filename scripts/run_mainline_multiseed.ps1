$ErrorActionPreference = "Continue"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$trainDeferredPy = Join-Path $robocatDir "scripts\train_mocap_deferred.py"
$ablationProbe = Join-Path $robocatDir "scripts\waist_ablation_probe.py"
$gaitProbe = Join-Path $robocatDir "scripts\waist_gait_phase_probe.py"

$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "mainline_multiseed_log.txt"
$resultsFile = Join-Path $reportDir "mainline_multiseed_results.tsv"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

function Record($seed, $line) {
    Add-Content -Path $resultsFile -Value ("{0}`t{1}" -f $seed, $line)
}

function Find-LatestModel($runDir) {
    return Get-ChildItem -Path $runDir -Recurse -Filter "model_*.pt" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
}

function Invoke-Train($task, $expName, $checkpoint, $seed, $iters) {
    $args = @(
        $trainDeferredPy, "--task", $task, "--num_envs", "4096", "--max_iterations", "$iters",
        "--experiment_name", $expName, "--seed", "$seed",
        "--physics", "isaacsim_physx", "--device", "cuda:0"
    )
    if ($checkpoint) {
        $args += @("--checkpoint", $checkpoint)
    }
    $out = & $python @args 2>&1
    foreach ($l in $out) {
        $s = "$l"
        if ($s -match "Environment seed|Logging experiment|Training time|Failed|fatal|ERROR|Traceback") {
            Log "  [train] $s"
        }
    }
}

function Run-Probes($task, $checkpoint, $seed) {
    $speed = 8.4
    $ablationArgs = @(
        $ablationProbe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$speed",
        "--num_envs", "1024", "--num_steps", "300", "--skip", "50",
        "--seed", "$seed", "--device", "cuda:0"
    )
    $ablationOut = & $python @ablationArgs 2>&1
    foreach ($l in $ablationOut) {
        $s = "$l"
        if ($s -match "^\[RESULT\]") { Record $seed $s }
    }

    $gaitArgs = @(
        $gaitProbe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$speed",
        "--num_envs", "256", "--num_steps", "400", "--skip", "50",
        "--seed", "$seed", "--device", "cuda:0"
    )
    $gaitOut = & $python @gaitArgs 2>&1
    foreach ($l in $gaitOut) {
        $s = "$l"
        if ($s -match "^\[GAIT\]") { Record $seed $s }
    }
}

$stage1Task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2x"
$stage2Task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextend"
$seeds = @(101, 202, 303)

Log "=== mainline from-scratch multiseed start ==="
foreach ($s in $seeds) {
    $exp1 = "robocat_mainline_s${s}_stage1"
    Log "train stage1 seed=$s (from scratch, 600 iters) experiment=$exp1"
    Invoke-Train $stage1Task $exp1 "" $s 600
    $ckpt1 = Find-LatestModel (Join-Path $runsRoot $exp1)
    if (-not $ckpt1) { Log "FAIL stage1 seed=${s}: no checkpoint"; continue }

    $exp2 = "robocat_mainline_s${s}_stage2"
    Log "train stage2 seed=$s (warm-start, 3000 iters) experiment=$exp2"
    Invoke-Train $stage2Task $exp2 $ckpt1 $s 3000
    $ckpt2 = Find-LatestModel (Join-Path $runsRoot $exp2)
    if (-not $ckpt2) { Log "FAIL stage2 seed=${s}: no checkpoint"; continue }

    Log "eval mainline seed=$s"
    Run-Probes $stage2Task $ckpt2 $s
}
Log "=== mainline from-scratch multiseed done ==="
