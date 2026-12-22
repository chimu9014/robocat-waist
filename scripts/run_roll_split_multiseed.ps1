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
$logFile = Join-Path $reportDir "roll_split_multiseed_log.txt"
$resultsFile = Join-Path $reportDir "roll_split_multiseed_results.tsv"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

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
}

function Run-Probes($key, $task, $checkpoint, $seed) {
    $speed = 8.4
    $ablationArgs = @(
        $ablationProbe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$speed",
        "--num_envs", "1024", "--num_steps", "300", "--skip", "50",
        "--seed", "$seed", "--device", "cuda:0"
    )
    $ablationOut = & $python @ablationArgs 2>&1
    foreach ($l in $ablationOut) {
        $s = "$l"
        if ($s -match "^\[RESULT\]") { Record $key $seed $s }
    }

    $gaitArgs = @(
        $gaitProbe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$speed",
        "--num_envs", "256", "--num_steps", "400", "--skip", "50",
        "--seed", "$seed", "--device", "cuda:0"
    )
    $gaitOut = & $python @gaitArgs 2>&1
    foreach ($l in $gaitOut) {
        $s = "$l"
        if ($s -match "^\[GAIT\]|^\[PHASE\]") { Record $key $seed $s }
    }
}

$mainlineCkpt = Join-Path $runsRoot "robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt"

$items = @(
    @{ key = "onlyfrontroll"; task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyFrontRoll"; seeds = @(101, 202, 303) },
    @{ key = "onlyrearroll";  task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyRearRoll";  seeds = @(101, 202, 303) },
    @{ key = "lockfrontroll"; task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockFrontRoll"; seeds = @(101, 202) },
    @{ key = "lockrearroll";  task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockRearRoll";  seeds = @(101, 202) }
)

Log "=== roll split multiseed start ==="
foreach ($item in $items) {
    foreach ($s in $item.seeds) {
        $expName = "robocat_mocap_cheetah_fullextend_$($item.key)_rs_s$s"
        Log "train $($item.key) seed=$s experiment=$expName"
        Invoke-DeferredTrain $item.task $expName $mainlineCkpt $s
        $ckpt = Find-LatestModel (Join-Path $runsRoot $expName)
        if (-not $ckpt) { Log "FAIL train $($item.key) seed=${s}: no checkpoint"; continue }
        Log "eval $($item.key) seed=$s"
        Run-Probes $item.key $item.task $ckpt $s
    }
}
Log "=== roll split multiseed done ==="
