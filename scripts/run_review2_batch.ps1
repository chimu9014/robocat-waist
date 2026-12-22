param(
    [int[]]$Seeds = @(101, 202, 303),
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
$torqueProbe = Join-Path $robocatDir "scripts\waist_torque_probe.py"

$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "review2_batch_log.txt"
$resultsFile = Join-Path $reportDir "review2_batch_results.tsv"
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

Log "=== review2 supplementary batch start (reward-decoupling control) ==="

$arms = @(
    @{ key = "OnlyRollNoPitchRew"; task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyRollNoPitchRew" },
    @{ key = "OnlyYawNoPitchRew";  task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyYawNoPitchRew" }
)

foreach ($a in $arms) {
    foreach ($s in $Seeds) {
        $exp = "robocat_review2_$($a.key)_s$s"
        Log "$($a.key) seed=$s train (+$RetrainIters iters, warm-start)"
        Invoke-DeferredTrain $a.task $exp $mainlineCkpt $s $RetrainIters
        $ck = Find-LatestModel (Join-Path $runsRoot $exp)
        if (-not $ck) { Log "FAIL $($a.key) seed=${s}: no checkpoint"; continue }
        Run-AblationProbe $a.key $a.task $ck 8.4 $s
    }
}

Log "--- E2: mainline waist torque probe at 7.5/8.4/9.0 m/s ---"
$torqueOut = Join-Path $reportDir "review2_mainline_waist_torque.json"
$torqueArgs = @(
    $torqueProbe, "--task", "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextend",
    "--checkpoint", $mainlineCkpt, "--num_envs", "1024", "--num_steps", "250", "--skip", "50",
    "--fall_height", "0.08", "--effort_limit", "300",
    "--speeds", "7.5,8.4,9.0", "--out", $torqueOut, "--device", "cuda:0"
)
& $python @torqueArgs 2>&1 | ForEach-Object {
    $s = "$_"
    if ($s -match "cmd=|\[OK\]|ERROR|Traceback|fatal") { Log "  [torque] $s" }
}

Log "=== review2 supplementary batch done ==="
