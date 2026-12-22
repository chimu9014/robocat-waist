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
$logFile = Join-Path $reportDir "roll_split_ablation_log.txt"
$resultsFile = Join-Path $reportDir "roll_split_ablation_results.tsv"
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

$configs = @(
    @{ key = "lockfrontroll"; task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockFrontRoll" },
    @{ key = "lockrearroll";  task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockRearRoll" },
    @{ key = "onlyfrontroll"; task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyFrontRoll" },
    @{ key = "onlyrearroll";  task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyRearRoll" }
)

$seed = 42

Log "=== roll split ablation start ==="
foreach ($c in $configs) {
    $expName = "robocat_mocap_cheetah_fullextend_$($c.key)_rollsplit"
    Log "train $($c.key) seed=$seed experiment=$expName"
    Invoke-DeferredTrain $c.task $expName $mainlineCkpt $seed
    $ckpt = Find-LatestModel (Join-Path $runsRoot $expName)
    if (-not $ckpt) { Log "FAIL train $($c.key): no checkpoint"; continue }
    Log "eval $($c.key)"
    Run-Probes $c.key $c.task $ckpt $seed
}
Log "=== roll split ablation done ==="
