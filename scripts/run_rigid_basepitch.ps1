param(
    [int[]]$Seeds = @(101, 202, 303),
    [int]$Stage0Iters = 1200,
    [int]$Stage1Iters = 600,
    [int]$Stage2Iters = 600
)

$ErrorActionPreference = "Continue"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$trainPy = Join-Path $robocatDir "scripts\train_mocap_deferred.py"
$cotProbe = Join-Path $robocatDir "scripts\cot_probe_deferred.py"
$reportDir = Join-Path $robocatDir "reports"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

$logFile = Join-Path $reportDir "rigid_basepitch_log.txt"
$resultsFile = Join-Path $reportDir "rigid_basepitch_results.tsv"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

function Record($key, $line) {
    Add-Content -Path $resultsFile -Value ("{0}`t{1}" -f $key, $line)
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
            if ($s -match "cmd=") { Record $key $s }
            if ($s -match "ERROR|Traceback|fatal|Unable to process|Permission") { Log "  [probe $key] $s" }
        }
    }
}

$stage0 = "Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchBody2xFullextendStage0"
$stage1 = "Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchBody2xFullextendStage1"
$stage2 = "Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchBody2xFullextend"

Log "=== rigid base-pitch baseline start, seeds=$($Seeds -join ',') ==="

foreach ($s in $Seeds) {
    $e0 = "robocat_rigid_basepitch_stage0_s$s"
    $e1 = "robocat_rigid_basepitch_stage1_s$s"
    $e2 = "robocat_rigid_basepitch_high_s$s"

    Log "train stage0 seed=$s (0-4 m/s, from scratch, $Stage0Iters iters)"
    $null = Invoke-DeferredTrain $stage0 $e0 "" $s $Stage0Iters
    $m0 = Find-LatestModel $e0
    if (-not $m0) { Log "FAIL stage0 seed=${s}: no checkpoint"; continue }

    Log "train stage1 seed=$s (6-8 m/s, warm-start, $Stage1Iters iters)"
    $null = Invoke-DeferredTrain $stage1 $e1 $m0 $s $Stage1Iters
    $m1 = Find-LatestModel $e1
    if (-not $m1) { Log "FAIL stage1 seed=${s}: no checkpoint"; continue }

    Log "train stage2 seed=$s (8-11 m/s, warm-start, $Stage2Iters iters)"
    $null = Invoke-DeferredTrain $stage2 $e2 $m1 $s $Stage2Iters
    $m2 = Find-LatestModel $e2
    if (-not $m2) { Log "FAIL stage2 seed=${s}: no checkpoint"; continue }

    Log "probe seed=$s at 8.0-9.0 m/s"
    Run-CotProbe "rigid_basepitch_s$s" $stage2 $m2 @(8.0, 8.4, 8.5, 9.0) (Join-Path $reportDir "rigid_basepitch_high_s$s")
}

Log "=== rigid base-pitch baseline done ==="
