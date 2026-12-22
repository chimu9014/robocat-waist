param(
    [int[]]$C1Seeds = @(101, 202, 303),
    [int[]]$C2Seeds = @(101, 202, 303),
    [int[]]$C3Seeds = @(101, 202, 303)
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
$logFile = Join-Path $reportDir "review1_batch_log.txt"
$resultsFile = Join-Path $reportDir "review1_batch_results.tsv"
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

Log "=== review1 supplementary batch start ==="

Log "--- C1: original morphology (flex vs rigid, 4-6 m/s, from scratch) ---"
foreach ($s in $C1Seeds) {
    $expFlex = "robocat_review1_c1_flex_orig_s$s"
    Log "C1 flex original seed=$s train (600 iters)"
    Invoke-DeferredTrain "Isaac-Velocity-Flat-RoboCat-MocapCheetahSpine" $expFlex "" $s 600
    $ckFlex = Find-LatestModel (Join-Path $runsRoot $expFlex)
    if (-not $ckFlex) { Log "FAIL C1 flex seed=${s}: no checkpoint"; continue }
    Run-AblationProbe "C1_flex" "Isaac-Velocity-Flat-RoboCat-MocapCheetahSpine" $ckFlex 5.0 $s

    $expRigid = "robocat_review1_c1_rigid_orig_s$s"
    Log "C1 rigid original seed=$s train (600 iters)"
    Invoke-DeferredTrain "Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchOriginal" $expRigid "" $s 600
    $ckRigid = Find-LatestModel (Join-Path $runsRoot $expRigid)
    if (-not $ckRigid) { Log "FAIL C1 rigid seed=${s}: no checkpoint"; continue }
    Run-AblationProbe "C1_rigid" "Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchOriginal" $ckRigid 5.0 $s
}
Log "--- C1 done ---"

Log "--- C2: fully locked at k_w=2000 (warm-start +600, 8.4 m/s) ---"
foreach ($s in $C2Seeds) {
    $exp = "robocat_review1_c2_lockedk2000_s$s"
    Log "C2 lockedK2000 seed=$s train (+600 iters)"
    Invoke-DeferredTrain "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockedK2000" $exp $mainlineCkpt $s 600
    $ck = Find-LatestModel (Join-Path $runsRoot $exp)
    if (-not $ck) { Log "FAIL C2 seed=${s}: no checkpoint"; continue }
    Run-AblationProbe "C2_lockedK2000" "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockedK2000" $ck 8.4 $s
}
Log "--- C2 done ---"

Log "--- C3: only-roll / only-yaw longer retrain (+3000 iters, 8.4 m/s) ---"
$c3 = @(
    @{ key = "C3_onlyroll"; task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyRoll" },
    @{ key = "C3_onlyyaw";  task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyYaw" }
)
foreach ($t in $c3) {
    foreach ($s in $C3Seeds) {
        $exp = "robocat_review1_c3_$($t.key)_s$s"
        Log "C3 $($t.key) seed=$s train (+3000 iters)"
        Invoke-DeferredTrain $t.task $exp $mainlineCkpt $s 3000
        $ck = Find-LatestModel (Join-Path $runsRoot $exp)
        if (-not $ck) { Log "FAIL C3 $($t.key) seed=${s}: no checkpoint"; continue }
        Run-AblationProbe $t.key $t.task $ck 8.4 $s
    }
}
Log "--- C3 done ---"

Log "=== review1 supplementary batch done ==="
