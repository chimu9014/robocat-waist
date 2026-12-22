param(
    [ValidateSet("seeds", "mobility", "all")]
    [string]$Mode = "all"
)

$ErrorActionPreference = "Continue"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$trainDeferredPy = Join-Path $robocatDir "scripts\train_mocap_deferred.py"
$ablationProbe = Join-Path $robocatDir "scripts\waist_ablation_probe.py"
$gaitProbe = Join-Path $robocatDir "scripts\waist_gait_phase_probe.py"
$sPathProbe = Join-Path $robocatDir "scripts\probe_s_path.py"

$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "followup_batch_log.txt"
$resultsFile = Join-Path $reportDir "followup_batch_results.tsv"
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

function Run-SPath($arm, $task, $checkpoint, $speed, $yawAmp) {
    $outJson = Join-Path $reportDir ("s_path_soft_{0}_{1}mps_a{2}.json" -f $arm, $speed, $yawAmp)
    $args = @(
        $sPathProbe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$speed",
        "--yaw_amp", "$yawAmp", "--yaw_freq", "0.5",
        "--num_envs", "64", "--num_steps", "400", "--skip", "50",
        "--out", $outJson, "--device", "cuda:0"
    )
    $out = & $python @args 2>&1
    foreach ($l in $out) {
        $s = "$l"
        if ($s -match "speed_mean|yaw_track_err|lateral_vel|waist_yaw|waist_roll|leg_torque|\[RESULT\]") {
            Record "spath" $arm $speed $s
        }
    }
}

$mainlineTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextend"
$mainlineCkpt = Join-Path $runsRoot "robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt"

$onlyRollTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyRoll"
$onlyYawTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyYaw"
$turnFlexTask = "Isaac-Velocity-Flat-RoboCat-TurnFlex"
$turnLockedTask = "Isaac-Velocity-Flat-RoboCat-TurnSoftLocked"

Log "=== followup batch start, mode=$Mode ==="

# Phase C: extra seeds for the fragile single-free conditions (onlyroll / onlyyaw).
if ($Mode -in @("seeds", "all")) {
    Log "--- Phase C: extra seeds for onlyroll / onlyyaw ---"
    $extraSeeds = @(404, 505)
    foreach ($item in @(@{ key = "onlyroll"; task = $onlyRollTask }, @{ key = "onlyyaw"; task = $onlyYawTask })) {
        foreach ($s in $extraSeeds) {
            $expName = "robocat_mocap_cheetah_fullextend_$($item.key)_s$s"
            Log "train $($item.key) seed=$s experiment=$expName"
            Invoke-DeferredTrain $item.task $expName $mainlineCkpt $s
            $ckpt = Find-LatestModel (Join-Path $runsRoot $expName)
            if (-not $ckpt) { Log "FAIL train $($item.key) seed=${s}: no checkpoint"; continue }
            Log "eval $($item.key) seed=$s"
            Run-Probes "retrain" $item.key $item.task $ckpt $s
        }
    }
}

# Phase D: unified mobility — train turn flex + turn soft-locked from the same mainline,
# then S-path probe both at two speeds.
if ($Mode -in @("mobility", "all")) {
    Log "--- Phase D: unified 2x-body soft-lock mobility ---"
    foreach ($item in @(
        @{ key = "turnflex"; task = $turnFlexTask; exp = "robocat_turn_flex_2x_soft" },
        @{ key = "turnlocked"; task = $turnLockedTask; exp = "robocat_turn_softlocked_2x" }
    )) {
        Log "train $($item.key) experiment=$($item.exp)"
        Invoke-DeferredTrain $item.task $item.exp $mainlineCkpt 42
        $ckpt = Find-LatestModel (Join-Path $runsRoot $item.exp)
        if (-not $ckpt) { Log "FAIL train $($item.key): no checkpoint"; continue }
        foreach ($spd in @(4.0, 5.0)) {
            Log "spath $($item.key) speed=$spd"
            Run-SPath $item.key $item.task $ckpt $spd 2.5
        }
        Log "spath $($item.key) speed=4.0 hard yaw"
        Run-SPath $item.key $item.task $ckpt 4.0 3.5
    }
}

Log "=== followup batch done ==="
