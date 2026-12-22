$ErrorActionPreference = "Continue"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$trainDeferredPy = Join-Path $robocatDir "scripts\train_mocap_deferred.py"
$sPathProbe = Join-Path $robocatDir "scripts\probe_s_path.py"

$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "mobility_multiseed_log.txt"
$resultsFile = Join-Path $reportDir "mobility_multiseed_results.tsv"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

function Record($arm, $seed, $line) {
    Add-Content -Path $resultsFile -Value ("{0}`t{1}`t{2}" -f $arm, $seed, $line)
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

function Run-SPath($arm, $task, $checkpoint, $speed, $yawAmp, $seed) {
    $outJson = Join-Path $reportDir ("s_path_soft_{0}_{1}mps_a{2}_s{3}.json" -f $arm, $speed, $yawAmp, $seed)
    $args = @(
        $sPathProbe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$speed",
        "--yaw_amp", "$yawAmp", "--yaw_freq", "0.5",
        "--num_envs", "64", "--num_steps", "400", "--skip", "50",
        "--seed", "$seed", "--out", $outJson, "--device", "cuda:0"
    )
    $out = & $python @args 2>&1
    foreach ($l in $out) {
        $s = "$l"
        if ($s -match 'speed_mean|yaw_track_err_mean_rad_s|lateral_vel_mean|leg_torque_sum_Nm|waist_yaw_abs_mean_deg|waist_roll_abs_mean_deg|\[RESULT\]') {
            Record $arm $seed $s
        }
    }
}

$mainlineCkpt = Join-Path $runsRoot "robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt"
$turnFlexTask = "Isaac-Velocity-Flat-RoboCat-TurnFlex"
$turnLockedTask = "Isaac-Velocity-Flat-RoboCat-TurnSoftLocked"
$seeds = @(101, 202, 303)

Log "=== mobility multiseed start ==="
foreach ($armCfg in @(
    @{ arm = "turnflex";   task = $turnFlexTask;   exp = "robocat_turn_flex_2x_soft" },
    @{ arm = "turnlocked"; task = $turnLockedTask; exp = "robocat_turn_softlocked_2x" }
)) {
    foreach ($s in $seeds) {
        $expName = "$($armCfg.exp)_s$s"
        Log "train $($armCfg.arm) seed=$s experiment=$expName"
        Invoke-DeferredTrain $armCfg.task $expName $mainlineCkpt $s
        $ckpt = Find-LatestModel (Join-Path $runsRoot $expName)
        if (-not $ckpt) { Log "FAIL train $($armCfg.arm) seed=${s}: no checkpoint"; continue }
        foreach ($cond in @(@{ spd = 4.0; amp = 2.5 }, @{ spd = 5.0; amp = 2.5 }, @{ spd = 4.0; amp = 3.5 })) {
            Log "spath $($armCfg.arm) seed=$s speed=$($cond.spd) yaw=$($cond.amp)"
            Run-SPath $armCfg.arm $armCfg.task $ckpt $cond.spd $cond.amp $s
        }
    }
}
Log "=== mobility multiseed done ==="
