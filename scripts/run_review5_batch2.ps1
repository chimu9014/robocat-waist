$ErrorActionPreference = "Continue"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "review5_batch2_log.txt"
$resultsFile = Join-Path $reportDir "review5_batch2_results.tsv"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

function Record($key, $line) {
    Add-Content -Path $resultsFile -Value ("{0}`t{1}" -f $key, $line)
}

function Run-Cmd($key, $script, $argList) {
    Log "$key"
    & $python @argList 2>&1 | ForEach-Object {
        if ("$_" -match "ERROR|Traceback|fatal|Unable to process|Permission") { Log "  [$key] $_" }
        if ("$_" -match "OK|RESULT") { Record $key $_ }
    }
}

$flexTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextend"
$lockedTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLocked"
$onlyPitchTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyPitch"
$turnFlexTask = "Isaac-Velocity-Flat-RoboCat-TurnFlex"
$turnLockedTask = "Isaac-Velocity-Flat-RoboCat-TurnSoftLocked"

$flexCkpt = Join-Path $runsRoot "robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt"
$lockedCkpt = Join-Path $runsRoot "robocat_mocap_cheetah_fullextend_locked_s101\2026-10-28_15-13-11\model_4544.pt"
$onlyPitchCkpt = Join-Path $runsRoot "robocat_mocap_cheetah_fullextend_onlypitch_s101\2026-10-28_18-16-13\model_4544.pt"
$turnFlexCkpt = Join-Path $runsRoot "robocat_turn_flex_2x_soft_s101\2026-10-29_14-50-09\model_4544.pt"
$turnLockedCkpt = Join-Path $runsRoot "robocat_turn_softlocked_2x_s101\2026-10-29_15-56-51\model_4544.pt"

Log "=== review5 batch2 (footfall / S-path trajectory / roll-bias) start ==="

# Phase D: footfall order / gait classification
$fp = Join-Path $robocatDir "scripts\footfall_order_probe_deferred.py"
Run-Cmd "footfall_flex" $fp @($fp, "--task", $flexTask, "--checkpoint", $flexCkpt, "--speed", "8.4", "--num_envs", "512", "--num_steps", "400", "--skip", "50", "--physics", "isaacsim_physx", "--out", (Join-Path $reportDir "review5_footfall_flex.json"), "--device", "cuda:0")
Run-Cmd "footfall_locked" $fp @($fp, "--task", $lockedTask, "--checkpoint", $lockedCkpt, "--speed", "8.4", "--num_envs", "512", "--num_steps", "400", "--skip", "50", "--physics", "isaacsim_physx", "--out", (Join-Path $reportDir "review5_footfall_locked.json"), "--device", "cuda:0")

# Phase E: S-path actual trajectory (4 m/s easy, 4 m/s hard)
$sp = Join-Path $robocatDir "scripts\s_path_trajectory_probe_deferred.py"
Run-Cmd "spath_flex_easy" $sp @($sp, "--task", $turnFlexTask, "--checkpoint", $turnFlexCkpt, "--speed", "4.0", "--yaw_amp", "2.5", "--num_envs", "64", "--num_steps", "400", "--skip", "50", "--physics", "isaacsim_physx", "--out", (Join-Path $reportDir "review5_spath_flex_easy.json"), "--device", "cuda:0")
Run-Cmd "spath_locked_easy" $sp @($sp, "--task", $turnLockedTask, "--checkpoint", $turnLockedCkpt, "--speed", "4.0", "--yaw_amp", "2.5", "--num_envs", "64", "--num_steps", "400", "--skip", "50", "--physics", "isaacsim_physx", "--out", (Join-Path $reportDir "review5_spath_locked_easy.json"), "--device", "cuda:0")
Run-Cmd "spath_flex_hard" $sp @($sp, "--task", $turnFlexTask, "--checkpoint", $turnFlexCkpt, "--speed", "4.0", "--yaw_amp", "3.5", "--num_envs", "64", "--num_steps", "400", "--skip", "50", "--physics", "isaacsim_physx", "--out", (Join-Path $reportDir "review5_spath_flex_hard.json"), "--device", "cuda:0")
Run-Cmd "spath_locked_hard" $sp @($sp, "--task", $turnLockedTask, "--checkpoint", $turnLockedCkpt, "--speed", "4.0", "--yaw_amp", "3.5", "--num_envs", "64", "--num_steps", "400", "--skip", "50", "--physics", "isaacsim_physx", "--out", (Join-Path $reportDir "review5_spath_locked_hard.json"), "--device", "cuda:0")

# Phase F: roll-bias intervention
$rb = Join-Path $robocatDir "scripts\roll_bias_probe_deferred.py"
Run-Cmd "rollbias_flex" $rb @($rb, "--task", $flexTask, "--checkpoint", $flexCkpt, "--speed", "8.4", "--num_envs", "1024", "--num_steps", "300", "--skip", "50", "--biases_deg", "0,5,10,-5,-10", "--physics", "isaacsim_physx", "--out", (Join-Path $reportDir "review5_rollbias_flex.json"), "--device", "cuda:0")

Log "=== review5 batch2 done ==="
