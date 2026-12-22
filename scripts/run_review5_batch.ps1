param(
    [string]$Mode = "all"   # all | spatio | samespeed | network
)

$ErrorActionPreference = "Continue"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$probe = Join-Path $robocatDir "scripts\spatiotemporal_probe_deferred.py"
$netprobe = Join-Path $robocatDir "scripts\net_work_probe_deferred.py"
$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "review5_batch_log.txt"
$resultsFile = Join-Path $reportDir "review5_batch_results.tsv"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

function Record($key, $line) {
    Add-Content -Path $resultsFile -Value ("{0}`t{1}" -f $key, $line)
}

function Run-Spatio($key, $task, $checkpoint, $speed) {
    if (-not (Test-Path $checkpoint)) { Log "SKIP $key (missing checkpoint)"; return }
    $out = Join-Path $reportDir "review5_spatio_$key.json"
    $args = @(
        $probe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$speed",
        "--num_envs", "2048", "--num_steps", "300", "--skip", "50",
        "--fall_height", "0.08", "--foot_contact_height", "0.03",
        "--physics", "isaacsim_physx", "--out", $out, "--device", "cuda:0"
    )
    Log "spatio $key speed=$speed ($task)"
    & $python @args 2>&1 | ForEach-Object {
        if ("$_" -match "^cmd=") { Record $key $_ }
        if ("$_" -match "ERROR|Traceback|fatal|Unable to process|Permission") { Log "  [spatio $key] $_" }
    }
}

function Run-NetWork($key, $task, $checkpoint, $speed) {
    if (-not (Test-Path $checkpoint)) { Log "SKIP $key (missing checkpoint)"; return }
    $out = Join-Path $reportDir "review5_net_$key.json"
    $args = @(
        $netprobe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$speed",
        "--num_envs", "1024", "--num_steps", "300", "--skip", "50",
        "--fall_height", "0.08", "--physics", "isaacsim_physx", "--out", $out, "--device", "cuda:0"
    )
    Log "network $key speed=$speed ($task)"
    & $python @args 2>&1 | ForEach-Object {
        if ("$_" -match "^cmd=") { Record $key $_ }
        if ("$_" -match "ERROR|Traceback|fatal|Unable to process|Permission") { Log "  [network $key] $_" }
    }
}

$FLEX = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextend"
$LOCKPITCH = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockPitch"
$LOCKROLL = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockRoll"
$LOCKYAW = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockYaw"
$ONLYPITCH = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyPitch"
$ONLYROLL = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyRoll"
$ONLYYAW = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyYaw"
$LOCKED = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLocked"

$flexCkpt = Join-Path $runsRoot "robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt"

$tsMap = @{
    "lockpitch_101" = "2026-10-28_15-53-25"; "lockpitch_202" = "2026-10-28_16-07-25"; "lockpitch_303" = "2026-10-28_16-20-25";
    "lockroll_101"  = "2026-10-28_16-34-58"; "lockroll_202"  = "2026-10-28_16-54-50"; "lockroll_303"  = "2026-10-28_17-17-45";
    "lockyaw_101"   = "2026-10-28_17-33-14"; "lockyaw_202"   = "2026-10-28_17-47-07"; "lockyaw_303"   = "2026-10-28_18-00-14";
    "onlypitch_101" = "2026-10-28_18-16-13"; "onlypitch_202" = "2026-10-28_18-29-38"; "onlypitch_303" = "2026-10-28_18-42-55";
    "onlyroll_101"  = "2026-10-28_18-55-49"; "onlyroll_202"  = "2026-10-28_19-08-38"; "onlyroll_303"  = "2026-10-28_19-21-54";
    "onlyroll_404"  = "2026-10-29_01-02-41"; "onlyroll_505"  = "2026-10-29_01-15-24";
    "onlyyaw_101"   = "2026-10-28_19-35-16"; "onlyyaw_202"   = "2026-10-28_19-48-38"; "onlyyaw_303"   = "2026-10-28_20-01-24";
    "onlyyaw_404"   = "2026-10-29_01-28-23"; "onlyyaw_505"   = "2026-10-29_01-40-04";
    "locked_101"    = "2026-10-28_15-13-11"; "locked_202"    = "2026-10-28_15-26-16"; "locked_303"    = "2026-10-28_15-39-21";
}

function Ckpt($arm, $seed) {
    $ts = $tsMap["${arm}_${seed}"]
    return (Join-Path $runsRoot "robocat_mocap_cheetah_fullextend_${arm}_s${seed}\$ts\model_4544.pt")
}

Log "=== review5 (Line B) supplementary batch start (Mode=$Mode) ==="

# ---- Phase A: unified foot-contact cadence / gait / fall / power split across all arms @ 8.4 ----
if ($Mode -in @("all", "spatio")) {
    Run-Spatio "flex_ws" $FLEX $flexCkpt 8.4
    foreach ($s in @("101", "202", "303")) {
        Run-Spatio "lockpitch_s$s" $LOCKPITCH (Ckpt "lockpitch" $s) 8.4
    }
    foreach ($s in @("101", "202", "303")) {
        Run-Spatio "lockroll_s$s" $LOCKROLL (Ckpt "lockroll" $s) 8.4
    }
    foreach ($s in @("101", "202", "303")) {
        Run-Spatio "lockyaw_s$s" $LOCKYAW (Ckpt "lockyaw" $s) 8.4
    }
    foreach ($s in @("101", "202", "303")) {
        Run-Spatio "onlypitch_s$s" $ONLYPITCH (Ckpt "onlypitch" $s) 8.4
    }
    foreach ($s in @("101", "202", "303", "404", "505")) {
        Run-Spatio "onlyroll_s$s" $ONLYROLL (Ckpt "onlyroll" $s) 8.4
    }
    foreach ($s in @("101", "202", "303", "404", "505")) {
        Run-Spatio "onlyyaw_s$s" $ONLYYAW (Ckpt "onlyyaw" $s) 8.4
    }
    foreach ($s in @("101", "202", "303")) {
        Run-Spatio "locked_s$s" $LOCKED (Ckpt "locked" $s) 8.4
    }
}

# ---- Phase B: same-speed CoT (flexible vs locked at matched low command) ----
if ($Mode -in @("all", "samespeed")) {
    foreach ($sp in @("3.3", "3.5")) {
        Run-Spatio "flex_ss$($sp -replace '\.','_')" $FLEX $flexCkpt $sp
    }
    foreach ($sp in @("3.3", "3.5")) {
        Run-Spatio "locked101_ss$($sp -replace '\.','_')" $LOCKED (Ckpt "locked" "101") $sp
    }
}

# ---- Phase C: net mechanical work decomposition ----
if ($Mode -in @("all", "network")) {
    Run-NetWork "flex_ws" $FLEX $flexCkpt 8.4
    Run-NetWork "locked_s101" $LOCKED (Ckpt "locked" "101") 8.4
    Run-NetWork "onlypitch_s101" $ONLYPITCH (Ckpt "onlypitch" "101") 8.4
    Run-NetWork "lockpitch_s101" $LOCKPITCH (Ckpt "lockpitch" "101") 8.4
}

Log "=== review5 (Line B) supplementary batch done ==="
