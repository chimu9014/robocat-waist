param(
    [double]$Speed = 8.4
)

$ErrorActionPreference = "Continue"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$probe = Join-Path $robocatDir "scripts\spatiotemporal_probe_deferred.py"
$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "review2_cot_gait_log.txt"
$resultsFile = Join-Path $reportDir "review2_cot_gait_results.tsv"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

function Record($key, $line) {
    Add-Content -Path $resultsFile -Value ("{0}`t{1}" -f $key, $line)
}

function Run-Probe($key, $task, $checkpoint) {
    $out = Join-Path $reportDir "review2_cot_gait_$key.json"
    $args = @(
        $probe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "$Speed",
        "--num_envs", "2048", "--num_steps", "300", "--skip", "50",
        "--fall_height", "0.08", "--foot_contact_height", "0.03",
        "--physics", "isaacsim_physx", "--out", $out, "--device", "cuda:0"
    )
    Log "$key probe ($task)"
    & $python @args 2>&1 | ForEach-Object {
        if ("$_" -match "^cmd=") { Record $key $_ }
        if ("$_" -match "ERROR|Traceback|fatal|Unable to process|Permission") { Log "  [probe $key] $_" }
    }
}

$flexTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextend"
$lockedTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLocked"

$flexCkpts = @(
    @{ key = "flex_ws";   path = (Join-Path $runsRoot "robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt") },
    @{ key = "flex_s101"; path = (Join-Path $runsRoot "robocat_mainline_s101_stage2\2026-10-29_18-27-52\model_3598.pt") },
    @{ key = "flex_s202"; path = (Join-Path $runsRoot "robocat_mainline_s202_stage2\2026-10-29_19-29-56\model_3598.pt") },
    @{ key = "flex_s303"; path = (Join-Path $runsRoot "robocat_mainline_s303_stage2\2026-10-29_20-31-58\model_3598.pt") }
)

$lockedCkpts = @(
    @{ key = "locked_s101"; path = (Join-Path $runsRoot "robocat_mocap_cheetah_fullextend_locked_s101\2026-10-28_15-13-11\model_4544.pt") },
    @{ key = "locked_s202"; path = (Join-Path $runsRoot "robocat_mocap_cheetah_fullextend_locked_s202\2026-10-28_15-26-16\model_4544.pt") },
    @{ key = "locked_s303"; path = (Join-Path $runsRoot "robocat_mocap_cheetah_fullextend_locked_s303\2026-10-28_15-39-21\model_4544.pt") }
)

Log "=== review2 CoT/gait probe batch start (speed=$Speed) ==="

foreach ($c in $flexCkpts) {
    if (-not (Test-Path $c.path)) { Log "SKIP $($c.key): checkpoint missing"; continue }
    Run-Probe $c.key $flexTask $c.path
}
foreach ($c in $lockedCkpts) {
    if (-not (Test-Path $c.path)) { Log "SKIP $($c.key): checkpoint missing"; continue }
    Run-Probe $c.key $lockedTask $c.path
}

Log "=== review2 CoT/gait probe batch done ==="
