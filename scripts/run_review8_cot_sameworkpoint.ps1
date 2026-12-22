param(
    [int[]]$Seeds = @(101, 202, 303)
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
$logFile = Join-Path $reportDir "review8_cot_log.txt"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

function Find-LatestModel($runDir) {
    return Get-ChildItem -Path $runDir -Recurse -Filter "model_*.pt" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
}

function Invoke-Train($task, $expName, $seed, $iters) {
    $args = @($trainPy, "--task", $task, "--num_envs", "4096", "--max_iterations", "$iters",
        "--experiment_name", $expName, "--seed", "$seed", "--physics", "isaacsim_physx", "--device", "cuda:0")
    & $python @args 2>&1 | ForEach-Object {
        if ("$_" -match "Logging experiment|Training time|fatal|ERROR|Traceback") { Log "  [train] $_" }
    }
}

function Run-Cot($key, $task, $ckpt, $speed) {
    $out = Join-Path $reportDir ("review8_cot_{0}_{1}.json" -f $key, ($speed -replace "\.", "p"))
    $args = @($cotProbe, "--task", $task, "--checkpoint", $ckpt, "--speed", "$speed",
        "--num_envs", "2048", "--num_steps", "300", "--skip", "50", "--mass", "16.09",
        "--out", $out, "--physics", "isaacsim_physx", "--device", "cuda:0")
    & $python @args 2>&1 | ForEach-Object {
        if ("$_" -match "cmd=|CoT|\[OK\]|ERROR|Traceback|fatal") { Log "  [cot $key] $_" }
    }
}

Log "=== review8 same-workpoint CoT batch start ==="

$lowTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLowBand"
$lockedTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLocked"

# Train low-band flexible from scratch.
foreach ($s in $Seeds) {
    $exp = "robocat_review8_lowband_s$s"
    Log "LowBand flexible seed=$s train (from scratch, 600 iters, 3-4 m/s)"
    Invoke-Train $lowTask $exp $s 600
}

# Same-workpoint CoT at 3.3 m/s: flexible low-band vs fully locked (warm-started checkpoints).
foreach ($s in $Seeds) {
    $flexCk = Find-LatestModel (Join-Path $runsRoot "robocat_review8_lowband_s$s")
    if ($flexCk) { Run-Cot "lowband_s$s" $lowTask $flexCk 3.3 }
    $lockedCk = Find-LatestModel (Join-Path $runsRoot "robocat_mocap_cheetah_fullextend_locked_s$s")
    if ($lockedCk) { Run-Cot "locked_s$s" $lockedTask $lockedCk 3.3 }
}

Log "=== review8 same-workpoint CoT batch done ==="
