param(
    [int[]]$Seeds = @(101, 202, 303),
    [int]$Iters = 3000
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
$logFile = Join-Path $reportDir "review9_cot_warmstart_log.txt"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

$stage1Ckpt = Join-Path $runsRoot "robocat_cheetah_body2x\2026-10-27_15-19-26\model_599.pt"
$lowTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLowBand"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

function Find-LatestModel($runDir) {
    return Get-ChildItem -Path $runDir -Recurse -Filter "model_*.pt" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
}

if (-not (Test-Path $stage1Ckpt)) {
    Log "FAIL: stage1 checkpoint not found: $stage1Ckpt"
    exit 1
}

Log "=== review9 same-workpoint CoT warm-start batch start (stage1 warm-start, +$Iters iters) ==="

foreach ($s in $Seeds) {
    $exp = "robocat_review9_lowband_ws_s$s"
    Log "LowBand flexible seed=$s warm-start train (+$Iters iters, 3-4 m/s)"
    $args = @($trainPy, "--task", $lowTask, "--num_envs", "4096", "--max_iterations", "$Iters",
        "--experiment_name", $exp, "--seed", "$s", "--checkpoint", $stage1Ckpt,
        "--physics", "isaacsim_physx", "--device", "cuda:0")
    & $python @args 2>&1 | ForEach-Object {
        if ("$_" -match "Logging experiment|Training time|fatal|ERROR|Traceback") { Log "  [train] $_" }
    }
    $ck = Find-LatestModel (Join-Path $runsRoot $exp)
    if (-not $ck) { Log "FAIL seed=${s}: no checkpoint"; continue }

    $out = Join-Path $reportDir ("review9_cot_lowband_ws_s{0}_3p3.json" -f $s)
    $cargs = @($cotProbe, "--task", $lowTask, "--checkpoint", $ck, "--speed", "3.3",
        "--num_envs", "2048", "--num_steps", "300", "--skip", "50", "--mass", "16.09",
        "--out", $out, "--physics", "isaacsim_physx", "--device", "cuda:0")
    Log "CoT probe seed=$s at 3.3 m/s"
    & $python @cargs 2>&1 | ForEach-Object {
        if ("$_" -match "cmd=|CoT|\[OK\]|ERROR|Traceback|fatal") { Log "  [cot seed=$s] $_" }
    }
}

Log "=== review9 same-workpoint CoT warm-start batch done ==="
