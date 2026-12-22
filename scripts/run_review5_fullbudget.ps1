param(
    [string]$Mode = "all"   # all | train | eval
)

$ErrorActionPreference = "Continue"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$train = Join-Path $robocatDir "scripts\train_mocap_deferred.py"
$probe = Join-Path $robocatDir "scripts\spatiotemporal_probe_deferred.py"
$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "review5_fullbudget_log.txt"
$resultsFile = Join-Path $reportDir "review5_fullbudget_results.tsv"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

function Record($key, $line) {
    Add-Content -Path $resultsFile -Value ("{0}`t{1}" -f $key, $line)
}

function Train($key, $task, $checkpoint, $seed, $iters) {
    $exp = "robocat_review5_full_$key"
    $args = @($train, "--task", $task, "--checkpoint", $checkpoint, "--num_envs", "4096",
        "--max_iterations", "$iters", "--seed", "$seed", "--experiment_name", $exp,
        "--physics", "isaacsim_physx", "--device", "cuda:0")
    Log "train $key seed=$seed iters=$iters"
    & $python @args 2>&1 | ForEach-Object {
        if ("$_" -match "ERROR|Traceback|fatal|CUDA|Permission") { Log "  [train $key] $_" }
    }
    # latest run dir of this experiment holds the final checkpoint
    $run = Get-ChildItem -LiteralPath (Join-Path $runsRoot $exp) -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name | Select-Object -Last 1
    if ($run) {
        $m = Get-ChildItem -LiteralPath $run.FullName -Filter 'model_*.pt' | Sort-Object {[int]($_.BaseName -replace 'model_','')} | Select-Object -Last 1
        Log "  -> $($run.Name)\$($m.Name)"
        return (Join-Path $run.FullName $m.Name)
    }
    return ""
}

function Eval($key, $task, $checkpoint) {
    if (-not $checkpoint -or -not (Test-Path $checkpoint)) { Log "SKIP eval $key (no checkpoint)"; return }
    $out = Join-Path $reportDir "review5_full_$key.json"
    $args = @($probe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "8.4",
        "--num_envs", "2048", "--num_steps", "300", "--skip", "50",
        "--fall_height", "0.08", "--foot_contact_height", "0.03",
        "--physics", "isaacsim_physx", "--out", $out, "--device", "cuda:0")
    Log "eval $key"
    & $python @args 2>&1 | ForEach-Object {
        if ("$_" -match "^cmd=") { Record $key $_ }
        if ("$_" -match "ERROR|Traceback|fatal|Permission") { Log "  [eval $key] $_" }
    }
}

$onlyPitchTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyPitch"
$lockedTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLocked"
$mainlineCkpt = Join-Path $runsRoot "robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt"

Log "=== review5 full-budget retrain start (Mode=$Mode) ==="

$jobs = @(
    @{ key = "onlypitch"; task = $onlyPitchTask },
    @{ key = "locked";    task = $lockedTask }
)

foreach ($j in $jobs) {
    foreach ($s in @("101", "202", "303")) {
        $key = "$($j.key)_s$s"
        if ($Mode -in @("all", "train")) {
            $ck = Train $key $j.task $mainlineCkpt $s 3000
        } else {
            $run = Get-ChildItem -LiteralPath (Join-Path $runsRoot "robocat_review5_full_$key") -Directory -ErrorAction SilentlyContinue |
                Sort-Object Name | Select-Object -Last 1
            $m = if ($run) { Get-ChildItem -LiteralPath $run.FullName -Filter 'model_*.pt' | Sort-Object {[int]($_.BaseName -replace 'model_','')} | Select-Object -Last 1 } else { $null }
            $ck = if ($m) { Join-Path $run.FullName $m.Name } else { "" }
        }
        if ($Mode -in @("all", "eval")) { Eval $key $j.task $ck }
    }
}

Log "=== review5 full-budget retrain done ==="
