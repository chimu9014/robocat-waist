param(
    [ValidateSet("symmetric", "dim", "all")]
    [string]$Mode = "all",
    [int[]]$LockSeeds = @(101, 202, 303),
    [int[]]$GallopSeeds = @(101, 202, 303)
)

$ErrorActionPreference = "Continue"

$root = "D:\IsaacLabRL"
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$runtimeTmp = Join-Path $robocatDir ".runtime_tmp"
New-Item -ItemType Directory -Path $runtimeTmp -Force | Out-Null
$env:TMP = $runtimeTmp
$env:TEMP = $runtimeTmp
Remove-Item Env:TMPDIR -ErrorAction SilentlyContinue
$omniBin = Join-Path $root "env\isaaclab\.venv\Lib\site-packages\isaacsim\extscache\omni.usd.libs-1.0.3+187cf21b.wx64.r.cp312\bin"
$env:PATH = "$omniBin;$env:PATH"
$env:PXR_USD_WINDOWS_DLL_PATH = $omniBin

$trainDeferredPy = Join-Path $robocatDir "scripts\train_mocap_deferred.py"
$ablationProbe = Join-Path $robocatDir "scripts\waist_ablation_probe.py"
$gaitProbe = Join-Path $robocatDir "scripts\gait_probe.py"

$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "review13_batch_log.txt"
$resultsFile = Join-Path $reportDir "review13_batch_results.tsv"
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

function Invoke-DeferredTrain($task, $expName, $checkpoint, $seed, $iters) {
    $args = @(
        $trainDeferredPy, "--task", $task, "--num_envs", "4096", "--max_iterations", "$iters",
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

function Invoke-IsaaclabTrain($task, $expName, $checkpoint, $seed, $iters) {
    $args = @(
        "-m", "isaaclab", "train",
        "--task", $task,
        "--rl_library", "rsl_rl",
        "--num_envs", "4096",
        "--max_iterations", "$iters",
        "--viz", "none",
        "--device", "cuda:0",
        "--external_callback", "robocat_tasks.register_tasks",
        "physics=isaacsim_physx",
        "--seed", "$seed",
        "--experiment_name", $expName
    )
    if ($checkpoint -and (Test-Path $checkpoint)) {
        $args += @("--checkpoint", $checkpoint)
        $args += @("--no-resume_optimizer_state")
    }
    $log = Join-Path $reportDir ("_r13_train_" + $expName + ".log")
    & $python @args *> $log
    Log "  [train] exit=$LASTEXITCODE $expName"
}

function Run-AblationSpeed($phase, $key, $task, $checkpoint, $seed) {
    $args = @(
        $ablationProbe, "--task", $task, "--checkpoint", $checkpoint, "--speed", "8.4",
        "--num_envs", "1024", "--num_steps", "300", "--skip", "50",
        "--seed", "$seed", "--device", "cuda:0"
    )
    $out = & $python @args 2>&1
    foreach ($l in $out) {
        if ("$l" -match "^\[RESULT\]") { Record $phase $key $seed $l }
    }
}

function Run-CeilingScan($phase, $key, $task, $checkpoint, $seed, $speeds) {
    $outFile = Join-Path $reportDir ("review13_{0}_{1}_s{2}.json" -f $phase, $key, $seed)
    $args = @(
        $gaitProbe, "--task", $task, "--checkpoint", $checkpoint, "--speeds", $speeds,
        "--num_envs", "2048", "--num_steps", "250", "--skip", "50",
        "--device", "cuda:0", "--out", $outFile
    )
    & $python @args 2>&1 | ForEach-Object {
        if ("$_" -match "^\[RESULT\]|cmd=|ERROR|Traceback|fatal") { Record $phase $key $seed $_ }
    }
}

$mainlineCkpt = Join-Path $runsRoot "robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt"

$lockVariants = @(
    @{ key = "lockpitch_npr"; task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockPitchNoPitchRew"; run = "robocat_r13_lockpitch_npr" },
    @{ key = "lockroll_npr";  task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockRollNoPitchRew";  run = "robocat_r13_lockroll_npr" },
    @{ key = "lockyaw_npr";   task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockYawNoPitchRew";   run = "robocat_r13_lockyaw_npr" },
    @{ key = "locked_npr";    task = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockedNoPitchRew";    run = "robocat_r13_locked_npr" }
)

$gallopVariants = @(
    @{ key = "gallop1x_locked"; task = "Isaac-Velocity-Flat-RoboCat-GallopLocked";        run = "robocat_r13_gallop1x_locked"; speeds = "5.0,5.5,6.0,6.5,7.0" },
    @{ key = "gallop2x_locked"; task = "Isaac-Velocity-Flat-RoboCat-GallopLegs2xLocked"; run = "robocat_r13_gallop2x_locked"; speeds = "6.5,7.0,7.5,8.0,8.5" },
    @{ key = "gallop3x_locked"; task = "Isaac-Velocity-Flat-RoboCat-GallopLegs3xLocked"; run = "robocat_r13_gallop3x_locked"; speeds = "6.0,6.5,7.0,7.5,8.0,8.5" },
    @{ key = "gallop4x_locked"; task = "Isaac-Velocity-Flat-RoboCat-GallopLegs4xLocked"; run = "robocat_r13_gallop4x_locked"; speeds = "7.0,7.5,8.0,8.5,9.0,9.5" }
)

Log "=== review13 batch start mode=$Mode ==="

# Phase A: symmetric reward control on the main channel ablation (no waist-pitch reward).
if ($Mode -in @("symmetric", "all")) {
    Log "--- Phase A: lock arms without waist-pitch reward ---"
    if (-not (Test-Path $mainlineCkpt)) {
        $mainlineCkpt = Find-LatestModel (Join-Path $runsRoot "robocat_cheetah_body2x_fullextend")
        Log "mainline checkpoint fallback: $mainlineCkpt"
    }
    if (-not $mainlineCkpt) { Log "FAIL: no mainline checkpoint"; exit 1 }
    foreach ($v in $lockVariants) {
        foreach ($s in $LockSeeds) {
            $expName = $v.run + "_s$s"
            Log "train $($v.key) seed=$s (+600 iters, no pitch reward)"
            Invoke-DeferredTrain $v.task $expName $mainlineCkpt $s 600
            $ckpt = Find-LatestModel (Join-Path $runsRoot $expName)
            if (-not $ckpt) { Log "FAIL train $($v.key) seed=${s}: no checkpoint"; continue }
            Log "eval $($v.key) seed=$s at 8.4 m/s"
            Run-AblationSpeed "symm" $v.key $v.task $ckpt $s
        }
    }
}

# Phase B: action-dimension matching control (16-dim frozen waist vs 12-dim rigid).
if ($Mode -in @("dim", "all")) {
    Log "--- Phase B: 16-dim locked-waist gallop ceiling ---"
    foreach ($v in $gallopVariants) {
        foreach ($s in $GallopSeeds) {
            $expName = $v.run + "_s$s"
            Log "train $($v.key) seed=$s from scratch (800 iters)"
            Invoke-IsaaclabTrain $v.task $expName "" $s 800
            $ckpt = Find-LatestModel (Join-Path $runsRoot $expName)
            if (-not $ckpt) { Log "FAIL train $($v.key) seed=${s}: no checkpoint"; continue }
            Log "ceiling scan $($v.key) seed=$s"
            Run-CeilingScan "dim" $v.key $v.task $ckpt $s $v.speeds
        }
    }
}

Log "=== review13 batch done ==="
