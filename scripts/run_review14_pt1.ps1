param(
    [int[]]$Seeds = @(101, 202, 303)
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

$gaitProbe = Join-Path $robocatDir "scripts\gait_probe.py"
$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "review14_pt1_log.txt"
$resultsFile = Join-Path $reportDir "review14_pt1_results.tsv"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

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

function Invoke-Train($task, $expName, $seed, $iters) {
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
    $log = Join-Path $reportDir ("_r14_train_" + $expName + ".log")
    & $python @args *> $log
    Log "  [train] exit=$LASTEXITCODE $expName"
}

function Run-CeilingScan($key, $task, $checkpoint, $seed, $speeds) {
    $outFile = Join-Path $reportDir ("review14_{0}_s{1}.json" -f $key, $seed)
    $args = @(
        $gaitProbe, "--task", $task, "--checkpoint", $checkpoint, "--speeds", $speeds,
        "--num_envs", "2048", "--num_steps", "250", "--skip", "50",
        "--device", "cuda:0", "--out", $outFile
    )
    & $python @args 2>&1 | ForEach-Object {
        if ("$_" -match "^\[RESULT\]|cmd=|ERROR|Traceback|fatal") { Record $key $seed $_ }
    }
}

$variants = @(
    @{ key = "gallop1x_locked_rigidreward"; task = "Isaac-Velocity-Flat-RoboCat-GallopLockedRigidReward"; run = "robocat_r14_gallop1x_locked_rigidreward"; speeds = "5.0,5.5,6.0,6.5,7.0" },
    @{ key = "gallop2x_locked_rigidreward"; task = "Isaac-Velocity-Flat-RoboCat-GallopLegs2xLockedRigidReward"; run = "robocat_r14_gallop2x_locked_rigidreward"; speeds = "6.5,7.0,7.5,8.0,8.5" },
    @{ key = "gallop3x_locked_rigidreward"; task = "Isaac-Velocity-Flat-RoboCat-GallopLegs3xLockedRigidReward"; run = "robocat_r14_gallop3x_locked_rigidreward"; speeds = "6.0,6.5,7.0,7.5,8.0,8.5" },
    @{ key = "gallop4x_locked_rigidreward"; task = "Isaac-Velocity-Flat-RoboCat-GallopLegs4xLockedRigidReward"; run = "robocat_r14_gallop4x_locked_rigidreward"; speeds = "7.0,7.5,8.0,8.5,9.0,9.5" }
)

Log "=== review14 point1 start ==="
foreach ($v in $variants) {
    foreach ($s in $Seeds) {
        $expName = $v.run + "_s$s"
        Log "train $($v.key) seed=$s from scratch (800 iters)"
        Invoke-Train $v.task $expName $s 800
        $ckpt = Find-LatestModel (Join-Path $runsRoot $expName)
        if (-not $ckpt) { Log "FAIL train $($v.key) seed=${s}: no checkpoint"; continue }
        Log "ceiling scan $($v.key) seed=$s"
        Run-CeilingScan $v.key $v.task $ckpt $s $v.speeds
    }
}
Log "=== review14 point1 done ==="
