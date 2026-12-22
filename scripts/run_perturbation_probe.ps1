param()

$ErrorActionPreference = "Continue"

$root = "D:\IsaacLabRL"
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

$probe = Join-Path $robocatDir "scripts\perturbation_probe_deferred.py"
$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "review10_perturbation_log.txt"
$resultsFile = Join-Path $reportDir "review10_perturbation_results.tsv"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

$arms = @(
    @{ key="flex";      task="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextend";       ckpt=(Join-Path $runsRoot "robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt") },
    @{ key="locked";    task="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLocked";  ckpt=(Join-Path $runsRoot "robocat_mocap_cheetah_fullextend_locked_s101\2026-10-28_15-13-11\model_4544.pt") },
    @{ key="lockpitch"; task="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockPitch"; ckpt=(Join-Path $runsRoot "robocat_mocap_cheetah_fullextend_lockpitch_s101\2026-10-28_15-53-25\model_4544.pt") },
    @{ key="onlypitch"; task="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyPitch"; ckpt=(Join-Path $runsRoot "robocat_mocap_cheetah_fullextend_onlypitch_s101\2026-10-28_18-16-13\model_4544.pt") }
)

function Run-Probe($key, $task, $ckpt, $mode, $extra) {
    $tag = "$key-$mode$($extra -replace ' ','_')"
    $outFile = Join-Path $reportDir "perturb_$tag.json"
    $args = @(
        $probe, "--task", $task, "--checkpoint", $ckpt, "--mode", $mode,
        "--speed", "8.4", "--num_envs", "1024", "--num_steps", "300", "--skip", "50", "--step_at", "100",
        "--device", "cuda:0", "--out", $outFile
    )
    $args += $extra
    Log "probe $key mode=$mode extra=[$($extra -join ',')]"
    & $python @args 2>&1 | Out-Null
    if (Test-Path $outFile) {
        try {
            $j = Get-Content -LiteralPath $outFile -Raw | ConvertFrom-Json
            $row = "{0}`t{1}`t{2}`t{3}`t{4}`t{5}`t{6}" -f $key, $mode, $j.achieved_speed, $j.fall_rate, $j.max_abs_roll_deg, $j.recovered_frac, ($extra -join ';')
            Add-Content -Path $resultsFile -Value $row
            Log "  -> speed=$($j.achieved_speed) fall=$($j.fall_rate) roll=$($j.max_abs_roll_deg) recov=$($j.recovered_frac)"
        } catch {
            Log "  FAIL to parse $outFile : $($_.Exception.Message)"
        }
    } else {
        Log "  FAIL no output for $tag"
    }
}

Log "=== review10 perturbation robustness sweep start ==="
if (-not (Test-Path $resultsFile)) {
    Add-Content -Path $resultsFile -Value "arm`tmode`tachieved_speed`tfall_rate`tmax_abs_roll_deg`trecovered_frac`tparams"
}

foreach ($a in $arms) {
    if (-not (Test-Path $a.ckpt)) { Log "SKIP $($a.key): checkpoint missing $($a.ckpt)"; continue }
    # mass
    foreach ($s in @(1.0, 1.1, 1.25)) { Run-Probe $a.key $a.task $a.ckpt "mass" @("--mass_scale", "$s") }
    # lateral impulse
    foreach ($v in @(0.3, 0.5, 0.8)) { Run-Probe $a.key $a.task $a.ckpt "impulse" @("--impulse_vy", "$v") }
    # forward speed step
    Run-Probe $a.key $a.task $a.ckpt "speed_step" @("--speed_hi", "9.5")
}

Log "=== review10 perturbation robustness sweep done ==="
