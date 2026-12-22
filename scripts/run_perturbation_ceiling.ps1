param()

$ErrorActionPreference = "Continue"

$root = "D:\IsaacLabRL"
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"

# The sandbox write-protects $env\data\runtime (activate.ps1's default temp dir),
# so point Python tempfile at a writable location under the workspace.
$runtimeTmp = Join-Path $robocatDir ".runtime_tmp"
New-Item -ItemType Directory -Path $runtimeTmp -Force | Out-Null
$env:TMP = $runtimeTmp
$env:TEMP = $runtimeTmp
Remove-Item Env:TMPDIR -ErrorAction SilentlyContinue

$probe = Join-Path $robocatDir "scripts\perturbation_probe_deferred.py"
$reportDir = Join-Path $robocatDir "reports"
$logFile = Join-Path $reportDir "review11_ceiling_robustness_log.txt"
$resultsFile = Join-Path $reportDir "review11_ceiling_robustness_results.tsv"
$runsRoot = Join-Path $root "env\isaaclab\logs\rsl_rl"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $logFile -Value $line
    Write-Host $line
}

# Three arms: flexible 4x at its ceiling (cmd 8.5 -> ~7.24 m/s),
# rigid 4x at its ceiling (cmd 7.0 -> ~6.58 m/s),
# and flexible 4x at cmd 7.0 as the matched-speed control (~6.59 m/s).
$arms = @(
    @{ key="flex4x_ceil";  task="Isaac-Velocity-Flat-RoboCat-GallopLegs4x";          ckpt=(Join-Path $runsRoot "robocat_galloplegs4x\2026-10-26_10-56-22\model_599.pt"); speed="8.5" },
    @{ key="rigid4x_ceil"; task="Isaac-Velocity-Flat-RoboCat-RigidGallop46Legs4x";   ckpt=(Join-Path $runsRoot "robocat_rigid_legs4x\2026-10-26_11-08-06\model_799.pt"); speed="7.0" },
    @{ key="flex4x_match"; task="Isaac-Velocity-Flat-RoboCat-GallopLegs4x";          ckpt=(Join-Path $runsRoot "robocat_galloplegs4x\2026-10-26_10-56-22\model_599.pt"); speed="7.0" }
)

function Run-Probe($key, $task, $ckpt, $speed, $mode, $extra) {
    $tag = "$key-$mode$($extra -replace ' ','_')"
    $outFile = Join-Path $reportDir "review11_$tag.json"
    $errFile = Join-Path $reportDir "review11_$tag.err.log"
    $args = @(
        $probe, "--task", $task, "--checkpoint", $ckpt, "--mode", $mode,
        "--speed", $speed, "--num_envs", "1024", "--num_steps", "300", "--skip", "50", "--step_at", "100",
        "--device", "cuda:0", "--out", $outFile
    )
    $args += $extra
    Log "probe $key mode=$mode speed=$speed extra=[$($extra -join ',')]"
    & $python @args 2>&1 | Out-File -FilePath $errFile -Encoding utf8
    if (Test-Path $outFile) {
        try {
            $j = Get-Content -LiteralPath $outFile -Raw | ConvertFrom-Json
            $row = "{0}`t{1}`t{2}`t{3}`t{4}`t{5}`t{6}" -f $key, $speed, $mode, $j.achieved_speed, $j.fall_rate, $j.recovered_frac, ($extra -join ';')
            Add-Content -Path $resultsFile -Value $row
            Log "  -> speed=$($j.achieved_speed) fall=$($j.fall_rate) recov=$($j.recovered_frac)"
        } catch {
            Log "  FAIL parse $outFile : $($_.Exception.Message)"
        }
    } else {
        Log "  FAIL no output for $tag"
        Log "  err tail: $((Get-Content -LiteralPath $errFile -Tail 5 -ErrorAction SilentlyContinue) -join ' | ')"
    }
}

Log "=== review11 ceiling robustness start ==="
if (-not (Test-Path $resultsFile)) {
    Add-Content -Path $resultsFile -Value "arm`tcmd_speed`tmode`tachieved_speed`tfall_rate`trecovered_frac`tparams"
}

foreach ($a in $arms) {
    if (-not (Test-Path $a.ckpt)) { Log "SKIP $($a.key): checkpoint missing $($a.ckpt)"; continue }
    foreach ($s in @(1.0, 1.1, 1.25)) { Run-Probe $a.key $a.task $a.ckpt $a.speed "mass" @("--mass_scale", "$s") }
    foreach ($v in @(0.3, 0.5, 0.8)) { Run-Probe $a.key $a.task $a.ckpt $a.speed "impulse" @("--impulse_vy", "$v") }
}

Log "=== review11 ceiling robustness done ==="
