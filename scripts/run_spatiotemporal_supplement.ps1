param(
    [switch]$ReferenceSpeeds
)
$ErrorActionPreference = "Continue"
$root = "D:\IsaacLabRL"
. (Join-Path $root "env\config\activate.ps1")
$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$robocatDir = Join-Path $root "workspace\robocat"
$env:PYTHONPATH = "$robocatDir;$($env:PYTHONPATH)"
$runtimeTmp = Join-Path $robocatDir ".runtime_tmp"
New-Item -ItemType Directory -Path $runtimeTmp -Force | Out-Null
$env:TMP = $runtimeTmp; $env:TEMP = $runtimeTmp
Remove-Item Env:TMPDIR -ErrorAction SilentlyContinue
$omniBin = Join-Path $root "env\isaaclab\.venv\Lib\site-packages\isaacsim\extscache\omni.usd.libs-1.0.3+187cf21b.wx64.r.cp312\bin"
$env:PATH = "$omniBin;$env:PATH"; $env:PXR_USD_WINDOWS_DLL_PATH = $omniBin

$logsRoot = Join-Path $root "workspace\logs\rsl_rl"
$reports = Join-Path $robocatDir "reports"
$batchLog = Join-Path $reports "spatiotemporal_supplement_log.txt"
function Log($m) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
    Add-Content -Path $batchLog -Value $line
    Write-Host $line
}

function Run-Probe([string]$name, [string]$task, [string]$ckpt, [double]$speed) {
    $out = Join-Path $reports ("spatiotemporal_{0}_cmd{1}.json" -f $name, $speed)
    $log = Join-Path $reports ("_spatiotemporal_{0}_cmd{1}.log" -f $name, $speed)
    Log "probe $name cmd=$speed"
    & $python (Join-Path $robocatDir "scripts\spatiotemporal_probe_deferred.py") `
        --task $task --checkpoint $ckpt --speed $speed `
        --num_envs 2048 --num_steps 300 --skip 50 --device cuda:0 --out $out `
        *> $log
    if (Test-Path $out) {
        $j = Get-Content $out -Raw | ConvertFrom-Json
        $r = $j
        Log ("  done {0} cmd={1} v={2} fall={3} freq={4} stride={5} flight={6} duty={7} cot={8} waistW={9} legW={10}" -f `
            $name, $speed, $r.achieved_speed, $r.fall_rate, $r.stride_freq_hz, $r.stride_length_m, `
            $r.flight_fraction, $r.duty_factor, $r.cot, $r.waist_mech_power_W, $r.leg_mech_power_W)
    } else {
        Log "  FAIL $name cmd=$speed (no json)"
    }
}

Log "=== spatiotemporal supplement start ==="

# ---- Part A: mainline cross-speed ----
$mainlineTask = "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextend"
$mainlineCkpt = Join-Path $logsRoot "robocat_cheetah_body2x_fullextend\2026-10-27_16-26-04\model_3945.pt"
$speedsA = @(7.0, 7.5, 8.0, 8.4, 8.5, 9.0)
if (-not (Test-Path $mainlineCkpt)) { Log "SKIP Part A: missing $mainlineCkpt" } else {
    foreach ($sp in $speedsA) { Run-Probe "mainline" $mainlineTask $mainlineCkpt $sp }
}

# ---- Part B: stock-body 4x same-speed ----
$partB = @(
    @{name="flex4x_seed42";  task="Isaac-Velocity-Flat-RoboCat-GallopLegs4x";        ckpt="robocat_galloplegs4x_rt\2026-11-29_18-28-09\model_599.pt"},
    @{name="rigid4x_seed42"; task="Isaac-Velocity-Flat-RoboCat-RigidGallop46Legs4x"; ckpt="robocat_rigidlegs4x_rt\2026-11-29_19-15-27\model_799.pt"},
    @{name="flex4x_s101";    task="Isaac-Velocity-Flat-RoboCat-GallopLegs4x";        ckpt="robocat_flex4x_s101\2026-11-29_22-14-55\model_1198.pt"},
    @{name="flex4x_s202";    task="Isaac-Velocity-Flat-RoboCat-GallopLegs4x";        ckpt="robocat_flex4x_s202\2026-11-29_22-30-33\model_1198.pt"},
    @{name="flex4x_s303";    task="Isaac-Velocity-Flat-RoboCat-GallopLegs4x";        ckpt="robocat_flex4x_s303\2026-11-29_22-41-49\model_1198.pt"},
    @{name="rigid4x_s101";   task="Isaac-Velocity-Flat-RoboCat-RigidGallop46Legs4x"; ckpt="robocat_rigid4x_s101\2026-11-30_00-50-50\model_1598.pt"},
    @{name="rigid4x_s202";   task="Isaac-Velocity-Flat-RoboCat-RigidGallop46Legs4x"; ckpt="robocat_rigid4x_s202\2026-11-30_01-02-13\model_1598.pt"},
    @{name="rigid4x_s303";   task="Isaac-Velocity-Flat-RoboCat-RigidGallop46Legs4x"; ckpt="robocat_rigid4x_s303\2026-11-30_01-13-25\model_1598.pt"}
)
$speedsB = if ($ReferenceSpeeds) { @(6.5, 7.0, 7.5) } else { @(7.0) }
foreach ($a in $partB) {
    $ckpt = Join-Path $logsRoot $a.ckpt
    if (-not (Test-Path $ckpt)) { Log "SKIP $($a.name): missing $ckpt"; continue }
    foreach ($sp in $speedsB) { Run-Probe $a.name $a.task $ckpt $sp }
}

Log "=== spatiotemporal supplement done ==="
