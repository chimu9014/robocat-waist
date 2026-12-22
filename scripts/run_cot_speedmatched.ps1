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
$batchLog = Join-Path $reports "cot_speedmatched_log.txt"
function Log($m) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
    Add-Content -Path $batchLog -Value $line
    Write-Host $line
}

$arms = @(
    @{name="flex4x_seed42";  task="Isaac-Velocity-Flat-RoboCat-GallopLegs4x";        ckpt="robocat_galloplegs4x_rt\2026-11-29_18-28-09\model_599.pt"},
    @{name="rigid4x_seed42"; task="Isaac-Velocity-Flat-RoboCat-RigidGallop46Legs4x"; ckpt="robocat_rigidlegs4x_rt\2026-11-29_19-15-27\model_799.pt"},
    @{name="flex4x_s101";    task="Isaac-Velocity-Flat-RoboCat-GallopLegs4x";        ckpt="robocat_flex4x_s101\2026-11-29_22-14-55\model_1198.pt"},
    @{name="flex4x_s202";    task="Isaac-Velocity-Flat-RoboCat-GallopLegs4x";        ckpt="robocat_flex4x_s202\2026-11-29_22-30-33\model_1198.pt"},
    @{name="flex4x_s303";    task="Isaac-Velocity-Flat-RoboCat-GallopLegs4x";        ckpt="robocat_flex4x_s303\2026-11-29_22-41-49\model_1198.pt"},
    @{name="rigid4x_s101";   task="Isaac-Velocity-Flat-RoboCat-RigidGallop46Legs4x"; ckpt="robocat_rigid4x_s101\2026-11-30_00-50-50\model_1598.pt"},
    @{name="rigid4x_s202";   task="Isaac-Velocity-Flat-RoboCat-RigidGallop46Legs4x"; ckpt="robocat_rigid4x_s202\2026-11-30_01-02-13\model_1598.pt"},
    @{name="rigid4x_s303";   task="Isaac-Velocity-Flat-RoboCat-RigidGallop46Legs4x"; ckpt="robocat_rigid4x_s303\2026-11-30_01-13-25\model_1598.pt"}
)

$speeds = if ($ReferenceSpeeds) { @(6.5, 7.0, 7.5) } else { @(7.0) }

Log "=== cot speedmatched start (speeds: $($speeds -join ',')) ==="
foreach ($a in $arms) {
    $ckpt = Join-Path $logsRoot $a.ckpt
    if (-not (Test-Path $ckpt)) { Log "SKIP $($a.name): missing $ckpt"; continue }
    foreach ($sp in $speeds) {
        $out = Join-Path $reports ("cot_speedmatched_{0}_{1}.json" -f $a.name, $sp)
        $log = Join-Path $reports ("_cot_speedmatched_{0}_{1}.log" -f $a.name, $sp)
        Log "probe $($a.name) speed=$sp"
        & $python (Join-Path $robocatDir "scripts\cot_probe_deferred.py") `
            --task $a.task --checkpoint $ckpt --speed $sp `
            --num_envs 2048 --num_steps 300 --skip 50 --device cuda:0 --out $out `
            *> $log
        if (Test-Path $out) {
            $j = Get-Content $out -Raw | ConvertFrom-Json
            $r = $j.results[0]
            Log "  done $($a.name) sp=$sp v=$($r.achieved_speed) fall=$($r.fall_rate) power=$($r.total_mech_power_W) cot=$($r.cot)"
        } else {
            Log "  FAIL $($a.name) sp=$sp (no json)"
        }
    }
}
Log "=== cot speedmatched done ==="
