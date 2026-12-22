param()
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
$batchLog = Join-Path $reports "forehind_torque_log.txt"
function Log($m) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
    Add-Content -Path $batchLog -Value $line
    Write-Host $line
}

$arms = @(
    @{name="rigid_s101";  speed=7.5; task="Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchBody2xFullextend";   ckpt="robocat_rigid_basepitch_stage1_s101\2026-11-03_17-38-37\model_1798.pt"},
    @{name="rigid_s202";  speed=7.5; task="Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchBody2xFullextend";   ckpt="robocat_rigid_basepitch_stage1_s202\2026-11-03_18-46-07\model_1798.pt"},
    @{name="rigid_s303";  speed=7.5; task="Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchBody2xFullextend";   ckpt="robocat_rigid_basepitch_stage1_s303\2026-11-03_19-25-56\model_1798.pt"}
)

Log "=== forehind torque start ==="
foreach ($a in $arms) {
    $ckpt = Join-Path $logsRoot $a.ckpt
    if (-not (Test-Path $ckpt)) { Log "SKIP $($a.name): missing $ckpt"; continue }
    $out = Join-Path $reports ("forehind_{0}.json" -f $a.name)
    $log = Join-Path $reports ("_forehind_{0}.log" -f $a.name)
    Log "probe $($a.name)"
    & $python (Join-Path $robocatDir "scripts\forehind_torque_probe.py") `
        --task $a.task --checkpoint $ckpt --speeds ("{0}" -f $a.speed) `
        --num_envs 2048 --num_steps 300 --skip 50 --fall_height 0.08 --device cuda:0 --out $out `
        *> $log
    if (Test-Path $out) {
        $j = Get-Content $out -Raw | ConvertFrom-Json
        $r = $j.results[0]
        $ft = $r.front_leg.mean_abs_torque_Nm; $fp = $r.front_leg.mean_abs_power_W
        $rt = $r.rear_leg.mean_abs_torque_Nm; $rp = $r.rear_leg.mean_abs_power_W
        $share = if (($fp + $rp) -gt 0) { [math]::Round($rp / ($fp + $rp), 3) } else { 0 }
        Log ("  done {0} v={1} fall={2} frontT={3} frontP={4} rearT={5} rearP={6} rearShare={7} cot={8}" -f `
            $a.name, $r.achieved_speed, $r.fall_rate, $ft, $fp, $rt, $rp, $share, $r.cot)
    } else {
        Log "  FAIL $($a.name) (no json)"
    }
}
Log "=== forehind torque done ==="
