$ErrorActionPreference = "Continue"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
$scripts = Join-Path $root "workspace\robocat\scripts"
$masterLog = Join-Path $root "workspace\robocat\reports\supplementary_experiments_master_log.txt"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $masterLog -Value $line
    Write-Host $line
}

Log "=== supplementary experiments batch start ==="

Log "--- E2: waist stiffness sweep (K100/K400) ---"
& (Join-Path $scripts "run_waist_stiffness_sweep.ps1") -Seeds @(42)
Log "--- E2 done ---"

Log "--- E4: onlyroll/onlyyaw extra seeds 404/505 ---"
& (Join-Path $scripts "run_onlyroll_onylyaw_extra_seeds.ps1") -Seeds @(404, 505)
Log "--- E4 done ---"

Log "--- E1: rigid matched curriculum (6-9 -> 8-11) seeds 101/202/303 ---"
& (Join-Path $scripts "run_rigid_matched_curriculum.ps1") -Seeds @(101, 202, 303)
Log "--- E1 done ---"

Log "--- E3: no-pitch-reward control seed 42 ---"
& (Join-Path $scripts "run_no_pitch_reward.ps1") -Seeds @(42)
Log "--- E3 done ---"

Log "=== supplementary experiments batch done ==="
