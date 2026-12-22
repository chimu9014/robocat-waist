param(
    [int]$MaxAttempts = 10,
    [int]$Iterations = 600,
    [int]$NumEnvs = 4096,
    [string]$Task = "Isaac-Velocity-Flat-RoboCat-MocapGallop",
    [string]$ExperimentName = "robocat_mocap_gallop",
    [string]$Checkpoint = ""
)

$ErrorActionPreference = "Continue"
$root = "D:\IsaacLabRL"
$reportDir = Join-Path $root "workspace\robocat\reports"
$status = Join-Path $reportDir "train_mocap_gallop.status"

function Write-Status([string]$msg) {
    ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg) | Set-Content -Path $status
}

function Test-Started([string]$logPath) {
    return (Test-Path $logPath) -and (Select-String -Path $logPath -Pattern "Learning iteration" -Quiet -ErrorAction SilentlyContinue)
}

$argsBase = @(
    "-NoProfile", "-ExecutionPolicy", "Bypass",
    "-File", (Join-Path $root "workspace\robocat\scripts\train_mocap_deferred.ps1"),
    "-Iterations", "$Iterations",
    "-NumEnvs", "$NumEnvs",
    "-Task", $Task,
    "-ExperimentName", $ExperimentName,
    "-Physics", "isaacsim_physx"
)
if ($Checkpoint) {
    $argsBase += @("-Checkpoint", $Checkpoint)
}

for ($i = 1; $i -le $MaxAttempts; $i++) {
    $log = Join-Path $reportDir ("train_mocap_gallop_attempt{0}.log" -f $i)
    $err = Join-Path $reportDir ("train_mocap_gallop_attempt{0}.err.log" -f $i)
    Write-Status "attempt=$i launching (log=$([IO.Path]::GetFileName($log)))"

    $p = Start-Process -FilePath "powershell.exe" -ArgumentList $argsBase `
        -RedirectStandardOutput $log -RedirectStandardError $err -WindowStyle Hidden -PassThru

    # Wait patiently for the first learning iteration (Kit + scene creation can be slow).
    $started = $false
    for ($t = 0; $t -lt 240; $t += 20) {
        Start-Sleep -Seconds 20
        $alive = Get-Process -Id $p.Id -ErrorAction SilentlyContinue
        if (Test-Started $log) {
            $started = $true
            break
        }
        if (-not $alive) {
            break
        }
    }

    if ($started) {
        Write-Status "STARTED pid=$($p.Id) attempt=$i"
        Wait-Process -Id $p.Id -ErrorAction SilentlyContinue
        Write-Status "DONE pid=$($p.Id) attempt=$i"
        exit 0
    }

    $alive = Get-Process -Id $p.Id -ErrorAction SilentlyContinue
    if ($alive) {
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        Write-Status "TIMEOUT_NO_ITER attempt=$i retrying"
    } else {
        Write-Status "EXITED_NO_ITER attempt=$i retrying"
    }
    Start-Sleep -Seconds 5
}

Write-Status "FAILED_ALL_ATTEMPTS"
exit 1
