param()

$ErrorActionPreference = "Stop"

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "env\config\activate.ps1")

$python = Join-Path $root "env\isaaclab\.venv\Scripts\python.exe"
$tool = Join-Path $root "env\isaaclab\scripts\tools\convert_urdf.py"
$pkg = Join-Path $root "workspace\robocat\model\source\robots\robocat_description"
$urdf = Join-Path $pkg "urdf\robocat_body2x_fullextend_rigid.urdf"
$out = Join-Path $root "workspace\robocat\model\isaac"

& $python $tool $urdf $out --ros_package_path robocat_description $pkg
exit $LASTEXITCODE
