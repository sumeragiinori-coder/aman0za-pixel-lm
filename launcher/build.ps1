# Build N0A_Studio.exe and N0A_Train.exe into the folder above "aman0za".
# Uses the C# compiler that ships with Windows (.NET Framework 4.x).
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$dist = Split-Path -Parent (Split-Path -Parent $here)
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$src = Join-Path $here 'N0A.cs'
$ico = Join-Path $here 'n0a.ico'
if (-not (Test-Path $ico)) { & (Join-Path $here '..\.venv\Scripts\python.exe') (Join-Path $here 'make_icon.py') $ico }
& $csc /nologo /optimize /target:exe /define:STUDIO "/win32icon:$ico" "/out:$(Join-Path $dist 'N0A_Studio.exe')" $src
if ($LASTEXITCODE) { throw 'build failed (Studio)' }
& $csc /nologo /optimize /target:exe /define:TRAIN "/win32icon:$ico" "/out:$(Join-Path $dist 'N0A_Train.exe')" $src
if ($LASTEXITCODE) { throw 'build failed (Train)' }
& $csc /nologo /optimize /target:winexe /codepage:65001 /r:System.Windows.Forms.dll "/win32icon:$ico" "/out:$(Join-Path $dist 'N0A_Verify.exe')" (Join-Path $here 'N0A_Verify.cs')
if ($LASTEXITCODE) { throw 'build failed (Verify)' }
Write-Output "built: $dist\N0A_Studio.exe, $dist\N0A_Train.exe, $dist\N0A_Verify.exe"
