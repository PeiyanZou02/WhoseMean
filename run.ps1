# Opens Whose Mean? in its own window. Uses a Python that has torch and diffusers for live Stable Diffusion, otherwise any Python.
param([switch]$NoBrowser)
$port = 8788; $here = $PSScriptRoot; $url = "http://localhost:$port/"
$comfy = "$env:USERPROFILE\Documents\ComfyUI\.venv\Scripts\python.exe"
$packages = Join-Path $here '..\..\GSD FOLDER\CHATGPT\Proseminar\WhoseMean\.venv\Lib\site-packages'
if ((Test-Path $comfy) -and (Test-Path $packages)) { $python = $comfy; $env:WHOSE_MEAN_PACKAGES = (Resolve-Path $packages).Path } else { $python = 'python' }
$serve = Join-Path $here 'serve.py'
if ($NoBrowser) { & $python $serve --port $port; exit $LASTEXITCODE }
$running = [bool](Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
if (-not $running) { $server = Start-Process $python -ArgumentList "`"$serve`"", '--port', $port -WindowStyle Hidden -PassThru }
for ($i = 0; $i -lt 40; $i++) { try { $null = Invoke-WebRequest "http://127.0.0.1:$port/sd" -UseBasicParsing -TimeoutSec 1; break } catch { Start-Sleep -Milliseconds 250 } }
$edge = "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe"
if (Test-Path $edge) {
  # A profile of its own, so the window closing also means the studio is finished
  Start-Process $edge -ArgumentList "--app=$url", "--user-data-dir=`"$env:TEMP\whose-mean-window`"", '--window-size=1600,1000', '--no-first-run', '--disable-background-mode'
  # Edge may pass the window to a process that is already there, so look for any that uses this profile
  do { Start-Sleep 3 } while (Get-CimInstance Win32_Process -Filter "Name='msedge.exe'" | Where-Object { $_.CommandLine -like '*whose-mean-window*' -and $_.CommandLine -notlike '*--type=*' })
  if ($server -and -not $server.HasExited) { & taskkill.exe /PID $server.Id /T /F | Out-Null }
} else { Start-Process $url }
