# Verifies the backend on a real machine (written for Windows 10/11 PowerShell 5.1 or 7+).
#
#   powershell -ExecutionPolicy Bypass -File scripts\verify_windows.ps1
#
# What it does: copies the backend source (code only) into a fresh temp folder, builds a fresh
# virtual environment there, runs the tests and migrations, starts the real server on a free
# localhost port, exercises the auth API, then deletes everything it created.
# It never reads your .env, never touches your real database, and never writes into the repo
# except verify_report.txt. Exit code 0 = all checks passed, 1 = at least one failed.
# ASCII only on purpose (Windows PowerShell 5.1 reads scripts using the system code page).

$ErrorActionPreference = "Continue"
$isWin = ($env:OS -eq "Windows_NT")
$root = Split-Path -Parent $PSScriptRoot
$srcBackend = Join-Path $root "backend"
$report = Join-Path $root "verify_report.txt"
$runId = [guid]::NewGuid().ToString("N").Substring(0, 8)
$work = Join-Path ([System.IO.Path]::GetTempPath()) ("pai_verify_" + $runId)
$bk = Join-Path $work "backend"
$venv = Join-Path $work "venv"
$results = New-Object System.Collections.ArrayList
$server = $null
$savedEnv = @{ PAI_SECRET_KEY = $env:PAI_SECRET_KEY; PAI_DATABASE_URL = $env:PAI_DATABASE_URL; PAI_ENV = $env:PAI_ENV }
$logTail = ""

function Record($name, $ok, $detail) {
    $status = if ($ok) { "PASS" } else { "FAIL" }
    $line = "$status  $name"
    if ($detail) { $line = "$line  [$detail]" }
    [void]$results.Add($line)
    Write-Host $line
}

function Tail($text, $n) {
    if (-not $text) { return "" }
    $lines = @($text -split "`r?`n" | Where-Object { $_.Trim() -ne "" })
    if ($lines.Count -gt $n) { $lines = $lines[($lines.Count - $n)..($lines.Count - 1)] }
    return ($lines -join " | ")
}

# Runs a native command, returns @{ Code; Output }. Never throws.
function Run($exe, $argList) {
    $out = ""
    $code = -1
    try {
        $out = (& $exe @argList 2>&1 | Out-String)
        $code = $LASTEXITCODE
    } catch {
        $out = "$_"
    }
    return @{ Code = $code; Output = $out }
}

function Http($method, $url, $body, $token) {
    $headers = @{}
    if ($token) { $headers["Authorization"] = "Bearer $token" }
    try {
        if ($body) {
            $r = Invoke-WebRequest -Method $method -Uri $url -Headers $headers -Body ($body | ConvertTo-Json) -ContentType "application/json" -UseBasicParsing -TimeoutSec 20
        } else {
            $r = Invoke-WebRequest -Method $method -Uri $url -Headers $headers -UseBasicParsing -TimeoutSec 20
        }
        return @{ Status = [int]$r.StatusCode; Body = [string]$r.Content }
    } catch {
        $code = 0
        if ($_.Exception.Response) { $code = [int]$_.Exception.Response.StatusCode }
        return @{ Status = $code; Body = "" }
    }
}

function Find-Python {
    $candidates = @(@("python"), @("py", "-3"), @("python3"))
    foreach ($c in $candidates) {
        if (-not (Get-Command $c[0] -ErrorAction SilentlyContinue)) { continue }
        $extra = @()
        if ($c.Count -gt 1) { $extra = $c[1..($c.Count - 1)] }
        $r = Run $c[0] ($extra + @("--version"))
        # The Microsoft Store "python" stub exits non-zero and prints no version.
        if ($r.Code -eq 0 -and $r.Output -match "Python (\d+)\.(\d+)\.(\d+)") {
            return @{ Exe = $c[0]; Extra = $extra; Major = [int]$Matches[1]; Minor = [int]$Matches[2]; Text = $Matches[0] }
        }
    }
    return $null
}

try {
    # ---- 0. Python ----
    $py0 = Find-Python
    if (-not $py0) {
        Record "python found" $false "no working python; install Python 3.11+ from python.org (not the Store stub) and re-run"
        throw "python missing"
    }
    Record "python found" $true $py0.Text
    $okVer = ($py0.Major -gt 3) -or (($py0.Major -eq 3) -and ($py0.Minor -ge 11))
    Record "python >= 3.11" $okVer $py0.Text
    if (-not $okVer) { throw "python too old" }

    # ---- 1. Fresh working copy: code only (whitelist), no .env, no data, no caches ----
    New-Item -ItemType Directory -Path $bk -Force | Out-Null
    foreach ($item in @("app", "migrations", "tests", "config", "scripts", "alembic.ini", "pyproject.toml")) {
        $from = Join-Path $srcBackend $item
        if (-not (Test-Path $from)) { Record "source item present: $item" $false $from; throw "source incomplete" }
        Copy-Item -Path $from -Destination $bk -Recurse -Force
    }
    Get-ChildItem -Path $bk -Recurse -Force -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue |
        ForEach-Object { Remove-Item -Recurse -Force $_.FullName -ErrorAction SilentlyContinue }
    Record "fresh working copy created" (Test-Path (Join-Path $bk "app")) $work

    # ---- 2. Fresh venv + dependencies ----
    $r = Run $py0.Exe ($py0.Extra + @("-m", "venv", $venv))
    if ($isWin) { $py = Join-Path $venv "Scripts\python.exe" } else { $py = Join-Path $venv "bin/python" }
    Record "venv created" ((($r.Code -eq 0)) -and (Test-Path $py)) (Tail $r.Output 3)
    if (-not (Test-Path $py)) { throw "venv failed" }

    Set-Location $bk
    $r = Run $py @("-m", "pip", "install", "--disable-pip-version-check", "-e", ".[dev]")
    Record "pip install (runtime + dev deps)" ($r.Code -eq 0) $(if ($r.Code -ne 0) { Tail $r.Output 6 } else { "" })
    if ($r.Code -ne 0) { throw "pip install failed" }

    # ---- 3. Isolated settings (process-local; restored in finally) ----
    $secretR = Run $py @("-c", "import secrets; print(secrets.token_urlsafe(48))")
    $env:PAI_SECRET_KEY = $secretR.Output.Trim()
    $dbFile = Join-Path $work "verify.db"
    $env:PAI_DATABASE_URL = "sqlite:///" + $dbFile.Replace("\", "/")
    $env:PAI_ENV = "verify"

    # ---- 4. Tests ----
    $r = Run $py @("-m", "pytest", "-q", "-p", "no:cacheprovider")
    $summary = Tail $r.Output 1
    Record "pytest suite" (($r.Code -eq 0) -and ($r.Output -notmatch "failed|error")) $summary

    # ---- 5. Migrations on a brand-new database ----
    $r = Run $py @("-m", "alembic", "upgrade", "head")
    Record "alembic upgrade head (new database)" ($r.Code -eq 0) $(if ($r.Code -ne 0) { Tail $r.Output 4 } else { "" })
    $r = Run $py @("-m", "alembic", "current")
    Record "alembic current is head" (($r.Code -eq 0) -and ($r.Output -match "\(head\)")) (Tail $r.Output 1)
    $r = Run $py @("-m", "alembic", "check")
    Record "alembic check (models match migrations)" ($r.Code -eq 0) $(if ($r.Code -ne 0) { Tail $r.Output 4 } else { "" })

    # ---- 6. Real server on a free localhost port ----
    $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, 0)
    $listener.Start()
    $port = ([System.Net.IPEndPoint]$listener.LocalEndpoint).Port
    $listener.Stop()
    $outLog = Join-Path $work "uvicorn.out.log"
    $errLog = Join-Path $work "uvicorn.err.log"
    $spArgs = @{
        FilePath = $py
        ArgumentList = @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$port")
        PassThru = $true
        RedirectStandardOutput = $outLog
        RedirectStandardError = $errLog
        WorkingDirectory = $bk
    }
    if ($isWin) { $spArgs["WindowStyle"] = "Hidden" }
    $server = Start-Process @spArgs
    $base = "http://127.0.0.1:$port"
    $up = $false
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 500
        if ($server.HasExited) { break }
        if ((Http "GET" "$base/v1/health" $null $null).Status -eq 200) { $up = $true; break }
    }
    $detail = ""
    if (-not $up) {
        $logTail = ""
        if (Test-Path $errLog) { $logTail = Tail (Get-Content -Raw $errLog) 6 }
        $detail = "port $port; " + $logTail
    }
    Record "server starts, /v1/health answers" $up $detail

    if ($up) {
        $pw = "a-long-password-123"
        $x = Http "GET" "$base/v1/auth/setup-status" $null $null
        Record "setup-status says setup required" (($x.Status -eq 200) -and ($x.Body -match "true")) "status $($x.Status)"
        $x = Http "POST" "$base/v1/auth/setup" @{ username = "verify"; password = $pw } $null
        Record "first-user setup -> 201" ($x.Status -eq 201) "status $($x.Status)"
        $x = Http "POST" "$base/v1/auth/setup" @{ username = "second"; password = $pw } $null
        Record "second setup refused -> 403" ($x.Status -eq 403) "status $($x.Status)"
        $x = Http "POST" "$base/v1/auth/login" @{ username = "verify"; password = "wrong-password-123" } $null
        Record "wrong password -> 401" ($x.Status -eq 401) "status $($x.Status)"
        $login = Http "POST" "$base/v1/auth/login" @{ username = "verify"; password = $pw } $null
        Record "login -> 200" ($login.Status -eq 200) "status $($login.Status)"
        if ($login.Status -eq 200) {
            $tok = $login.Body | ConvertFrom-Json
            $x = Http "GET" "$base/v1/auth/me" $null $tok.access_token
            Record "/me with token -> 200" ($x.Status -eq 200) "status $($x.Status)"
            $x = Http "GET" "$base/v1/auth/me" $null $null
            Record "/me without token -> 401" ($x.Status -eq 401) "status $($x.Status)"
            $x = Http "POST" "$base/v1/auth/refresh" @{ refresh_token = $tok.refresh_token } $null
            Record "refresh -> 200" ($x.Status -eq 200) "status $($x.Status)"
            $x = Http "POST" "$base/v1/auth/refresh" @{ refresh_token = $tok.refresh_token } $null
            Record "replayed refresh token -> 401" ($x.Status -eq 401) "status $($x.Status)"
        }
    }
} catch {
    Record "script aborted" $false "$_"
} finally {
    # ---- Cleanup: stop server, restore environment, delete everything we created ----
    if ($server) {
        try { if (-not $server.HasExited) { Stop-Process -Id $server.Id -Force; [void]$server.WaitForExit(8000) } } catch { }
    }
    $env:PAI_SECRET_KEY = $savedEnv.PAI_SECRET_KEY
    $env:PAI_DATABASE_URL = $savedEnv.PAI_DATABASE_URL
    $env:PAI_ENV = $savedEnv.PAI_ENV
    Set-Location $root
    $cleaned = $false
    for ($i = 0; $i -lt 5; $i++) {
        Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
        if (-not (Test-Path $work)) { $cleaned = $true; break }
        Start-Sleep -Seconds 1
    }
    Record "temporary files removed" $cleaned $(if (-not $cleaned) { "could not delete $work (delete it manually)" } else { "" })
}

$failed = @($results | Where-Object { $_ -like "FAIL*" }).Count
$passed = $results.Count - $failed
$summaryLine = "Verification result: $passed passed, $failed failed"
Write-Host ""
Write-Host $summaryLine
$osText = [System.Environment]::OSVersion.VersionString
$header = @($summaryLine, "Date: $(Get-Date -Format s)", "OS: $osText", "PowerShell: $($PSVersionTable.PSVersion)", "Python: $(if ($py0) { $py0.Text } else { 'n/a' })", "")
($header + $results) | Set-Content -Encoding ASCII -Path $report
Write-Host "Report written to $report"
if ($failed -gt 0) { exit 1 } else { exit 0 }
