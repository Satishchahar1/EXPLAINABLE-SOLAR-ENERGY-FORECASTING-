param([switch]$Once, [string]$ResourceGate, [switch]$CheckClassification)
$ErrorActionPreference = 'Stop'
$thesisRoot = Split-Path $PSScriptRoot -Parent
$evidenceDir = Join-Path $thesisRoot 'evidence/resume_20261013'
$venvExecutable = Join-Path $thesisRoot '.venv/Scripts/python.exe'
$notebookExecutable = Join-Path $thesisRoot 'evidence/stage2_audit/.notebook_runtime/Scripts/python.exe'
$parallelScript = Join-Path $PSScriptRoot 'parallel_explanation_runner.py'
$finalHelperScript = Join-Path $thesisRoot 'evidence/sarima_parallel_final/parallel_final_helper.py'
$finalHelperTestScript = Join-Path $thesisRoot 'evidence/sarima_parallel_final/test_parallel_final_helper.py'
function Test-FinalSarimaCommand([string]$CommandLine) {
    $normal = $CommandLine.Replace('/', '\')
    foreach ($path in @($finalHelperScript, $finalHelperTestScript)) {
        if ($normal -match ('(?<![^\s"])' + [regex]::Escape($path) + '(?=["\s]|$)')) { return $true }
    }
    return $false
}
function Get-ParallelWorkerCpu([string]$CommandLine) {
    $normal = $CommandLine.Replace('/', '\')
    if ($normal -notmatch ([regex]::Escape($parallelScript) + '(?=["\s]|$)') -or
        $normal -notmatch '(?<!\S)--worker(?=\s|$)') { return $null }
    if ($normal -notmatch '(?<!\S)--cpu\s+(1[6-9]|2[0-3])(?=\s|$)') {
        throw 'Known parallel explanation worker has an invalid or absent CPU allocation.'
    }
    return [int]$Matches[1]
}
if ($CheckClassification) {
    $valid = '"python.exe" -X utf8 "' + $parallelScript + '" --worker --cpu 16 --partition h4_2018-10'
    if ((Get-ParallelWorkerCpu $valid) -ne 16) { throw 'Quoted worker classification failed' }
    if ((Get-ParallelWorkerCpu $valid.Replace('--cpu 16', '--cpu 23')) -ne 23) { throw 'Upper CPU boundary failed' }
    if ($null -ne (Get-ParallelWorkerCpu 'python.exe unrelated.py --worker --cpu 16')) { throw 'Unrelated process classified as owned worker' }
    if ($null -ne (Get-ParallelWorkerCpu $valid.Replace('--worker ', ''))) { throw 'Controller incorrectly classified as worker' }
    if ($null -ne (Get-ParallelWorkerCpu $valid.Replace('parallel_explanation_runner.py', 'parallel_explanation_runner.py.other'))) { throw 'Non-exact script classified as worker' }
    foreach ($invalid in 15,24,161) {
        $failed = $false
        try { Get-ParallelWorkerCpu $valid.Replace('--cpu 16', "--cpu $invalid") | Out-Null } catch { $failed = $true }
        if (-not $failed) { throw "Invalid CPU $invalid was accepted" }
    }
    $finalCommand = '"python.exe" -X utf8 "' + $finalHelperScript + '" --workers 2'
    if (-not (Test-FinalSarimaCommand $finalCommand)) { throw 'Final helper exact-path classification failed' }
    if (-not (Test-FinalSarimaCommand $finalCommand.Replace('\','/'))) { throw 'Final helper slash normalization failed' }
    if (-not (Test-FinalSarimaCommand ('python.exe "' + $finalHelperTestScript + '"'))) { throw 'Final helper test classification failed' }
    if (Test-FinalSarimaCommand $finalCommand.Replace('.py"', '.py.other"')) { throw 'Final helper suffix incorrectly accepted' }
    if (Test-FinalSarimaCommand 'python.exe unrelated/parallel_final_helper.py') { throw 'Unrelated final helper incorrectly accepted' }
    if (Test-FinalSarimaCommand $finalCommand.Replace($finalHelperScript, ('unrelated' + $finalHelperScript))) { throw 'Final helper prefix incorrectly accepted' }
    @{status='passed'; checks=14; scope='worker CLI classification boundaries only'} | ConvertTo-Json
    exit 0
}
if (-not $ResourceGate) { throw 'An immutable resource gate is required for monitor v4.' }
$gate = Get-Content -LiteralPath $ResourceGate -Raw | ConvertFrom-Json
$currentHash = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($gate.status -ne 'authorized' -or $gate.monitor_sha256 -ne $currentHash) {
    throw 'Monitor source does not match the authorized immutable resource gate.'
}
$stopFlag = Join-Path $evidenceDir 'stop_resource_monitor.flag'
$reportPath = Join-Path $evidenceDir 'resource_guard_v4.json'
$diagnosticPath = Join-Path $evidenceDir 'resource_guard_v4_events.log'
$cpuTotal = (Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors
if ($cpuTotal -ne 32) { throw 'This dated affinity allocation requires the verified 32-CPU machine.' }
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]16777216
$peakRssGb = 0.0
$samples = 0
$verifiedProcesses = @{}
$currentVerified = @{}
function Stop-VerifiedProcesses($First, $Second) {
    $seen = @{}
    foreach ($record in @($First.Values) + @($Second.Values)) {
        $process = $record.process
        if ($seen.ContainsKey($record.key)) { continue }
        $seen[$record.key] = $true
        try {
            # The retained Process.Handle pins the exact process inspected above.
            # Kill that process object; never resolve a recycled PID for stopping.
            if (-not $process.HasExited) { $process.Kill() }
        } catch { Write-Error -ErrorAction Continue "Unable to stop verified process $($record.key): $_" }
    }
}
try {
do {
    $inventory = @(Get-CimInstance Win32_Process)
    $candidates = @($inventory | Where-Object {
        $_.Name -eq 'python.exe' -and $_.ExecutablePath -and
        ($_.ExecutablePath -eq $venvExecutable -or $_.ExecutablePath -eq $notebookExecutable)
    })
    # A child can use the same venv executable as its parent. Classify it by
    # ancestry, not as a new generic side job merely because its CLI is -c.
    $byId = @{}
    $candidateIds = @{}
    foreach ($entry in $inventory) { $byId[[int]$entry.ProcessId] = $entry }
    foreach ($entry in $candidates) { $candidateIds[[int]$entry.ProcessId] = $true }
    $roots = @($candidates | Where-Object {
        $workerCpu = Get-ParallelWorkerCpu $_.CommandLine
        $ancestor = [int]$_.ParentProcessId
        $nested = $false
        $visited = @{}
        while ($byId.ContainsKey($ancestor) -and -not $visited.ContainsKey($ancestor)) {
            if ($candidateIds.ContainsKey($ancestor)) { $nested = $true; break }
            $visited[$ancestor] = $true
            $ancestor = [int]$byId[$ancestor].ParentProcessId
        }
        (-not $nested) -or ($null -ne $workerCpu)
    })
    $owned = @{}
    foreach ($entry in $roots) {
        $role = 'side'
        $mask = 16777216
        $workerCpu = Get-ParallelWorkerCpu $entry.CommandLine
        if ($null -ne $workerCpu) { $role = 'explanation_worker'; $mask = [long]1 -shl $workerCpu }
        elseif ((Test-FinalSarimaCommand $entry.CommandLine) -or $entry.CommandLine -match 'sarima_runner\.py|parallel_h[0-9]+_helper\.py') { $role = 'sarima'; $mask = 16777215 }
        elseif ($entry.CommandLine -match 'tree_runner\.py') { $role = 'tree'; $mask = 255 }
        $owned[[int]$entry.ProcessId] = @{role=$role; mask=$mask; root=[int]$entry.ProcessId}
    }
    do {
        $added = $false
        foreach ($entry in $inventory) {
            if ($owned.ContainsKey([int]$entry.ParentProcessId) -and -not $owned.ContainsKey([int]$entry.ProcessId)) {
                $owned[[int]$entry.ProcessId] = $owned[[int]$entry.ParentProcessId].Clone()
                $added = $true
            }
        }
    } while ($added)
    $rows = @()
    $currentVerified = @{}
    foreach ($taskPid in @($owned.Keys)) {
        try {
            $process = Get-Process -Id $taskPid -ErrorAction Stop
            $null = $process.Handle
            $startTime = $process.StartTime.ToUniversalTime()
            if ([Math]::Abs(($startTime - $byId[$taskPid].CreationDate.ToUniversalTime()).TotalMilliseconds) -gt 1) {
                $process.Dispose()
                throw "Process identity changed during inventory for PID $taskPid"
            }
            $currentVerified[$taskPid] = @{process=$process; key="$taskPid/$($startTime.Ticks)"}
            $expected = [long]$owned[$taskPid].mask
            if ($process.ProcessorAffinity.ToInt64() -ne $expected) { $process.ProcessorAffinity = [IntPtr]$expected }
            $process.Refresh()
            if ($process.ProcessorAffinity.ToInt64() -ne $expected) { throw "Affinity enforcement failed for owned PID $taskPid" }
            $rows += [pscustomobject]@{pid=$taskPid; role=$owned[$taskPid].role; root_pid=$owned[$taskPid].root; affinity=$expected; rss_bytes=$process.WorkingSet64}
        } catch [Microsoft.PowerShell.Commands.ProcessCommandException] {
            # A completed owned process may disappear during the bounded inventory.
        } catch [System.InvalidOperationException] {
            if (Get-Process -Id $taskPid -ErrorAction SilentlyContinue) { throw }
        }
    }
    $rssGb = ($rows | Measure-Object rss_bytes -Sum).Sum / 1GB
    foreach ($record in $verifiedProcesses.Values) { $record.process.Dispose() }
    $verifiedProcesses = $currentVerified
    $peakRssGb = [Math]::Max($peakRssGb, $rssGb)
    $samples++
    $status = 'enforced'
    if ($rssGb -gt 24) { $status = 'halted_memory_limit' }
    $report = [pscustomobject]@{
        status=$status; recorded_utc=[DateTime]::UtcNow.ToString('o'); samples=$samples;
        aggregate_rss_gb=$rssGb; peak_sampled_rss_gb=$peakRssGb; soft_memory_limit_gb=24;
        maximum_cpu_union=25; machine_logical_cpus=$cpuTotal; maximum_cpu_union_percent=78.125;
        monitor_sha256=$currentHash; resource_gate_sha256=(Get-FileHash -LiteralPath $ResourceGate -Algorithm SHA256).Hash.ToLowerInvariant();
        roots_matched_by_exact_executable_path=$roots.Count; processes=$rows;
        scope='Active-session resource guard. Restricts only exact Liverpool research environments and descendants. No research-source modification.'
    }
    $temporary = "$reportPath.tmp"
    $report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $temporary -Encoding utf8
    $published = $false
    for ($attempt = 0; $attempt -lt 15; $attempt++) {
        try {
            Move-Item -LiteralPath $temporary -Destination $reportPath -Force
            $published = $true
            break
        } catch [System.IO.IOException] { Start-Sleep -Milliseconds 40 }
          catch [System.UnauthorizedAccessException] { Start-Sleep -Milliseconds 40 }
    }
    if (-not $published) {
        # Enforcement succeeded; an external status reader must not disable it.
        "$(Get-Date -AsUTC -Format o) status publication deferred after bounded sharing retries; enforcement continues" |
            Add-Content -LiteralPath $diagnosticPath -Encoding utf8
    }
    if ($status -ne 'enforced') {
        throw 'Research memory exceeded the 24 GB project guard; owned computations stopped with atomic caches preserved.'
    }
    if ($Once) { $report | ConvertTo-Json -Depth 3; break }
    Start-Sleep -Seconds 10
} while (-not (Test-Path -LiteralPath $stopFlag))
} catch {
    $failure = $_
    Stop-VerifiedProcesses $verifiedProcesses $currentVerified
    try {
        "$(Get-Date -AsUTC -Format o) guard failure; stopped only retained verified owned processes: $failure" |
            Add-Content -LiteralPath $diagnosticPath -Encoding utf8
    } catch { Write-Error -ErrorAction Continue 'Could not append guard failure diagnostic.' }
    throw $failure
} finally {
    foreach ($record in @($verifiedProcesses.Values) + @($currentVerified.Values)) {
        try { $record.process.Dispose() } catch { }
    }
}

