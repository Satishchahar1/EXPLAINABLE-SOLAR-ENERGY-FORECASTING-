param([switch]$Once)
$ErrorActionPreference = 'Stop'
$thesisRoot = Split-Path $PSScriptRoot -Parent
$evidenceDir = Join-Path $thesisRoot 'evidence/resume_20261013'
$venvExecutable = Join-Path $thesisRoot '.venv/Scripts/python.exe'
$notebookExecutable = Join-Path $thesisRoot 'evidence/stage2_audit/.notebook_runtime/Scripts/python.exe'
$stopFlag = Join-Path $evidenceDir 'stop_resource_monitor.flag'
$reportPath = Join-Path $evidenceDir 'resource_guard.json'
$cpuTotal = (Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors
if ($cpuTotal -ne 32) { throw 'This dated affinity allocation requires the verified 32-CPU machine.' }
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]16777216
$peakRssGb = 0.0
$samples = 0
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
        $ancestor = [int]$_.ParentProcessId
        $nested = $false
        $visited = @{}
        while ($byId.ContainsKey($ancestor) -and -not $visited.ContainsKey($ancestor)) {
            if ($candidateIds.ContainsKey($ancestor)) { $nested = $true; break }
            $visited[$ancestor] = $true
            $ancestor = [int]$byId[$ancestor].ParentProcessId
        }
        -not $nested
    })
    $owned = @{}
    foreach ($entry in $roots) {
        $role = 'side'
        $mask = 16777216
        if ($entry.CommandLine -match 'sarima_runner\.py|parallel_h[0-9]+_helper\.py') { $role = 'sarima'; $mask = 16777215 }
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
    foreach ($taskPid in @($owned.Keys)) {
        try {
            $process = Get-Process -Id $taskPid -ErrorAction Stop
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
    $peakRssGb = [Math]::Max($peakRssGb, $rssGb)
    $samples++
    $status = 'enforced'
    if ($rssGb -gt 24) { $status = 'halted_memory_limit' }
    $report = [pscustomobject]@{
        status=$status; recorded_utc=[DateTime]::UtcNow.ToString('o'); samples=$samples;
        aggregate_rss_gb=$rssGb; peak_sampled_rss_gb=$peakRssGb; soft_memory_limit_gb=24;
        maximum_cpu_union=25; machine_logical_cpus=$cpuTotal; maximum_cpu_union_percent=78.125;
        roots_matched_by_exact_executable_path=$roots.Count; processes=$rows;
        scope='Active-session resource guard. Restricts only exact Liverpool research environments and descendants. No research-source modification.'
    }
    $temporary = "$reportPath.tmp"
    $report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $temporary -Encoding utf8
    Move-Item -LiteralPath $temporary -Destination $reportPath -Force
    if ($status -ne 'enforced') {
        # Exact owned process identities were established above; unrelated apps are excluded.
        foreach ($taskPid in @($owned.Keys)) { Stop-Process -Id $taskPid -Force -ErrorAction SilentlyContinue }
        throw 'Research memory exceeded the 24 GB project guard; owned computations stopped with atomic caches preserved.'
    }
    if ($Once) { $report | ConvertTo-Json -Depth 3; break }
    Start-Sleep -Seconds 10
} while (-not (Test-Path -LiteralPath $stopFlag))
