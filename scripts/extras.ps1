# scripts/extras.ps1 - the measurements added after the main run (scripts/bench.ps1):
#   - CPU reference time of each kernel (the "cpu:" line of each test);
#   - Softmax version 3 (online, one pass) next to versions 1 and 2;
#   - block_forward with S concurrent streams (S independent forward passes).
# Same method as bench.ps1: a -DCHECK build where everything must PASS, then a
# build without it, $Reps interleaved rounds and medians.
# Run from a "Developer PowerShell for VS 2022" in the repository root:
#   powershell -ExecutionPolicy Bypass -File scripts\extras.ps1 [-Reps 5]
param([int]$Reps = 5)
$ErrorActionPreference = "Continue"
[System.Threading.Thread]::CurrentThread.CurrentCulture = [cultureinfo]::InvariantCulture
$PSDefaultParameterValues["Out-File:Encoding"] = "utf8"
$PSDefaultParameterValues["Export-Csv:Encoding"] = "utf8"
Set-Location (Split-Path $PSScriptRoot -Parent)

$out = "results\extras-" + (Get-Date -Format "yyyyMMdd-HHmmss")
New-Item -ItemType Directory -Force $out | Out-Null
$bin = "bin\Release"
if ($env:CUDA_PATH) { $env:PATH = "$env:CUDA_PATH\bin;$env:PATH" }

$tests = "gelu_forward", "residual_forward", "layernorm_forward", "softmax_forward", "attention_forward"
# (version, pipeline) pairs for the streams runs, each with every stream count
$configs = @(@(1, 4), @(2, 3), @(2, 4))
$streams = 1, 2, 4, 8

function Build([string]$flags) {
    if (Test-Path build) { Remove-Item -Recurse -Force build }
    $cfg = @()
    if ($flags) { $cfg = "-DCMAKE_CUDA_FLAGS_INIT=$flags", "-DCMAKE_CXX_FLAGS_INIT=$flags" }
    cmake -S . -B build @cfg | Out-Null
    cmake --build build --config Release | Out-File -Append "$out\build.txt"
    cmake --build build --config Release --target block_forward | Out-File -Append "$out\build.txt"
    if ($LASTEXITCODE -ne 0) { throw "build failed, see $out\build.txt" }
}

& git rev-parse HEAD | Out-File "$out\commit.txt"
& nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv | Out-File "$out\hardware.txt"
& nvcc --version | Out-File -Append "$out\hardware.txt"
(Get-CimInstance Win32_Processor).Name | Out-File -Append "$out\hardware.txt"

# ---- 1. correctness -----------------------------------------------------------
Write-Host "== correctness build (-DCHECK)"
Build "-DCHECK"
$fail = 0
foreach ($t in $tests) {
    $o = & "$bin\${t}_test.exe" 2>&1 | Out-String
    "== $t`n$o" | Out-File -Append "$out\correctness.txt"
    if ($LASTEXITCODE -ne 0 -or $o -match "FAIL") { $fail++; Write-Host "FAIL: $t" }
}
foreach ($c in $configs) { foreach ($s in $streams) {
    $o = & "$bin\block_forward.exe" $c[0] gpu $c[1] $s 2>&1 | Out-String
    "== block_forward $($c[0]) gpu $($c[1]) $s`n$o" | Out-File -Append "$out\correctness.txt"
    $passes = ([regex]::Matches($o, "PASS")).Count
    if ($LASTEXITCODE -ne 0 -or $o -match "FAIL" -or $passes -ne $s) { $fail++; Write-Host "FAIL: block_forward $($c[0]) gpu $($c[1]) $s" }
} }
Write-Host "correctness failures: $fail"
if ($fail -gt 0) { throw "correctness failures, see $out\correctness.txt" }

# ---- 2. timing ----------------------------------------------------------------
Write-Host "== timing build"
Build ""
$rows = @()
for ($r = 1; $r -le $Reps; $r++) {
    Write-Host "== round $r / $Reps"
    foreach ($t in $tests) {
        $o = & "$bin\${t}_test.exe" 2>&1 | Out-String
        "== $t`n$o" | Out-File -Append "$out\timing-raw.txt"
        foreach ($m in [regex]::Matches($o, "version (\d+): ([\d.]+) ms/launch")) {
            $rows += [pscustomobject]@{ what = $t; version = [int]$m.Groups[1].Value; pipeline = ""; streams = ""; round = $r; ms = [double]$m.Groups[2].Value }
        }
        # one cpu line per test case (V1, V2, ...): all of them are runs of the same reference
        foreach ($m in [regex]::Matches($o, "cpu: ([\d.]+) ms/call")) {
            $rows += [pscustomobject]@{ what = $t; version = "cpu"; pipeline = ""; streams = ""; round = $r; ms = [double]$m.Groups[1].Value }
        }
    }
    foreach ($c in $configs) { foreach ($s in $streams) {
        $o = & "$bin\block_forward.exe" $c[0] gpu $c[1] $s 2>&1 | Out-String
        "== block_forward $($c[0]) gpu $($c[1]) $s`n$o" | Out-File -Append "$out\timing-raw.txt"
        $m = [regex]::Match($o, "([\d.]+) ms/forward pass")
        $rows += [pscustomobject]@{ what = "block_forward"; version = $c[0]; pipeline = $c[1]; streams = $s; round = $r; ms = [double]$m.Groups[1].Value }
    } }
}
$rows | Export-Csv -NoTypeInformation "$out\results.csv"

function Median($xs) { $s = @($xs | Sort-Object); $n = $s.Count
    if ($n % 2) { $s[($n - 1) / 2] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 } }
$md = @("| what | version | pipeline | streams | median ms | min | max | runs |", "|---|---|---|---|---|---|---|---|")
foreach ($g in ($rows | Group-Object what, version, pipeline, streams)) {
    $ms = $g.Group.ms; $f = $g.Group[0]
    $md += "| $($f.what) | $($f.version) | $($f.pipeline) | $($f.streams) | {0:N4} | {1:N4} | {2:N4} | $($ms.Count) |" -f (Median $ms), ($ms | Measure-Object -Minimum).Minimum, ($ms | Measure-Object -Maximum).Maximum
}
$md | Out-File "$out\summary.md"
$md | Write-Host
Write-Host "results in $out"
