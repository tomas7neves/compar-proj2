# scripts/bench.ps1 - every measurement for the report, on Windows (Visual Studio generator).
# Run from a "Developer PowerShell for VS 2022" in the repository root:
#   powershell -ExecutionPolicy Bypass -File scripts\bench.ps1 [-Reps 5]
#
# 1. Correctness build (-DCHECK, CUDA errors are checked): the five tests and every
#    block_forward version/pipeline combination must PASS.
# 2. Timing build (no -DCHECK, as the README asks): each kernel test and each
#    block_forward combination is run $Reps times, interleaved (all configurations
#    once, then all again, ...), so that every configuration sees the same machine state.
# Results go to results\<date-time>\: raw outputs, results.csv and summary.md (medians).
param([int]$Reps = 5)
# Continue: in PowerShell 5.1, stderr from native tools would otherwise abort the script;
# failures are detected with $LASTEXITCODE and the PASS/FAIL lines instead.
$ErrorActionPreference = "Continue"
# Decimal points and UTF-8 files, whatever the Windows locale (PowerShell 5.1 defaults to UTF-16).
[System.Threading.Thread]::CurrentThread.CurrentCulture = [cultureinfo]::InvariantCulture
$PSDefaultParameterValues["Out-File:Encoding"] = "utf8"
$PSDefaultParameterValues["Export-Csv:Encoding"] = "utf8"
Set-Location (Split-Path $PSScriptRoot -Parent)

$out = "results\" + (Get-Date -Format "yyyyMMdd-HHmmss")
New-Item -ItemType Directory -Force $out | Out-Null
$bin = "bin\Release"
# block_forward.exe needs cuBLAS from the CUDA toolkit
if ($env:CUDA_PATH) { $env:PATH = "$env:CUDA_PATH\bin;$env:PATH" }

$tests = "gelu_forward", "residual_forward", "layernorm_forward", "softmax_forward", "attention_forward"
$versions = 1, 2
$pipelines = 0, 1, 2, 3, 4

function Build([string]$flags) {
    if (Test-Path build) { Remove-Item -Recurse -Force build }
    # *_FLAGS_INIT adds to the compiler defaults (MSVC's /EHsc /GR, ...) instead of replacing them
    $cfg = @()
    if ($flags) { $cfg = "-DCMAKE_CUDA_FLAGS_INIT=$flags", "-DCMAKE_CXX_FLAGS_INIT=$flags" }
    cmake -S . -B build @cfg | Out-Null
    cmake --build build --config Release | Out-Null
    cmake --build build --config Release --target block_forward | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "build failed" }
}

# machine info for the report
& nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv | Out-File "$out\hardware.txt"
& nvcc --version | Out-File -Append "$out\hardware.txt"
(Get-CimInstance Win32_Processor).Name | Out-File -Append "$out\hardware.txt"

# ---- 1. correctness -----------------------------------------------------------
Write-Host "== correctness build (-DCHECK)"
Build "-DCHECK"
$fail = 0
foreach ($t in $tests) {
    $o = & "$bin\${t}_test.exe" 2>&1 | Out-String
    $o | Out-File -Append "$out\correctness.txt"
    if ($LASTEXITCODE -ne 0 -or $o -match "FAIL") { $fail++; Write-Host "FAIL: $t" }
}
foreach ($v in $versions) { foreach ($p in $pipelines) {
    $o = & "$bin\block_forward.exe" $v gpu $p 2>&1 | Out-String
    "== block_forward $v gpu $p`n$o" | Out-File -Append "$out\correctness.txt"
    if ($LASTEXITCODE -ne 0 -or $o -notmatch "PASS") { $fail++; Write-Host "FAIL: block_forward $v gpu $p" }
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
        $o | Out-File -Append "$out\timing-raw.txt"
        foreach ($m in [regex]::Matches($o, "version (\d+): ([\d.]+) ms/launch")) {
            $rows += [pscustomobject]@{ what = $t; version = [int]$m.Groups[1].Value; pipeline = ""; round = $r; ms = [double]$m.Groups[2].Value }
        }
    }
    foreach ($v in $versions) { foreach ($p in $pipelines) {
        $o = & "$bin\block_forward.exe" $v gpu $p 2>&1 | Out-String
        "== block_forward $v gpu $p`n$o" | Out-File -Append "$out\timing-raw.txt"
        $m = [regex]::Match($o, "([\d.]+) ms/forward pass")
        $rows += [pscustomobject]@{ what = "block_forward"; version = $v; pipeline = $p; round = $r; ms = [double]$m.Groups[1].Value }
    } }
    $o = & "$bin\block_forward.exe" 1 cpu 2>&1 | Out-String
    $m = [regex]::Match($o, "CPU: ([\d.]+) ms")
    $rows += [pscustomobject]@{ what = "block_forward_cpu"; version = ""; pipeline = ""; round = $r; ms = [double]$m.Groups[1].Value }
}
$rows | Export-Csv -NoTypeInformation "$out\results.csv"

# medians
function Median($xs) { $s = $xs | Sort-Object; $n = $s.Count
    if ($n % 2) { $s[($n - 1) / 2] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 } }
$md = @("| what | version | pipeline | median ms | min | max | runs |", "|---|---|---|---|---|---|---|")
foreach ($g in ($rows | Group-Object what, version, pipeline)) {
    $ms = $g.Group.ms; $f = $g.Group[0]
    $md += "| $($f.what) | $($f.version) | $($f.pipeline) | {0:N4} | {1:N4} | {2:N4} | $($ms.Count) |" -f (Median $ms), ($ms | Measure-Object -Minimum).Minimum, ($ms | Measure-Object -Maximum).Maximum
}
$md | Out-File "$out\summary.md"
$md | Write-Host
Write-Host "results in $out"
