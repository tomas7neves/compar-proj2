# scripts/block_sweep.ps1 - the same as scripts/block_sweep.py, for Windows without Python.
# Run from the repository root after a Release build without -DCHECK:
#   powershell -ExecutionPolicy Bypass -File scripts\block_sweep.ps1 [-Reps 5] [-Out results\block-sweep]
# For each block size (COMPAR_BLOCK, see src/project/block_size.h) runs the five test
# binaries $Reps times, interleaved, and writes every time to <Out>\results.csv and the
# medians to <Out>\summary.md. A run whose correctness check fails is reported as FAIL.
# Attention version 2 has a fixed block of 8 warps (ATT_WARPS), so it is a noise control.
param([int]$Reps = 5, [string]$Out = "results\block-sweep")
$ErrorActionPreference = "Continue"
[System.Threading.Thread]::CurrentThread.CurrentCulture = [cultureinfo]::InvariantCulture
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force $Out | Out-Null

$sizes = 32, 64, 128, 256, 512, 1024
$kernels = "gelu", "residual", "layernorm", "softmax", "attention"
$times = @{}    # "kernel|version|size" -> list of ms
$failed = @{}
$csv = New-Object System.Collections.Generic.List[string]
$csv.Add("rep,kernel,version,block,ms,check")

for ($rep = 1; $rep -le $Reps; $rep++) {
    foreach ($size in $sizes) {
        $env:COMPAR_BLOCK = "$size"
        foreach ($k in $kernels) {
            $o = & "bin\Release\${k}_forward_test.exe" 2>&1 | Out-String
            $ok = ($o -match "PASS") -and ($o -notmatch "FAIL")
            foreach ($m in [regex]::Matches($o, "version (\d+): ([\d.]+) ms/launch")) {
                $v = [int]$m.Groups[1].Value
                $t = [double]$m.Groups[2].Value
                $check = if ($ok) { "PASS" } else { "FAIL" }
                $csv.Add("$rep,$k,$v,$size,$t,$check")
                $key = "$k|$v|$size"
                if (-not $times.ContainsKey($key)) { $times[$key] = New-Object System.Collections.Generic.List[double] }
                $times[$key].Add($t)
                if (-not $ok) { $failed[$key] = $true }
            }
        }
    }
    Write-Host "round $rep of $Reps done"
}
Remove-Item Env:COMPAR_BLOCK

function Median($xs) {
    $s = @($xs | Sort-Object)
    $n = $s.Count
    if ($n % 2) { return $s[($n - 1) / 2] }
    return ($s[$n / 2 - 1] + $s[$n / 2]) / 2
}

$lines = New-Object System.Collections.Generic.List[string]
$lines.Add("Median of $Reps runs, ms per launch. Best size of each row in bold.")
$lines.Add("")
$lines.Add("| kernel | " + ($sizes -join " | ") + " |")
$lines.Add("|---|" + ("---:|" * $sizes.Count))
foreach ($k in $kernels) {
    foreach ($v in 1, 2) {
        $med = @{}
        foreach ($s in $sizes) { if ($times.ContainsKey("$k|$v|$s")) { $med[$s] = Median $times["$k|$v|$s"] } }
        if ($med.Count -eq 0) { continue }
        $best = ($med.GetEnumerator() | Sort-Object Value | Select-Object -First 1).Key
        $cells = foreach ($s in $sizes) {
            if (-not $med.ContainsKey($s)) { "-" }
            elseif ($failed.ContainsKey("$k|$v|$s")) { "FAIL" }
            elseif ($s -eq $best) { "**{0:F4}**" -f $med[$s] }
            else { "{0:F4}" -f $med[$s] }
        }
        $lines.Add("| $k v$v | " + ($cells -join " | ") + " |")
    }
}
$utf8 = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllLines((Join-Path (Get-Location) "$Out\results.csv"), $csv, $utf8)
[System.IO.File]::WriteAllLines((Join-Path (Get-Location) "$Out\summary.md"), $lines, $utf8)
$lines | ForEach-Object { Write-Host $_ }
