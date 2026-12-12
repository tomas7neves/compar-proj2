Run of `scripts/block_sweep.ps1 -Reps 5` on the RTX 4060 PC, 11 Dec 2026 (commit `5287ed5`; same machine as
`results/rtx4060-20261206-160700/hardware.txt`: GeForce RTX 4060, Ryzen 5 3600X, Windows 11, nvcc 12.6.85,
MSVC 19.30). Release build without `-DCHECK`. `results.csv` has the 300 runs (5 rounds x 6 block sizes x 5 tests
x 2 versions, all PASS); `summary.md` has the medians used in the report. To repeat: build, then
`powershell -ExecutionPolicy Bypass -File scripts\block_sweep.ps1` (Windows) or `python3 scripts/block_sweep.py`.
