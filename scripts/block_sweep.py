#!/usr/bin/env python3
"""Times every kernel test with several thread block sizes.

Usage: python3 scripts/block_sweep.py [reps] [out_dir]      (defaults: 5, results/block-sweep)

The launchers read the block size from the COMPAR_BLOCK environment variable
(src/project/block_size.h). For each size this script runs the five test
binaries `reps` times, interleaving the sizes so they see the same machine
state, and writes every time to <out_dir>/results.csv and the medians to
<out_dir>/summary.md. A run whose correctness check fails is reported as FAIL.
Attention version 2 has a fixed block of 8 warps (ATT_WARPS), so its time
does not depend on COMPAR_BLOCK; it is kept as a control for the noise.
"""
import csv, os, re, statistics, subprocess, sys

SIZES = [32, 64, 128, 256, 512, 1024]
KERNELS = ["gelu", "residual", "layernorm", "softmax", "attention"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def binary(kernel):
    for d in ("bin", os.path.join("bin", "Release")):
        for ext in ("", ".exe"):
            p = os.path.join(ROOT, d, kernel + "_forward_test" + ext)
            if os.path.isfile(p):
                return p
    sys.exit("missing test binary for " + kernel + ": build the project first")


def run(kernel, size):
    env = dict(os.environ, COMPAR_BLOCK=str(size))
    out = subprocess.run([binary(kernel)], env=env, capture_output=True, text=True).stdout
    ok = "FAIL" not in out and "PASS" in out
    return ok, {int(v): float(ms) for v, ms in re.findall(r"version (\d+): ([\d.]+) ms/launch", out)}


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    out_dir = os.path.join(ROOT, sys.argv[2] if len(sys.argv) > 2 else "results/block-sweep")
    os.makedirs(out_dir, exist_ok=True)
    times, failed = {}, set()
    with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rep", "kernel", "version", "block", "ms", "check"])
        for rep in range(1, reps + 1):
            for size in SIZES:
                for kernel in KERNELS:
                    ok, ms = run(kernel, size)
                    for version, t in sorted(ms.items()):
                        w.writerow([rep, kernel, version, size, t, "PASS" if ok else "FAIL"])
                        times.setdefault((kernel, version), {}).setdefault(size, []).append(t)
                        if not ok:
                            failed.add((kernel, version, size))
            print("round", rep, "of", reps, "done", flush=True)

    lines = ["Median of %d runs, ms per launch. Best size of each row in bold." % reps, "",
             "| kernel | " + " | ".join(str(s) for s in SIZES) + " |",
             "|---|" + "---:|" * len(SIZES)]
    for (kernel, version), by_size in sorted(times.items(), key=lambda kv: (KERNELS.index(kv[0][0]), kv[0][1])):
        med = {s: statistics.median(by_size[s]) for s in SIZES if s in by_size}
        best = min(med, key=med.get)
        cells = []
        for s in SIZES:
            if s not in med:
                cells.append("-")
            elif (kernel, version, s) in failed:
                cells.append("FAIL")
            else:
                cells.append(("**%.4f**" if s == best else "%.4f") % med[s])
        lines.append("| %s v%d | %s |" % (kernel, version, " | ".join(cells)))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
