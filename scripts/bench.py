#!/usr/bin/env python3
"""Every measurement of the report on Linux (scripts/bench.ps1 is the Windows version).

Usage: python3 scripts/bench.py [reps]        (default 5; run from anywhere)

1. Correctness build (-DCHECK): the five tests and every block_forward
   version/pipeline level must PASS.
2. Timing build (no -DCHECK): each test and each block_forward configuration
   is run `reps` times, interleaved, so every configuration sees the same
   machine state.
Results go to results/<date-time>/: hardware.txt, correctness.txt,
timing-raw.txt, results.csv and summary.md (medians).
Set BENCH_SKIP_BUILD=1 to use the binaries already in bin/.
"""
import csv, datetime, os, re, shutil, statistics, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = ["gelu_forward", "residual_forward", "layernorm_forward", "softmax_forward", "attention_forward"]
VERSIONS = [1, 2]


def sh(cmd, check=False):
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    except FileNotFoundError:
        if check:
            sys.exit("command not found: " + cmd[0])
        return 127, cmd[0] + ": not found\n"
    if check and r.returncode != 0:
        sys.exit("command failed: " + " ".join(cmd) + "\n" + r.stdout + r.stderr)
    return r.returncode, r.stdout + r.stderr


def build(flags):
    if os.environ.get("BENCH_SKIP_BUILD"):
        return
    shutil.rmtree(os.path.join(ROOT, "build"), ignore_errors=True)
    cfg = ["cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"]
    if flags:
        cfg += ["-DCMAKE_CUDA_FLAGS=" + flags, "-DCMAKE_CXX_FLAGS=" + flags]
    sh(cfg, check=True)
    sh(["cmake", "--build", "build"], check=True)
    sh(["cmake", "--build", "build", "--target", "block_forward"], check=True)


def exe(name):
    return os.path.join(ROOT, "bin", name)


def pipelines():
    # the usage message gives the highest level of this build (3 without --default-stream per-thread)
    _, out = sh([exe("block_forward"), "1", "gpu", "99"])
    m = re.search(r"pipeline 0-(\d+)", out)
    return list(range(int(m.group(1)) + 1)) if m else [0, 1, 2, 3, 4]


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    out = os.path.join(ROOT, "results", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out)
    with open(os.path.join(out, "hardware.txt"), "w") as f:
        f.write(sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])[1])
        f.write(sh(["nvcc", "--version"])[1])
        f.write(sh(["sh", "-c", "grep -m1 'model name' /proc/cpuinfo; uname -sr"])[1])

    print("== correctness build (-DCHECK)", flush=True)
    build("-DCHECK")
    levels = pipelines()
    fail = 0
    with open(os.path.join(out, "correctness.txt"), "w") as f:
        for t in TESTS:
            code, o = sh([exe(t + "_test")])
            f.write(o)
            if code != 0 or "FAIL" in o:
                fail += 1
                print("FAIL:", t)
        for v in VERSIONS:
            for p in levels:
                code, o = sh([exe("block_forward"), str(v), "gpu", str(p)])
                f.write("== block_forward %d gpu %d\n%s" % (v, p, o))
                if code != 0 or "PASS" not in o:
                    fail += 1
                    print("FAIL: block_forward", v, "gpu", p)
    if fail:
        sys.exit("correctness failures: %d, see %s/correctness.txt" % (fail, out))

    print("== timing build", flush=True)
    build("")
    rows = []
    with open(os.path.join(out, "timing-raw.txt"), "w") as raw:
        for r in range(1, reps + 1):
            print("== round", r, "/", reps, flush=True)
            for t in TESTS:
                _, o = sh([exe(t + "_test")])
                raw.write(o)
                for v, ms in re.findall(r"version (\d+): ([\d.]+) ms/launch", o):
                    rows.append((t, v, "", r, float(ms)))
            for v in VERSIONS:
                for p in levels:
                    _, o = sh([exe("block_forward"), str(v), "gpu", str(p)])
                    raw.write("== block_forward %d gpu %d\n%s" % (v, p, o))
                    rows.append(("block_forward", str(v), str(p), r, float(re.search(r"([\d.]+) ms/forward pass", o).group(1))))
            _, o = sh([exe("block_forward"), "1", "cpu"])
            rows.append(("block_forward_cpu", "", "", r, float(re.search(r"CPU: ([\d.]+) ms", o).group(1))))

    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["what", "version", "pipeline", "round", "ms"])
        w.writerows(rows)
    groups = {}
    for what, v, p, _, ms in rows:
        groups.setdefault((what, v, p), []).append(ms)
    md = ["| what | version | pipeline | median ms | min | max | runs |", "|---|---|---|---|---|---|---|"]
    for (what, v, p), ms in groups.items():
        md.append("| %s | %s | %s | %.4f | %.4f | %.4f | %d |" % (what, v, p, statistics.median(ms), min(ms), max(ms), len(ms)))
    text = "\n".join(md) + "\n"
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(text)
    print(text + "results in " + out)


if __name__ == "__main__":
    main()
