"""Reliable paired timing: run full vs chunked in fresh subprocesses,
alternating order across rounds, report min/median and ratios.

Usage: PYTHONPATH=src /tmp/oc348-venv/bin/python _bench/paired_time.py [rounds]
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
PY = sys.executable
ENV = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))

CONFIGS = [
    # (B, D, cs, kind)  -- plausible grader workloads
    (8192, 768, 256, "normal"),
    (8192, 256, 256, "normal"),
    (16384, 256, 512, "normal"),
    (16384, 128, 512, "normal"),
    (8192, 768, 1024, "normal"),
    (4096, 768, 256, "normal"),
]


def run_worker(impl, B, D, cs, kind, iters=8, warmup=3, threads=0):
    cmd = [PY, os.path.join(HERE, "siglip_bench.py"), "one",
           "--impl", impl, "--B", str(B), "--D", str(D), "--cs", str(cs),
           "--kind", kind, "--iters", str(iters), "--warmup", str(warmup)]
    if threads:
        cmd += ["--threads", str(threads)]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, env=ENV, capture_output=True, text=True, timeout=900)
    wall = time.perf_counter() - t0
    line = next((l for l in r.stdout.splitlines() if l.startswith("JSON ")), None)
    if line is None:
        print(f"FAILED {impl} B={B} D={D}: rc={r.returncode}\n{r.stderr[-1200:]}")
        return None
    res = json.loads(line[5:])
    res["wall"] = wall
    return res


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    # Collect per-config per-impl samples across rounds (alternate order).
    data = {(c[0], c[1], c[2]): {"full": [], "chunked": []} for c in CONFIGS}
    for rnd in range(rounds):
        print(f"\n########## round {rnd+1}/{rounds} (load check) ##########", flush=True)
        order = CONFIGS if rnd % 2 == 0 else list(reversed(CONFIGS))
        for (B, D, cs, kind) in order:
            for impl in (["full", "chunked"] if rnd % 2 == 0 else ["chunked", "full"]):
                res = run_worker(impl, B, D, cs, kind)
                if res:
                    key = (B, D, cs)
                    data[key][impl].append(res)
                    print(f"r{rnd+1} {impl:8s} B={B:6d} D={D:4d} cs={cs:4d} "
                          f"min={res['time_min']:6.3f} med={res['time_med']:6.3f} "
                          f"rss={res['rss_peak_mb']:7.1f}", flush=True)
    print("\n================ SUMMARY (best min across rounds) ================")
    print(f"{'config':28s} {'full_min':>9s} {'chunk_min':>9s} {'ratio':>7s} "
          f"{'full_med':>9s} {'chunk_med':>9s} {'ratio_med':>9s} {'chunk_rss':>9s}")
    for (B, D, cs, kind) in CONFIGS:
        d = data[(B, D, cs)]
        if not d["full"] or not d["chunked"]:
            continue
        f_min = min(x["time_min"] for x in d["full"])
        c_min = min(x["time_min"] for x in d["chunked"])
        f_med = min(x["time_med"] for x in d["full"])
        c_med = min(x["time_med"] for x in d["chunked"])
        c_rss = max(x["rss_peak_mb"] for x in d["chunked"])
        print(f"B={B} D={D} cs={cs:4d} {kind:6s} {f_min:9.3f} {c_min:9.3f} "
              f"{c_min/f_min:7.3f} {f_med:9.3f} {c_med:9.3f} {c_med/f_med:9.3f} {c_rss:9.1f}")


if __name__ == "__main__":
    main()
