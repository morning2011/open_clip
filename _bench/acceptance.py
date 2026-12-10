"""End-to-end acceptance runner for the SigLIP chunked-loss task gates.

Runs the accuracy suite plus isolated-subprocess memory/time/distributed
checks and prints a PASS/FAIL report against the task's numeric limits:

  * single-process peak RSS <= 800 MB
  * each distributed rank peak RSS <= 700 MB
  * high-confidence loss vs fp64 rel err <= 1e-3 (in verify_gates)
  * normal loss/grad vs chunk_size=0 rel err <= 1e-6 (in verify_gates)
  * fwd+bwd <= 10 s and chunked not slower than the unchunked path

This is a local verification harness (not part of the package).
Run: PYTHONPATH=src /tmp/oc348-venv/bin/python _bench/acceptance.py
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
PY = sys.executable
ENV = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))

LIMIT_RSS_SINGLE_MB = 800.0
LIMIT_RSS_DIST_MB = 700.0
LIMIT_TIME_S = 10.0

results = []


def record(name, ok, detail=""):
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def run(cmd, timeout=900, **kw):
    return subprocess.run(cmd, env=ENV, capture_output=True, text=True,
                          timeout=timeout, cwd=ROOT, **kw)


def bench_one(impl, B, D, cs, lean=True, iters=3, warmup=1):
    cmd = [PY, os.path.join(HERE, "siglip_bench.py"), "one",
           "--impl", impl, "--B", str(B), "--D", str(D), "--cs", str(cs),
           "--kind", "normal", "--iters", str(iters), "--warmup", str(warmup)]
    if lean:
        cmd.append("--lean")
    r = run(cmd)
    line = next((l for l in r.stdout.splitlines() if l.startswith("JSON ")), None)
    if line is None:
        print(r.stdout[-1000:], r.stderr[-2000:])
        raise RuntimeError(f"bench one {impl} B={B} D={D} failed")
    return json.loads(line[5:])


def main():
    # 1) Accuracy gates (also runs the strict parity across many configs).
    r = run([PY, os.path.join(HERE, "verify_gates.py")], timeout=900)
    acc_ok = r.returncode == 0 and "ALL GATES PASSED" in r.stdout
    record("accuracy gates (1e-6 parity / 1e-3 fp64 high-conf)", acc_ok,
           "" if acc_ok else r.stdout[-2000:] + r.stderr[-2000:])

    # 2) Single-process memory + time + speed parity at headline configs.
    configs = [
        # B, D, cs, label
        (16384, 256, 512, "large-B D256 (headline memory config)"),
        (8192, 768, 256, "ViT-B-like D768"),
        (16384, 768, 512, "extreme GEMM D768"),
    ]
    for B, D, cs, label in configs:
        ch = bench_one("chunked", B, D, cs)
        fu = bench_one("full", B, D, cs)
        rss_ok = ch["rss_peak_mb"] <= LIMIT_RSS_SINGLE_MB
        time_ok = ch["time_min"] <= LIMIT_TIME_S
        speed_ok = ch["time_min"] <= fu["time_min"] * 1.05  # 5% noise tolerance
        record(f"single RSS<=800 [{label}]", rss_ok,
               f"chunk rss={ch['rss_peak_mb']:.0f}MB")
        record(f"fwd+bwd<=10s [{label}]", time_ok,
               f"chunk min={ch['time_min']:.3f}s")
        record(f"not slower than unchunked [{label}]", speed_ok,
               f"chunk={ch['time_min']:.3f}s full={fu['time_min']:.3f}s "
               f"ratio={ch['time_min']/fu['time_min']:.2f}")

    # 3) Distributed memory (4 ranks, gather) and correctness parity (2 ranks).
    r = run([PY, os.path.join(HERE, "siglip_bench.py"), "dist",
             "--world", "4", "--B", "8192", "--D", "256", "--cs", "256",
             "--impl", "gather", "--iters", "2"], timeout=900)
    rss_by_rank = [float(m.group(1)) for m in re.finditer(
        r"rss_peak_mb=([0-9.]+)", r.stdout)]
    dist_rss_ok = bool(rss_by_rank) and max(rss_by_rank) <= LIMIT_RSS_DIST_MB
    record("dist 4-rank gather RSS<=700/rank", dist_rss_ok,
           f"per-rank RSS={[round(x) for x in rss_by_rank]}")

    r = run([PY, os.path.join(HERE, "dist_parity.py"), "2", "8"], timeout=600)
    dist_parity_ok = r.returncode == 0 and "DIST PARITY DONE" in r.stdout
    rels = re.findall(r"relLoss=([0-9e.-]+) relGradImg=([0-9e.-]+) relGradTxt=([0-9e.-]+)", r.stdout)
    worst = [max(float(a), float(b), float(c)) for a, b, c in rels]
    dist_parity_ok = dist_parity_ok and (not worst or max(worst) <= 1e-6)
    record("dist chunked vs unchunked parity (gloo W=2)", dist_parity_ok,
           f"worst rel={max(worst) if worst else 'n/a':.2e}")

    print("\n================ ACCEPTANCE SUMMARY ================")
    n_fail = sum(1 for _, ok, _ in results if not ok)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
