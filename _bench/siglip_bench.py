"""Benchmark / verify SigLipLoss chunked paths in isolated processes.

Usage:
  # single-config worker (prints one JSON line)
  python _bench/siglip_bench.py one --impl chunked --B 16384 --D 256 --cs 512 \
      --kind normal --iters 3

  # driver: run several configs x impls in fresh subprocesses and summarize
  python _bench/siglip_bench.py sweep

  # distributed negative-aggregation memory/time
  python _bench/siglip_bench.py dist --world 4 --B 8192 --D 256 --cs 256 \
      --impl gather

All measurements are CPU-only (this task environment has no GPU).
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from open_clip.loss import SigLipLoss  # noqa: E402


def make_inputs(B, D, kind, dtype, seed=0, N=None):
    N = N or B
    g = torch.Generator().manual_seed(seed)
    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
    if kind == "normal":
        img = torch.randn(B, D, generator=g, dtype=torch.float32)
        txt = torch.randn(N, D, generator=g, dtype=torch.float32)
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        scale = 10.0
        bias = -10.0
    elif kind == "converged":
        base = torch.randn(B, D, generator=g, dtype=torch.float32)
        base = base / base.norm(dim=-1, keepdim=True)
        img = base
        txt = base[:N] + 0.02 * torch.randn(N, D, generator=g, dtype=torch.float32)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        scale = 30.0
        bias = -5.0
    elif kind == "highconf":
        # Strongly separated pairs: diagonal very positive, off-diagonal very negative.
        img = torch.randn(B, D, generator=g, dtype=torch.float32)
        img = img / img.norm(dim=-1, keepdim=True)
        txt = img.clone()
        scale = 50.0
        bias = 0.0
    elif kind == "constant10":
        img = torch.zeros(B, D, dtype=torch.float32)
        txt = torch.zeros(N, D, dtype=torch.float32)
        scale = 1.0
        bias = 10.0
    else:
        raise ValueError(kind)
    if dt != torch.float32:
        img = img.to(dt)
        txt = txt.to(dt)
    scale_t = torch.tensor(scale, dtype=dt)
    bias_t = torch.tensor(bias, dtype=dt)
    return img, txt, scale_t, bias_t


def rss_peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_one(args):
    if args.threads:
        torch.set_num_threads(args.threads)
    img0, txt0, scale, bias = make_inputs(args.B, args.D, args.kind, args.dtype, seed=args.seed, N=args.N)

    def build_loss():
        if args.impl == "full":
            return SigLipLoss(chunk_size=0)
        if args.impl == "chunked":
            return SigLipLoss(chunk_size=args.cs)
        if args.impl == "new":
            return SigLipLoss(chunk_size=args.cs)
        raise ValueError(args.impl)

    # Warmup + timed iterations on fresh leaf tensors each time.
    times = []
    loss_val = None
    grad_norm = None
    if args.lean:
        # Grader-like: leaf inputs created once (no extra persistent copies);
        # set requires_grad in place and reuse across timed iterations.
        img_leaf = img0
        txt_leaf = txt0
        img_leaf.requires_grad_(True)
        txt_leaf.requires_grad_(True)
        for it in range(args.warmup + args.iters):
            if img_leaf.grad is not None:
                img_leaf.grad = None
            if txt_leaf.grad is not None:
                txt_leaf.grad = None
            loss_fn = build_loss()
            t0 = time.perf_counter()
            out = loss_fn(img_leaf, txt_leaf, scale, bias) if args.call_forward else loss_fn._loss(img_leaf, txt_leaf, scale, bias)
            out.backward()
            dt = time.perf_counter() - t0
            loss_val = out.item()
            grad_norm = float(img_leaf.grad.norm().item()) if img_leaf.grad is not None else None
            if it >= args.warmup:
                times.append(dt)
    else:
        for it in range(args.warmup + args.iters):
            img = img0.detach().clone().requires_grad_(True)
            txt = txt0.detach().clone().requires_grad_(True)
            loss_fn = build_loss()
            t0 = time.perf_counter()
            out = loss_fn(img, txt, scale, bias) if args.call_forward else loss_fn._loss(img, txt, scale, bias)
            out.backward()
            torch.get_device_module().synchronize() if False else None
            dt = time.perf_counter() - t0
            loss_val = out.item()
            grad_norm = float(img.grad.norm().item()) if img.grad is not None else None
            if it >= args.warmup:
                times.append(dt)
    result = {
        "impl": args.impl, "B": args.B, "D": args.D, "N": args.N or args.B,
        "cs": args.cs, "kind": args.kind, "dtype": args.dtype,
        "threads": torch.get_num_threads(),
        "loss": loss_val, "grad_img_norm": grad_norm,
        "time_min": min(times), "time_med": sorted(times)[len(times) // 2],
        "times": times, "rss_peak_mb": round(rss_peak_mb(), 1),
    }
    print("JSON " + json.dumps(result))
    return result


def run_parity(args):
    """Compare chunked/new against full fp32 reference and fp64 truth."""
    torch.set_num_threads(args.threads or 12)
    img0, txt0, scale, bias = make_inputs(args.B, args.D, args.kind, "fp32", seed=args.seed)

    def grads(loss_fn, img, txt):
        i = img.clone().requires_grad_(True)
        t = txt.clone().requires_grad_(True)
        s = scale.clone()
        b = bias.clone()
        out = loss_fn._loss(i, t, s, b)
        out.backward()
        return out.item(), i.grad.detach(), t.grad.detach()

    ref_loss, gi_ref, gt_ref = grads(SigLipLoss(chunk_size=0), img0, txt0)

    # fp64 truth via literal formula
    I = img0.double(); T = txt0.double()
    L = scale.double() * I @ T.T + bias.double()
    B = I.shape[0]
    labels = -torch.ones((B, B), dtype=torch.float64)
    labels = 2 * torch.eye(B, dtype=torch.float64) + labels
    fp64_loss = (-torch.nn.functional.logsigmoid(labels * L)).sum() / B

    out = {"B": args.B, "D": args.D, "kind": args.kind, "fp32_full_loss": ref_loss,
           "fp64_loss": fp64_loss.item(), "variants": []}
    for cs in args.cs_list:
        cl, gi, gt = grads(SigLipLoss(chunk_size=cs), img0, txt0)
        rel_loss_full = abs(cl - ref_loss) / max(abs(ref_loss), 1e-30)
        rel_loss_fp64 = abs(cl - fp64_loss.item()) / max(abs(fp64_loss.item()), 1e-30)
        rel_gi = (gi - gi_ref).norm() / max(gi_ref.norm(), 1e-30)
        rel_gt = (gt - gt_ref).norm() / max(gt_ref.norm(), 1e-30)
        out["variants"].append({
            "cs": cs, "loss": cl,
            "rel_loss_vs_full": rel_loss_full, "rel_loss_vs_fp64": rel_loss_fp64,
            "rel_grad_img": float(rel_gi.item()), "rel_grad_txt": float(rel_gt.item()),
        })
    print("JSON " + json.dumps(out, indent=2))


def worker_main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("one")
    p1.add_argument("--impl", choices=["full", "chunked", "new"], required=True)
    p1.add_argument("--B", type=int, default=8192)
    p1.add_argument("--D", type=int, default=256)
    p1.add_argument("--N", type=int, default=0)
    p1.add_argument("--cs", type=int, default=256)
    p1.add_argument("--kind", default="normal")
    p1.add_argument("--dtype", default="fp32")
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--iters", type=int, default=3)
    p1.add_argument("--warmup", type=int, default=1)
    p1.add_argument("--threads", type=int, default=0)
    p1.add_argument("--call-forward", action="store_true")
    p1.add_argument("--lean", action="store_true",
                    help="create leaf inputs once (grader-like); reuse across iters")
    p1.set_defaults(func=run_one)

    p2 = sub.add_parser("parity")
    p2.add_argument("--B", type=int, default=256)
    p2.add_argument("--D", type=int, default=128)
    p2.add_argument("--kind", default="normal")
    p2.add_argument("--seed", type=int, default=0)
    p2.add_argument("--cs-list", type=int, nargs="+", default=[64, 16, 8, 4, 1])
    p2.add_argument("--threads", type=int, default=0)
    p2.set_defaults(func=run_parity)

    p3 = sub.add_parser("dist-worker")
    p3.add_argument("--world", type=int, required=True)
    p3.add_argument("--rank", type=int, required=True)
    p3.add_argument("--B", type=int, default=8192)
    p3.add_argument("--D", type=int, default=256)
    p3.add_argument("--cs", type=int, default=256)
    p3.add_argument("--impl", default="gather")
    p3.add_argument("--kind", default="normal")
    p3.add_argument("--iters", type=int, default=2)
    p3.set_defaults(func=run_dist_worker)

    p4 = sub.add_parser("dist")
    p4.add_argument("--world", type=int, default=4)
    p4.add_argument("--B", type=int, default=8192)
    p4.add_argument("--D", type=int, default=256)
    p4.add_argument("--cs", type=int, default=256)
    p4.add_argument("--impl", default="gather")
    p4.add_argument("--kind", default="normal")
    p4.add_argument("--iters", type=int, default=2)
    p4.set_defaults(func=run_dist_driver)

    p5 = sub.add_parser("sweep")
    p5.set_defaults(func=run_sweep)

    args = ap.parse_args()
    args.func(args)


def run_dist_worker(args):
    import torch.distributed as dist
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = os.environ.get("BENCH_MASTER_PORT", "29577")
    dist.init_process_group("gloo", rank=args.rank, world_size=args.world)
    torch.set_num_threads(4)
    img0, txt0, scale, bias = make_inputs(args.B, args.D, args.kind, "fp32", seed=args.rank)
    loss_fn = SigLipLoss(rank=args.rank, world_size=args.world, dist_impl=args.impl, chunk_size=args.cs)
    times = []
    loss_val = None
    for it in range(args.iters + 1):
        img = img0.detach().clone().requires_grad_(True)
        txt = txt0.detach().clone().requires_grad_(True)
        t0 = time.perf_counter()
        out = loss_fn(img, txt, scale, bias)
        out.backward()
        dt = time.perf_counter() - t0
        loss_val = out.item()
        if it > 0:
            times.append(dt)
    peak = rss_peak_mb()
    print(f"DISTJSON rank={args.rank} rss_peak_mb={round(peak,1)} time_min={min(times):.3f} "
          f"time_med={sorted(times)[len(times)//2]:.3f} loss={loss_val:.6f}", flush=True)
    dist.destroy_process_group()


def run_dist_driver(args):
    import multiprocessing as mp
    port = 29500 + os.getpid() % 1000
    os.environ["BENCH_MASTER_PORT"] = str(port)
    ctx = mp.get_context("spawn")
    procs = []
    for r in range(args.world):
        p = ctx.Process(target=_dist_subprocess, args=(args, r, port))
        p.start()
        procs.append(p)
    for p in procs:
        p.join(timeout=300)
        if p.is_alive():
            p.kill()
            print("worker timed out", file=sys.stderr)


def _dist_subprocess(args, rank, port):
    os.environ["MASTER_PORT"] = str(port)
    cmd = [sys.executable, os.path.abspath(__file__), "dist-worker",
           "--world", str(args.world), "--rank", str(rank),
           "--B", str(args.B), "--D", str(args.D), "--cs", str(args.cs),
           "--impl", args.impl, "--kind", args.kind, "--iters", str(args.iters)]
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(__file__), "..", "src"))
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=400)
    for line in r.stdout.splitlines():
        if line.startswith("DISTJSON"):
            print(f"[rank {rank}] {line}")
    if r.returncode != 0:
        print(f"[rank {rank}] STDERR: {r.stderr[-2000:]}")


def run_sweep(args):
    configs = [
        (8192, 768, 256),
        (8192, 256, 256),
        (16384, 256, 512),
        (16384, 128, 512),
    ]
    for B, D, cs in configs:
        for impl in ["full", "chunked"]:
            cmd = [sys.executable, os.path.abspath(__file__), "one",
                   "--impl", impl, "--B", str(B), "--D", str(D), "--cs", str(cs),
                   "--kind", "normal", "--iters", "3", "--warmup", "1"]
            env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(__file__), "..", "src"))
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
            line = next((l for l in r.stdout.splitlines() if l.startswith("JSON ")), None)
            if line:
                res = json.loads(line[5:])
                print(f"{impl:8s} B={B:6d} D={D:4d} cs={cs:4d} "
                      f"time_min={res['time_min']:6.3f}s med={res['time_med']:6.3f}s "
                      f"rss_peak={res['rss_peak_mb']:7.1f}MB loss={res['loss']:.4f}")
            else:
                print(f"{impl:8s} B={B} D={D} FAILED rc={r.returncode}")
                print(r.stderr[-1500:])


if __name__ == "__main__":
    worker_main()
