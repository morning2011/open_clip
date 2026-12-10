"""Stage-by-stage RSS probe for the fused SigLIP chunked loss.

Runs ONE config in a fresh process and reports VmRSS/VmHWM/ru_maxrss after
import, input creation, forward (fused grads are computed inside forward),
and backward. Also reports torch thread count.

Usage: PYTHONPATH=src /tmp/oc348-venv/bin/python _bench/probe_mem.py --B 16384 --D 768 --cs 512
"""
import argparse
import os
import resource
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def vmmem():
    out = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmHWM:", "VmPeak:", "VmSize:")):
                    k, v = line.split(":")
                    out[k] = int(v.split()[0]) / 1024.0  # MB
    except Exception as e:
        out["err"] = str(e)
    out["ru_maxrss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=16384)
    ap.add_argument("--D", type=int, default=768)
    ap.add_argument("--N", type=int, default=0)
    ap.add_argument("--cs", type=int, default=512)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--iters", type=int, default=1)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    N = args.N or args.B
    print("after torch import:", {k: round(v, 1) for k, v in vmmem().items()}, flush=True)

    from open_clip.loss import SigLipLoss, _siglip_block_rows
    print("after open_clip.loss import:", {k: round(v, 1) for k, v in vmmem().items()}, flush=True)
    print("threads:", torch.get_num_threads(), "block_rows:", _siglip_block_rows(args.cs, args.B, N), flush=True)

    g = torch.Generator().manual_seed(0)
    img = torch.randn(args.B, args.D, generator=g)
    img = img / img.norm(dim=-1, keepdim=True)
    txt = torch.randn(N, args.D, generator=g)
    txt = txt / txt.norm(dim=-1, keepdim=True)
    scale = torch.tensor(10.0)
    bias = torch.tensor(-10.0)
    img.requires_grad_(True)
    txt.requires_grad_(True)
    print("after inputs:", {k: round(v, 1) for k, v in vmmem().items()}, flush=True)

    loss_fn = SigLipLoss(chunk_size=args.cs)
    for it in range(args.iters):
        if img.grad is not None:
            img.grad = None
        if txt.grad is not None:
            txt.grad = None
        t0 = time.perf_counter()
        loss = loss_fn._loss(img, txt, scale, bias)
        t_fwd = time.perf_counter() - t0
        print(f"after forward it={it} loss={loss.item():.4f} fwd={t_fwd:.3f}s:",
              {k: round(v, 1) for k, v in vmmem().items()}, flush=True)
        t0 = time.perf_counter()
        loss.backward()
        t_bwd = time.perf_counter() - t0
        print(f"after backward it={it} bwd={t_bwd:.3f}s gradNorms=({img.grad.norm():.1f},{txt.grad.norm():.1f}):",
              {k: round(v, 1) for k, v in vmmem().items()}, flush=True)


if __name__ == "__main__":
    main()
