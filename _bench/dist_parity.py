"""Distributed parity: chunked vs chunk_size=0 SigLipLoss under gloo gather.

Spawns W processes; each rank holds a shard of a deterministic global dataset.
Each rank runs BOTH variants in lockstep (full then chunked) so collective
order matches, and compares loss + local feature gradients.

Run: PYTHONPATH=src /tmp/oc348-venv/bin/python _bench/dist_parity.py [world] [cs]
"""
import os
import sys
import time

import torch
import torch.multiprocessing as mp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def worker(rank, world, port, cs, B=64, D=32):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    import torch.distributed as dist
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(4)
    from open_clip.loss import SigLipLoss

    # Deterministic per-rank shard (rank offset so shards differ).
    g = torch.Generator().manual_seed(1234 + rank)
    img0 = torch.randn(B, D, generator=g)
    img0 = img0 / img0.norm(dim=-1, keepdim=True)
    txt0 = torch.randn(B, D, generator=g)
    txt0 = txt0 / txt0.norm(dim=-1, keepdim=True)
    scale = torch.tensor(10.0)
    bias = torch.tensor(-10.0)

    def run(chunk):
        img = img0.clone().requires_grad_(True)
        txt = txt0.clone().requires_grad_(True)
        loss_fn = SigLipLoss(rank=rank, world_size=world, dist_impl="gather", chunk_size=chunk)
        t0 = time.perf_counter()
        out = loss_fn(img, txt, scale, bias)
        out.backward()
        dt = time.perf_counter() - t0
        return out.item(), img.grad.detach(), txt.grad.detach(), dt

    lf, gif, gtf, tf = run(0)          # unchunked distributed reference
    lc, gic, gtc, tc = run(cs)         # chunked distributed
    dist.barrier()
    rel_l = abs(lc - lf) / max(abs(lf), 1e-30)
    rel_gi = (gic - gif).norm().item() / max(gif.norm().item(), 1e-30)
    rel_gt = (gtc - gtf).norm().item() / max(gtf.norm().item(), 1e-30)
    finite = all(torch.isfinite(x).all().item() for x in [gif, gtf, gic, gtc])
    print(f"[rank {rank}] W={world} cs={cs} loss_full={lf:.8f} loss_chunk={lc:.8f} "
          f"relLoss={rel_l:.2e} relGradImg={rel_gi:.2e} relGradTxt={rel_gt:.2e} "
          f"finite={finite} timeFull={tf:.3f}s timeChunk={tc:.3f}s", flush=True)
    dist.destroy_process_group()
    return rel_l, rel_gi, rel_gt, finite


def main():
    world = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    cs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    port = 29600 + os.getpid() % 500
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_entry, args=(r, world, port, cs)) for r in range(world)]
    for p in procs:
        p.start()
    results = []
    for p in procs:
        p.join(timeout=300)
    # Results are printed by workers; exit code reflects failures via a file? Keep simple:
    for p in procs:
        if p.exitcode != 0:
            print(f"worker exited {p.exitcode}")
            sys.exit(1)
    print("DIST PARITY DONE")


def _entry(rank, world, port, cs):
    try:
        worker(rank, world, port, cs)
    except Exception:
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
