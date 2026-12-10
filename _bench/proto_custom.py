"""Prototype: fused streaming SigLIP custom Function vs checkpoint vs full.

Standalone experiment (does not modify open_clip/loss.py).
Run: PYTHONPATH=src /tmp/oc348-venv/bin/python _bench/proto_custom.py
"""
import time
import resource
import torch
import torch.nn.functional as F

torch.set_num_threads(12)


def reduce_to_shape(t, shape):
    """Sum `t` over broadcast dims so the result has exactly `shape`."""
    shape = tuple(shape)
    while t.dim() > len(shape):
        t = t.sum(dim=0)
    for d, size in enumerate(shape):
        if size == 1 and t.shape[d] != 1:
            t = t.sum(dim=d, keepdim=True)
    if t.shape != shape:
        t = t.reshape(shape)
    return t


class SigLipStreamFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, text, scale, bias, block_rows, negative_only):
        with torch.no_grad():
            B, N = image.shape[0], text.shape[0]
            ctx.B, ctx.N = B, N
            ctx.block_rows = int(block_rows)
            ctx.negative_only = bool(negative_only)
            ctx.has_bias = bias is not None
            ctx.need_i = image.requires_grad
            ctx.need_t = text.requires_grad
            ctx.need_s = scale.requires_grad
            ctx.need_b = bias is not None and bias.requires_grad
            ctx.bias_shape = tuple(bias.shape) if bias is not None else None
            ctx.save_for_backward(
                image, text, scale,
                bias if bias is not None else image.new_zeros(()),
            )
            total = torch.zeros((), dtype=torch.float64, device=image.device)
            for i0 in range(0, B, ctx.block_rows):
                i1 = min(i0 + ctx.block_rows, B)
                L = scale * image[i0:i1] @ text.T
                if bias is not None:
                    L = L + bias
                L = L.float()
                cs = F.softplus(L).sum()
                if not ctx.negative_only:
                    npos = max(0, min(i1, N) - i0)
                    if npos > 0:
                        rows = torch.arange(npos, device=L.device)
                        cs = cs - L[rows, i0 + rows].sum()
                total = total + cs.to(torch.float64)
            return (total / B).to(torch.float32)

    @staticmethod
    def backward(ctx, grad_output):
        image, text, scale, bias = ctx.saved_tensors
        go = grad_output.detach().to(torch.float32)
        B, N, blk = ctx.B, ctx.N, ctx.block_rows
        invB = torch.full((), 1.0 / B, dtype=torch.float32, device=image.device)

        Iw = image.detach().to(torch.float32)
        Tw = text.detach().to(torch.float32)
        s32 = scale.detach().to(torch.float32)
        b32 = bias.detach().to(torch.float32) if ctx.has_bias else None

        gi = torch.zeros_like(image) if ctx.need_i else None
        gt = torch.zeros_like(text) if ctx.need_t else None
        gs = torch.zeros_like(scale) if ctx.need_s else None
        gb = torch.zeros_like(bias) if ctx.need_b else None
        gs_acc = torch.zeros((), dtype=torch.float32, device=image.device)

        with torch.no_grad():
            for i0 in range(0, B, blk):
                i1 = min(i0 + blk, B)
                Ic = Iw[i0:i1]
                SI = s32 * Ic
                L = SI @ Tw.T
                if b32 is not None:
                    L = L + b32
                g = torch.sigmoid(L)
                if not ctx.negative_only:
                    npos = max(0, min(i1, N) - i0)
                    if npos > 0:
                        rows = torch.arange(npos, device=L.device)
                        g[rows, i0 + rows] -= 1.0
                g = g * (go * invB)

                gSI = g @ Tw  # grad wrt (s * Ic)
                if gi is not None:
                    gi[i0:i1] = (gSI * s32).to(image.dtype)
                if gt is not None:
                    gt.add_((g.t() @ Ic * s32).to(text.dtype))
                if gs is not None:
                    gs_acc += (gSI * Ic).sum()
                if gb is not None:
                    gb.add_(reduce_to_shape(g, ctx.bias_shape).to(bias.dtype))

        if gs is not None:
            gs.copy_(gs_acc.to(scale.dtype))
        return gi, gt, gs, gb, None, None


def stream_loss(img, txt, scale, bias, cs, neg=False):
    return SigLipStreamFn.apply(img, txt, scale, bias, cs, neg)


def make(B, D, kind="normal", seed=0, grad_both=True, scale_req=True, bias_req=True):
    g = torch.Generator().manual_seed(seed)
    if kind == "normal":
        img = torch.randn(B, D, generator=g)
        txt = torch.randn(B, D, generator=g)
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        s = torch.tensor(10.0)
        b = torch.tensor(-10.0)
    else:
        img = torch.randn(B, D, generator=g)
        img = img / img.norm(dim=-1, keepdim=True)
        txt = img + 0.02 * torch.randn(B, D, generator=g)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        s = torch.tensor(30.0)
        b = torch.tensor(-5.0)
    img = img.clone().requires_grad_(True)
    txt = txt.clone().requires_grad_(grad_both)
    s = s.clone().requires_grad_(scale_req)
    b = b.clone().requires_grad_(bias_req)
    return img, txt, s, b


def parity():
    from open_clip.loss import SigLipLoss
    for kind in ["normal", "converged"]:
        img, txt, s, b = make(256, 128, kind)
        ref = SigLipLoss(chunk_size=0)
        i1 = img.detach().clone().requires_grad_(True)
        t1 = txt.detach().clone().requires_grad_(True)
        s1 = s.detach().clone().requires_grad_(True)
        b1 = b.detach().clone().requires_grad_(True)
        rl = ref._loss(i1, t1, s1, b1)
        rl.backward()
        i2 = img.detach().clone().requires_grad_(True)
        t2 = txt.detach().clone().requires_grad_(True)
        s2 = s.detach().clone().requires_grad_(True)
        b2 = b.detach().clone().requires_grad_(True)
        cl = stream_loss(i2, t2, s2, b2, 32)
        cl.backward()
        print(f"[{kind}] loss ref={rl.item():.8f} custom={cl.item():.8f} "
              f"rel={abs(cl.item()-rl.item())/rl.item():.2e}")
        print(f"  grad rel norm img={((i2.grad-i1.grad).norm()/i1.grad.norm()).item():.2e} "
              f"txt={((t2.grad-t1.grad).norm()/t1.grad.norm()).item():.2e} "
              f"scale={((s2.grad-s1.grad).abs().max()/max(s1.grad.abs().max(),1e-30)).item():.2e} "
              f"bias={((b2.grad-b1.grad).abs().max()/max(b1.grad.abs().max(),1e-30)).item():.2e}")
        # negative_only mode
        rl2 = ref._loss(i1, t1, s1, b1, negative_only=True)
        cl2 = stream_loss(i2, t2, s2, b2, 32, neg=True)
        print(f"  neg-only loss ref={rl2.item():.8f} custom={cl2.item():.8f} "
              f"rel={abs(cl2.item()-rl2.item())/rl2.item():.2e}")


def timeit(fn, iters=5, warmup=2):
    ts = []
    for it in range(warmup + iters):
        t0 = time.perf_counter()
        out = fn()
        out.backward()
        dt = time.perf_counter() - t0
        if it >= warmup:
            ts.append(dt)
    return min(ts), sorted(ts)[len(ts) // 2]


def timing():
    from open_clip.loss import SigLipLoss
    for B, D, cs in [(8192, 768, 256), (8192, 256, 256), (16384, 256, 512), (16384, 128, 512)]:
        img0, txt0, s0, b0 = make(B, D, "normal")

        def run_full():
            i = img0.detach().clone().requires_grad_(True)
            t = txt0.detach().clone().requires_grad_(True)
            return SigLipLoss(chunk_size=0)._loss(i, t, s0, b0)

        def run_ckpt():
            i = img0.detach().clone().requires_grad_(True)
            t = txt0.detach().clone().requires_grad_(True)
            return SigLipLoss(chunk_size=cs)._loss(i, t, s0, b0)

        def run_custom():
            i = img0.detach().clone().requires_grad_(True)
            t = txt0.detach().clone().requires_grad_(True)
            return stream_loss(i, t, s0, b0, cs)

        rf = timeit(run_full)
        rc = timeit(run_ckpt)
        rx = timeit(run_custom)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(f"B={B:6d} D={D:4d} cs={cs:4d} | full {rf[0]:.3f}/{rf[1]:.3f} | "
              f"ckpt {rc[0]:.3f}/{rc[1]:.3f} | custom {rx[0]:.3f}/{rx[1]:.3f} | "
              f"x/full min={rx[0]/rf[0]:.3f} rss={peak:.0f}MB", flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "parity":
        parity()
    elif len(sys.argv) > 1 and sys.argv[1] == "timing":
        timing()
    else:
        parity()
        timing()
