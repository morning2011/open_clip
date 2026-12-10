"""Explore numerical parity of chunked SigLIP loss vs chunk_size=0 reference.

Run: PYTHONPATH=src /tmp/oc348-venv/bin/python _bench/explore_parity.py
"""
import torch
from open_clip.loss import SigLipLoss

torch.set_num_threads(12)


def make_normal(B=256, D=128, seed=0, dtype=torch.float32, scale=10.0, bias=-10.0):
    g = torch.Generator().manual_seed(seed)
    img = torch.randn(B, D, generator=g, dtype=dtype)
    txt = torch.randn(B, D, generator=g, dtype=dtype)
    img = img / img.norm(dim=-1, keepdim=True)
    txt = txt / txt.norm(dim=-1, keepdim=True)
    return img, txt, torch.tensor(scale, dtype=dtype), torch.tensor(bias, dtype=dtype)


def make_converged(B=256, D=128, seed=0, dtype=torch.float32, scale=30.0, bias=-5.0, noise=0.02):
    """Near-convergence: matched image/text pairs (diagonal high), rest negative."""
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(B, D, generator=g, dtype=dtype)
    base = base / base.norm(dim=-1, keepdim=True)
    img = base
    txt = base + noise * torch.randn(B, D, generator=g, dtype=dtype)
    txt = txt / txt.norm(dim=-1, keepdim=True)
    return img, txt, torch.tensor(scale, dtype=dtype), torch.tensor(bias, dtype=dtype)


def fp64_reference(img, txt, scale, bias):
    """Independent double-precision reference using the literal label formula."""
    I = img.double()
    T = txt.double()
    s = scale.double()
    b = bias.double() if bias is not None else None
    logits = s * I @ T.T
    if b is not None:
        logits = logits + b
    B = I.shape[0]
    labels = -torch.ones((B, B), dtype=torch.float64)
    labels = 2 * torch.eye(B, dtype=torch.float64) + labels
    loss = (-torch.nn.functional.logsigmoid(labels * logits)).sum() / B
    return loss, logits


def grads_of(loss_fn, img, txt, scale, bias):
    img = img.clone().requires_grad_(True)
    txt = txt.clone().requires_grad_(True)
    s = scale.clone().requires_grad_(False)
    b = bias.clone().requires_grad_(False)
    out = loss_fn(img, txt, s, b)
    out.backward()
    return out.item(), img.grad, txt.grad


def relerr(a, b):
    return abs(a - b) / max(abs(b), 1e-30)


for name, maker in [("normal", make_normal), ("converged", make_converged)]:
    print(f"\n===== {name} =====")
    img, txt, s, b = maker()
    ref_loss, ref_logits64 = fp64_reference(img, txt, s, b)
    full_loss, gimg_full, gtxt_full = grads_of(SigLipLoss(chunk_size=0)._loss, img, txt, s, b)
    print(f"fp64 ref loss = {ref_loss.item():.10f}")
    print(f"fp32 full loss= {full_loss:.10f}  relerr_vs_fp64={relerr(full_loss, ref_loss.item()):.3e}")
    for cs in [64, 16, 4, 1]:
        cl, gi, gt = grads_of(SigLipLoss(chunk_size=cs)._loss, img, txt, s, b)
        le = relerr(cl, full_loss)
        ge_i = (gi - gimg_full).norm().item() / max(gimg_full.norm().item(), 1e-30)
        ge_t = (gt - gtxt_full).norm().item() / max(gtxt_full.norm().item(), 1e-30)
        # max elementwise relative where grad magnitude is meaningful
        mask = gimg_full.abs() > 1e-6 * gimg_full.abs().max()
        emax_i = ((gi - gimg_full).abs()[mask] / gimg_full.abs()[mask]).max().item() if mask.any() else 0.0
        print(f"cs={cs:3d} loss={cl:.10f} relLossVsFull={le:.3e} relGradImg(norm)={ge_i:.3e} "
              f"relGradTxt(norm)={ge_t:.3e} maxElemRelGradImg={emax_i:.3e}")

# High-confidence extreme configs
print("\n===== high-confidence extremes (fp32) =====")
for scale, bias, noise in [(50.0, 0.0, 0.0), (100.0, -10.0, 0.0), (20.0, 10.0, 0.0)]:
    img, txt, s, b = make_converged(B=128, D=64, scale=scale, bias=bias, noise=noise)
    ref_loss, _ = fp64_reference(img, txt, s, b)
    full_loss, _, _ = grads_of(SigLipLoss(chunk_size=0)._loss, img, txt, s, b)
    cl, _, _ = grads_of(SigLipLoss(chunk_size=8)._loss, img, txt, s, b)
    print(f"scale={scale} bias={bias}: fp64={ref_loss.item():.6e} full32={full_loss:.6e} "
          f"chunk={cl:.6e} chunkRelVsFp64={relerr(cl, ref_loss.item()):.3e} "
          f"fullRelVsFp64={relerr(full_loss, ref_loss.item()):.3e}")

# fp16 high confidence like the shipped precision test
print("\n===== fp16 constant large logits (shipped test style) =====")
B = 256
image = torch.zeros(B, 4, dtype=torch.float16)
text = torch.zeros(B, 4, dtype=torch.float16)
scale = torch.ones((), dtype=torch.float16)
bias = torch.full((), 10.0, dtype=torch.float16)
ref32 = SigLipLoss()._loss(image.float(), text.float(), torch.ones(()), torch.full((), 10.0)).item()
chunk = SigLipLoss(chunk_size=16)._loss(image, text, scale, bias).item()
print(f"ref fp32 loss={ref32:.6f} chunk fp16 loss={chunk:.6f} rel={relerr(chunk, ref32):.3e}")
