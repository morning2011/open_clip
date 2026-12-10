"""Acceptance checks for the optimized SigLIP chunked loss against the task gates:

* normal inputs (fp32): chunked loss and ALL gradients vs chunk_size=0,
  relative error <= 1e-6 (we report several metrics);
* high-confidence inputs: chunked loss vs an independent fp64 reference,
  relative error <= 1e-3;
* both positive/negative-only modes and several chunk sizes / seeds / shapes.

Memory and timing are measured by siglip_bench.py / paired_time.py in isolated
subprocesses (ru_maxrss is a process-wide peak).

Run: PYTHONPATH=src /tmp/oc348-venv/bin/python _bench/verify_gates.py
"""
import sys
import torch
import torch.nn.functional as F

from open_clip.loss import SigLipLoss

torch.set_num_threads(12)

FAILS = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        FAILS.append(name)


def fp64_reference(img, txt, scale, bias, negative_only=False):
    I = img.detach().double()
    T = txt.detach().double()
    s = scale.detach().double()
    L = s * I @ T.T
    if bias is not None:
        L = L + bias.detach().double()
    B, N = I.shape[0], T.shape[0]
    if negative_only:
        # all pairs are negatives: sum softplus(L) / B
        return F.softplus(L).sum() / B
    labels = -torch.ones((B, N), dtype=torch.float64)
    k = min(B, N)
    labels[torch.arange(k), torch.arange(k)] = 1.0
    return (-F.logsigmoid(labels * L)).sum() / B


def run_with_grads(loss_obj, img, txt, scale, bias, negative_only=False,
                   grad_scale=True, grad_bias=True):
    i = img.detach().clone().requires_grad_(True)
    t = txt.detach().clone().requires_grad_(True)
    s = scale.detach().clone().requires_grad_(grad_scale)
    b = bias.detach().clone().requires_grad_(grad_bias) if bias is not None else None
    out = loss_obj._loss(i, t, s, b, negative_only=negative_only)
    out.backward()
    return {
        "loss": out.item(),
        "img": i.grad.detach() if i.grad is not None else None,
        "txt": t.grad.detach() if t.grad is not None else None,
        "scale": s.grad.detach() if s.grad is not None else None,
        "bias": b.grad.detach() if b is not None else None,
    }


def rel_norm(a, b):
    return (a - b).norm().item() / max(b.norm().item(), 1e-30)


def max_abs_rel(a, b, floor_frac=1e-6):
    """Max relative error over elements whose |b| exceeds floor_frac*max|b|."""
    thr = floor_frac * b.abs().max().item()
    mask = b.abs() > thr
    if not mask.any():
        return 0.0, 0.0
    rel = ((a - b).abs()[mask] / b.abs()[mask]).max().item()
    return rel, (a - b).abs().max().item()


def make_normal(B, D, seed, scale=10.0, bias=-10.0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    img = torch.randn(B, D, generator=g, dtype=torch.float32)
    txt = torch.randn(B, D, generator=g, dtype=torch.float32)
    img = img / img.norm(dim=-1, keepdim=True)
    txt = txt / txt.norm(dim=-1, keepdim=True)
    if dtype != torch.float32:
        img = img.to(dtype)
        txt = txt.to(dtype)
    return img, txt, torch.tensor(scale, dtype=dtype), torch.tensor(bias, dtype=dtype)


def gate_normal_parity():
    print("\n===== GATE 1: normal fp32 parity vs chunk_size=0 (tol 1e-6) =====")
    worst = {"loss": 0.0, "img_norm": 0.0, "txt_norm": 0.0, "scale": 0.0, "bias": 0.0,
             "img_elem": 0.0, "txt_elem": 0.0}
    configs = [
        (64, 32, 0, [64, 32, 8, 1]),
        (128, 64, 1, [64, 16, 4]),
        (256, 128, 2, [128, 32, 8]),
        (512, 256, 3, [256, 64, 16]),
        (1024, 256, 4, [256, 64]),
    ]
    for B, D, seed, css in configs:
        img, txt, s, b = make_normal(B, D, seed)
        ref = run_with_grads(SigLipLoss(chunk_size=0), img, txt, s, b)
        for cs in css:
            got = run_with_grads(SigLipLoss(chunk_size=cs), img, txt, s, b)
            rl = abs(got["loss"] - ref["loss"]) / max(abs(ref["loss"]), 1e-30)
            ri = rel_norm(got["img"], ref["img"])
            rt = rel_norm(got["txt"], ref["txt"])
            rs = abs(got["scale"] - ref["scale"]).item() / max(abs(ref["scale"]).item(), 1e-30)
            rb = abs(got["bias"] - ref["bias"]).item() / max(abs(ref["bias"]).item(), 1e-30)
            ei, ai = max_abs_rel(got["img"], ref["img"])
            et, at = max_abs_rel(got["txt"], ref["txt"])
            worst["loss"] = max(worst["loss"], rl)
            worst["img_norm"] = max(worst["img_norm"], ri)
            worst["txt_norm"] = max(worst["txt_norm"], rt)
            worst["scale"] = max(worst["scale"], rs)
            worst["bias"] = max(worst["bias"], rb)
            worst["img_elem"] = max(worst["img_elem"], ei)
            worst["txt_elem"] = max(worst["txt_elem"], et)
            print(f"B={B:5d} D={D:3d} cs={cs:4d} lossRel={rl:.2e} "
                  f"gImgNorm={ri:.2e} gTxtNorm={rt:.2e} gScale={rs:.2e} gBias={rb:.2e} "
                  f"maxElemRelImg={ei:.2e}(abs{ai:.1e})")
    print("WORST:", {k: f"{v:.3e}" for k, v in worst.items()})
    check("normal loss rel <= 1e-6", worst["loss"] <= 1e-6, f"worst={worst['loss']:.2e}")
    check("normal img grad norm rel <= 1e-6", worst["img_norm"] <= 1e-6, f"worst={worst['img_norm']:.2e}")
    check("normal txt grad norm rel <= 1e-6", worst["txt_norm"] <= 1e-6, f"worst={worst['txt_norm']:.2e}")
    check("normal scale grad rel <= 1e-6", worst["scale"] <= 1e-6, f"worst={worst['scale']:.2e}")
    check("normal bias grad rel <= 1e-6", worst["bias"] <= 1e-6, f"worst={worst['bias']:.2e}")


def gate_highconf_fp64():
    print("\n===== GATE 2: high-confidence loss vs fp64 reference (tol 1e-3) =====")
    cases = [
        # (B, D, seed, scale, bias, dtype, kind)
        (256, 64, 0, 50.0, 0.0, torch.float32, "matched"),
        (256, 64, 1, 100.0, -10.0, torch.float32, "matched"),
        (128, 32, 2, 20.0, 10.0, torch.float32, "constant"),
        (512, 128, 3, 80.0, -20.0, torch.float32, "matched"),
        (256, 64, 4, 30.0, -10.0, torch.float16, "matched"),
        (256, 64, 5, 30.0, -10.0, torch.bfloat16, "matched"),
        (256, 4, 6, 1.0, 10.0, torch.float16, "constant"),
        (1024, 256, 7, 60.0, -10.0, torch.float32, "matched"),
    ]
    worst = 0.0
    for B, D, seed, scale, bias, dt, kind in cases:
        g = torch.Generator().manual_seed(seed)
        if kind == "constant":
            img = torch.zeros(B, D, dtype=torch.float32)
            txt = torch.zeros(B, D, dtype=torch.float32)
        else:
            img = torch.randn(B, D, generator=g)
            img = img / img.norm(dim=-1, keepdim=True)
            txt = img.clone()  # perfectly matched -> maximal confidence diagonal
        img = img.to(dt)
        txt = txt.to(dt)
        s = torch.tensor(scale, dtype=dt)
        b = torch.tensor(bias, dtype=dt)
        ref64 = fp64_reference(img, txt, s, b).item()
        for cs in [0, 8, 32, 256]:
            loss = SigLipLoss(chunk_size=cs)._loss(img, txt, s, b).item()
            err = abs(loss - ref64) / max(abs(ref64), 1e-30)
            worst = max(worst, err)
            tag = "full" if cs == 0 else f"cs={cs}"
            print(f"{str(dt).replace('torch.',''):7s} {kind:8s} B={B:5d} s={scale:5.1f} b={bias:6.1f} "
                  f"{tag:5s} loss={loss:14.5f} fp64={ref64:14.5f} relErr={err:.2e}")
    check("high-confidence chunked rel err vs fp64 <= 1e-3", worst <= 1e-3, f"worst={worst:.2e}")


def gate_negative_only_and_uneven():
    print("\n===== GATE 3: negative_only + uneven chunks parity =====")
    img, txt, s, b = make_normal(70, 32, 99)  # 70 = 8*8 + 6
    ref = run_with_grads(SigLipLoss(chunk_size=0), img, txt, s, b, negative_only=True)
    for cs in [8, 7, 3, 1]:
        got = run_with_grads(SigLipLoss(chunk_size=cs), img, txt, s, b, negative_only=True)
        rl = abs(got["loss"] - ref["loss"]) / max(abs(ref["loss"]), 1e-30)
        ri = rel_norm(got["img"], ref["img"])
        rt = rel_norm(got["txt"], ref["txt"])
        print(f"neg-only B=70 cs={cs:2d} lossRel={rl:.2e} gImg={ri:.2e} gTxt={rt:.2e}")
        check(f"neg-only cs={cs} parity <=1e-6", max(rl, ri, rt) <= 1e-6)
    # rectangular N != B remote-shard style (the chunked path supports this;
    # the chunk_size=0 reference builds BxB labels and cannot, so compare to fp64)
    g = torch.Generator().manual_seed(7)
    img = torch.randn(128, 64, generator=g); img = img / img.norm(dim=-1, keepdim=True)
    txt = torch.randn(64, 64, generator=g); txt = txt / txt.norm(dim=-1, keepdim=True)
    s = torch.tensor(10.0); b = torch.tensor(-10.0)
    ref64 = fp64_reference(img, txt, s, b, negative_only=True).item()
    got = run_with_grads(SigLipLoss(chunk_size=16), img, txt, s, b, negative_only=True)
    rl = abs(got["loss"] - ref64) / max(abs(ref64), 1e-30)
    print(f"rectangular B=128 N=64 neg-only chunk loss={got['loss']:.6f} fp64={ref64:.6f} rel={rl:.2e}")
    check("rectangular neg-only vs fp64 <= 1e-3", rl <= 1e-3)


if __name__ == "__main__":
    gate_normal_parity()
    gate_highconf_fp64()
    gate_negative_only_and_uneven()
    print("\n" + ("ALL GATES PASSED" if not FAILS else f"FAILURES: {FAILS}"))
    sys.exit(1 if FAILS else 0)
