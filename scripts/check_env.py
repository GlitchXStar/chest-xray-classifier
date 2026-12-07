"""Check the local environment: PyTorch/CUDA, model build, and one AMP training step.

Usage (from the project root):
    python scripts/check_env.py --model convnext_tiny --image-size 512 --batch-size 12

Uses random tensors only (no dataset, no weight download). Reports peak GPU memory so
the batch size in configs/default.yaml can be checked against the laptop's 8 GB.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.explainability.gradcam import compute_cams  # noqa: E402
from src.models.architectures import build_model  # noqa: E402
from src.models.losses import build_loss  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="convnext_tiny")
    ap.add_argument("--image-size", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3, help="untimed steps (cuDNN autotuning, allocator)")
    args = ap.parse_args()

    print(f"torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | "
              f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
    model = build_model(args.model, 3, pretrained=False).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = build_loss("bce")
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    x = torch.randn(args.batch_size, 3, args.image_size, args.image_size, device=dev)
    y = (torch.rand(args.batch_size, 3, device=dev) > 0.8).float()
    torch.backends.cudnn.benchmark = True
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i in range(args.warmup + args.steps):
        if i == args.warmup:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            loss = loss_fn(model(x).float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.time() - t0) / args.steps
    print(f"{args.model} @ {args.image_size}px, batch {args.batch_size}: {dt:.3f} s/step, "
          f"{args.batch_size / dt:.1f} img/s (after {args.warmup} warm-up steps), loss {loss.item():.4f}")
    print(f"Estimated epoch time for 12,750 training images: {12750 / (args.batch_size / dt) / 60:.1f} min "
          f"(model compute only; data loading not included)")
    if dev.type == "cuda":
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    cams, logits = compute_cams(model, x[:1])
    print(f"Grad-CAM OK: {tuple(cams['gradcam'].shape)}, Grad-CAM++ OK: {tuple(cams['gradcampp'].shape)}")


if __name__ == "__main__":
    main()
