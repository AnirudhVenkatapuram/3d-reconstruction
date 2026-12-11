#!/usr/bin/env python3
"""Test-time optimization of a single view latent on frozen SSAS checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from nerfstudio.utils.eval_utils import eval_setup


def optimize_latent(
    config_path: Path,
    *,
    image_idx: int = 0,
    steps: int = 75,
    lr: float = 0.05,
) -> torch.Tensor:
    config, pipeline, _, _ = eval_setup(config_path, test_mode="test")
    model = pipeline.model
    device = model.device

    for p in model.parameters():
        p.requires_grad_(False)
    if not hasattr(model, "view_latents"):
        raise RuntimeError("Model has no view_latents (not SSAS?)")

    latent = torch.zeros(model.config.latent_dim, device=device, requires_grad=True)
    opt = torch.optim.Adam([latent], lr=lr)

    data_loader = pipeline.datamanager.fixed_indices_eval_dataloader
    batch = None
    for i, b in enumerate(data_loader):
        if i == image_idx:
            batch = b
            break
    if batch is None:
        raise IndexError(f"No eval batch at index {image_idx}")

    for _ in tqdm(range(steps), desc="tto-latent"):
        opt.zero_grad()
        model.eval()
        # Temporarily inject latent for this view
        old = model.view_latents.weight[0].clone()
        model.view_latents.weight.data[0] = latent.detach()
        with torch.no_grad():
            pass
        model.view_latents.weight.data[0] = latent
        camera = pipeline.datamanager.next_eval_image(0)
        outputs = model(camera)
        gt = model.composite_with_background(
            model.get_gt_img(batch["image"].to(device)), outputs["background"]
        )
        pred = outputs["rgb"]
        loss = (pred - gt).abs().mean()
        loss.backward()
        opt.step()

    model.view_latents.weight.data[0] = old
    return latent.detach()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--load-config", type=Path, required=True)
    p.add_argument("--steps", type=int, default=75)
    p.add_argument("--image-idx", type=int, default=0)
    args = p.parse_args()
    z = optimize_latent(args.load_config, image_idx=args.image_idx, steps=args.steps)
    print(f"Optimized latent norm: {z.norm().item():.4f}")


if __name__ == "__main__":
    main()
