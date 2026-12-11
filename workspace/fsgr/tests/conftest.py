"""Shared pytest fixtures for FSGR tests.

Goal: every test runs on CPU in seconds, with no GPU and no real VGGT
checkpoint.  We use small synthetic images and a fake VGGT module that
returns deterministic random tokens of the correct shape.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = PROJECT_ROOT
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

torch.manual_seed(0)
os.environ.setdefault("FSGR_TEST_MODE", "1")


# ----- Fake VGGT (no real model needed) --------------------------------------

@dataclass
class FakeVGGTConfig:
    """Shape contract that mirrors the real VGGT.aggregator output."""

    img_size: int = 28          # multiple of patch_size=14 -> 2x2 patch grid
    patch_size: int = 14
    embed_dim: int = 8
    num_register_tokens: int = 1
    num_layers: int = 2          # how many "alternating-attention groups"


class FakeVGGTAggregator(torch.nn.Module):
    """Returns ``(tokens_list, patch_start_idx)`` with the same shapes as VGGT."""

    def __init__(self, cfg: FakeVGGTConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_start_idx = 1 + cfg.num_register_tokens
        # A small linear so the tokens depend on the input -> meaningful gradients.
        self._proj = torch.nn.Linear(3 * cfg.patch_size * cfg.patch_size, 2 * cfg.embed_dim, bias=False)
        torch.nn.init.normal_(self._proj.weight, std=1e-2)

    def forward(self, images: torch.Tensor) -> Tuple[List[torch.Tensor], int]:
        # images: (B, S, 3, H, W)
        b, s, c, h, w = images.shape
        ps = self.cfg.patch_size
        assert h % ps == 0 and w % ps == 0
        h_p, w_p = h // ps, w // ps
        # Patchify and project.
        patches = images.unfold(-2, ps, ps).unfold(-2, ps, ps)  # (B,S,3,h_p,w_p,ps,ps)
        patches = patches.permute(0, 1, 3, 4, 2, 5, 6).contiguous()
        patches = patches.view(b * s, h_p * w_p, 3 * ps * ps)
        feat = self._proj(patches)  # (B*S, P, 2C)
        feat = feat.view(b, s, h_p * w_p, 2 * self.cfg.embed_dim)

        special = torch.zeros(b, s, self.patch_start_idx, 2 * self.cfg.embed_dim, device=images.device)
        full = torch.cat([special, feat], dim=2)  # (B, S, P, 2C)
        # Layer-wise variants: scale by layer index so layers differ.
        out = [full * float(i + 1) for i in range(self.cfg.num_layers)]
        return out, self.patch_start_idx


class FakeVGGT(torch.nn.Module):
    def __init__(self, cfg: FakeVGGTConfig | None = None):
        super().__init__()
        self.cfg = cfg or FakeVGGTConfig()
        self.aggregator = FakeVGGTAggregator(self.cfg)


@pytest.fixture
def fake_vggt() -> FakeVGGT:
    return FakeVGGT()


@pytest.fixture
def fake_vggt_factory(fake_vggt):
    """Factory function with the (vggt_module, aggregate_fn) shape that
    `precompute_features.main` expects."""

    def factory(args):
        def aggregate_fn(model, images):
            return model.aggregator(images)

        return fake_vggt, aggregate_fn

    return factory


# ----- Synthetic Nerfstudio-style pack ---------------------------------------

@pytest.fixture
def synthetic_pack(tmp_path: Path) -> Path:
    """Create a tiny pack with 3 RGB images and a transforms.json."""
    from PIL import Image

    pack = tmp_path / "pack"
    images_dir = pack / "images"
    images_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    frames = []
    for i in range(3):
        arr = rng.integers(0, 255, size=(28, 28, 3), dtype=np.uint8)
        stem = f"image_{i:06d}"
        Image.fromarray(arr).save(images_dir / f"{stem}.png")
        frames.append({
            "file_path": f"images/{stem}.png",
            "transform_matrix": [
                [1.0, 0.0, 0.0, float(i) * 0.1],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.5],
                [0.0, 0.0, 0.0, 1.0],
            ],
        })
    transforms = {
        "camera_angle_x": 0.8,
        "fl_x": 30.0,
        "fl_y": 30.0,
        "cx": 14.0,
        "cy": 14.0,
        "w": 28,
        "h": 28,
        "frames": frames,
        "train_filenames": ["images/image_000000.png", "images/image_000001.png"],
        "test_filenames": ["images/image_000002.png"],
    }
    (pack / "transforms.json").write_text(json.dumps(transforms))
    return pack


@pytest.fixture
def synthetic_image_chw() -> torch.Tensor:
    """Single (3, 28, 28) image tensor in [0, 1]."""
    return torch.rand(3, 28, 28)
