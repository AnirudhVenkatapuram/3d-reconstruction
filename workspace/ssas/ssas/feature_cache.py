"""Disk cache for DINOv3 token grids and global embeddings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch

from .feature_extraction import TokenFeatures

_CACHE_VERSION = "1"
_INDEX_FILENAME = "index.json"


@dataclass
class CacheEntry:
    stem: str
    path: Path
    image_h: int
    image_w: int
    patch_size: int
    h_p: int
    w_p: int
    token_dim: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stem": self.stem,
            "file": self.path.name,
            "image_h": self.image_h,
            "image_w": self.image_w,
            "patch_size": self.patch_size,
            "h_p": self.h_p,
            "w_p": self.w_p,
            "token_dim": self.token_dim,
        }


class FeatureCache:
    """Layout: <root>/index.json, <stem>.pt per image."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self._entries: Dict[str, CacheEntry] = {}
        self._load_index()

    def _load_index(self) -> None:
        idx = self.root / _INDEX_FILENAME
        if not idx.is_file():
            return
        data = json.loads(idx.read_text(encoding="utf-8"))
        if data.get("version") != _CACHE_VERSION:
            raise RuntimeError(f"Bad cache version at {self.root}")
        for raw in data.get("entries", []):
            self._entries[raw["stem"]] = CacheEntry(
                stem=raw["stem"],
                path=self.root / raw["file"],
                image_h=int(raw["image_h"]),
                image_w=int(raw["image_w"]),
                patch_size=int(raw["patch_size"]),
                h_p=int(raw["h_p"]),
                w_p=int(raw["w_p"]),
                token_dim=int(raw["token_dim"]),
            )

    def _flush_index(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": _CACHE_VERSION,
            "entries": [e.to_dict() for e in sorted(self._entries.values(), key=lambda x: x.stem)],
        }
        tmp = self.root / "index.json.tmp"
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.root / _INDEX_FILENAME)

    def __contains__(self, stem: str) -> bool:
        return stem in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def stems(self) -> List[str]:
        return sorted(self._entries.keys())

    def save(self, stem: str, feat: TokenFeatures) -> CacheEntry:
        self.root.mkdir(parents=True, exist_ok=True)
        hp, wp, d = feat.tokens.shape
        path = self.root / f"{stem}.pt"
        torch.save(
            {
                "tokens": feat.tokens.half(),
                "global_emb": feat.global_emb.half(),
                "patch_size": feat.patch_size,
                "image_h": feat.image_h,
                "image_w": feat.image_w,
            },
            path,
        )
        entry = CacheEntry(
            stem=stem,
            path=path,
            image_h=feat.image_h,
            image_w=feat.image_w,
            patch_size=feat.patch_size,
            h_p=hp,
            w_p=wp,
            token_dim=d,
        )
        self._entries[stem] = entry
        self._flush_index()
        return entry

    def load(self, stem: str, *, device: Optional[torch.device] = None) -> TokenFeatures:
        if stem not in self._entries:
            raise KeyError(stem)
        data = torch.load(self._entries[stem].path, map_location="cpu", weights_only=True)
        tokens = data["tokens"].float()
        g = data["global_emb"].float()
        if device is not None:
            tokens = tokens.to(device)
            g = g.to(device)
        return TokenFeatures(
            tokens=tokens,
            global_emb=g,
            patch_size=int(data["patch_size"]),
            image_h=int(data["image_h"]),
            image_w=int(data["image_w"]),
        )

    def load_global_emb_matrix(self, stems: List[str]) -> np.ndarray:
        rows = []
        for s in stems:
            f = self.load(s)
            rows.append(f.global_emb.numpy())
        return np.stack(rows, axis=0).astype(np.float32)

    def entries(self) -> Iterable[CacheEntry]:
        return self._entries.values()


__all__ = ["FeatureCache", "CacheEntry"]
