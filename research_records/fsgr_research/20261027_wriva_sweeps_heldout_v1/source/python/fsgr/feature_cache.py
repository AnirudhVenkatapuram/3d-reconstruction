"""Per-image VGGT-feature cache backed by ``.npz`` + an ``index.json`` manifest.

The cache lives on scratch so we do not pay the cost of running VGGT during
training.  One ``.npz`` per image keeps random access cheap and lets us
extend the schema without re-running VGGT for the entire pack.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np
import torch

from .feature_extraction import GuideFeatures

_CACHE_VERSION = "1"
_INDEX_FILENAME = "index.json"


@dataclass
class CacheEntry:
    stem: str
    npz_path: Path
    image_h: int
    image_w: int
    patch_size: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stem": self.stem,
            "npz": str(self.npz_path.name),
            "image_h": self.image_h,
            "image_w": self.image_w,
            "patch_size": self.patch_size,
        }


@dataclass
class SaliencyGuide:
    """Photometric/ADC guide without unused token tensors or perceptual targets."""

    saliency: torch.Tensor
    tokens: None = None


class FeatureCache:
    """Disk cache of FSGR ``GuideFeatures`` keyed by image stem.

    Layout::

        <root>/
            index.json         # version + entries -> { stem, npz, image_h, image_w, patch_size }
            <stem>.npz         # one per image
    """

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self._entries: Dict[str, CacheEntry] = {}
        self._load_index()

    @property
    def index_path(self) -> Path:
        return self.root / _INDEX_FILENAME

    def _load_index(self) -> None:
        if not self.index_path.is_file():
            return
        with self.index_path.open() as f:
            data = json.load(f)
        if data.get("version") != _CACHE_VERSION:
            raise RuntimeError(
                f"feature cache at {self.root} has version {data.get('version')!r}, "
                f"expected {_CACHE_VERSION}"
            )
        for raw in data.get("entries", []):
            self._entries[raw["stem"]] = CacheEntry(
                stem=raw["stem"],
                npz_path=self.root / raw["npz"],
                image_h=int(raw["image_h"]),
                image_w=int(raw["image_w"]),
                patch_size=int(raw["patch_size"]),
            )

    def _flush_index(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": _CACHE_VERSION,
            "entries": [e.to_dict() for e in self._entries.values()],
        }
        tmp = self.index_path.with_suffix(".json.tmp")
        with tmp.open("w") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        tmp.replace(self.index_path)

    # ----- public API -----

    def stems(self) -> List[str]:
        return sorted(self._entries.keys())

    def __contains__(self, stem: str) -> bool:
        return stem in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def save(
        self,
        stem: str,
        guide: GuideFeatures,
        *,
        image_h: int,
        image_w: int,
        patch_size: int,
        extra: Optional[Mapping[str, np.ndarray]] = None,
    ) -> CacheEntry:
        """Persist ``guide`` to ``<root>/<stem>.npz`` and update the manifest."""
        self.root.mkdir(parents=True, exist_ok=True)
        npz_path = self.root / f"{stem}.npz"
        payload: Dict[str, np.ndarray] = {
            "semantic": guide.semantic.detach().cpu().to(torch.float16).numpy(),
            "structural": guide.structural.detach().cpu().to(torch.float16).numpy(),
            "saliency": guide.saliency.detach().cpu().to(torch.float16).numpy(),
            "attention": guide.attention.detach().cpu().to(torch.float16).numpy(),
            "tokens": guide.tokens.detach().cpu().to(torch.float16).numpy(),
            "image_h": np.asarray(image_h, dtype=np.int32),
            "image_w": np.asarray(image_w, dtype=np.int32),
            "patch_size": np.asarray(patch_size, dtype=np.int32),
        }
        if extra:
            for k, v in extra.items():
                if k in payload:
                    raise KeyError(f"extra key {k!r} collides with reserved name")
                payload[k] = np.asarray(v)
        np.savez_compressed(npz_path, **payload)
        entry = CacheEntry(
            stem=stem, npz_path=npz_path, image_h=image_h, image_w=image_w, patch_size=patch_size
        )
        self._entries[stem] = entry
        self._flush_index()
        return entry

    def load(self, stem: str, *, device: Optional[torch.device] = None) -> GuideFeatures:
        if stem not in self._entries:
            raise KeyError(f"stem {stem!r} not in cache {self.root}")
        entry = self._entries[stem]
        with np.load(entry.npz_path) as data:
            sem = torch.from_numpy(np.asarray(data["semantic"], dtype=np.float32))
            stru = torch.from_numpy(np.asarray(data["structural"], dtype=np.float32))
            sal = torch.from_numpy(np.asarray(data["saliency"], dtype=np.float32))
            att = torch.from_numpy(np.asarray(data["attention"], dtype=np.float32))
            tok = torch.from_numpy(np.asarray(data["tokens"], dtype=np.float32))
        guide = GuideFeatures(semantic=sem, structural=stru, saliency=sal, attention=att, tokens=tok)
        if device is not None:
            guide = guide.to(device)
        return guide

    def load_saliency(self, stem: str, *, device: Optional[torch.device] = None) -> torch.Tensor:
        """Read just the importance map; avoid decompressing unused feature arrays."""
        if stem not in self._entries:
            raise KeyError(f"stem {stem!r} not in cache {self.root}")
        with np.load(self._entries[stem].npz_path) as data:
            saliency = torch.from_numpy(np.asarray(data["saliency"], dtype=np.float32))
        return saliency.to(device) if device is not None else saliency

    def entries(self) -> Iterable[CacheEntry]:
        return self._entries.values()


__all__ = ["FeatureCache", "CacheEntry", "SaliencyGuide"]
