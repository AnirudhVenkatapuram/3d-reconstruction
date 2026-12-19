"""Sparse pair graph from DINO global embeddings and optional GPS."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from ..feature_cache import FeatureCache


def _cosine_sim_matrix(embs: np.ndarray) -> np.ndarray:
    n = embs.shape[0]
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
    x = embs / norms
    return x @ x.T


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


def build_pair_graph(
    stems: List[str],
    global_embs: np.ndarray,
    frame_meta: Dict[str, Dict[str, Any]],
    *,
    top_k: int = 8,
    gps_meters: Optional[float] = 50.0,
    min_similarity: float = 0.2,
    block_cross_modality_below: float = 0.35,
) -> Dict[str, Any]:
    """Undirected unique pairs (i<j)."""
    n = len(stems)
    sim = _cosine_sim_matrix(global_embs)
    pairs: List[Dict[str, Any]] = []
    seen: Set[Tuple[int, int]] = set()

    for i in range(n):
        order = np.argsort(-sim[i])
        added = 0
        for j in order:
            if i == j:
                continue
            if added >= top_k:
                break
            if sim[i, j] < min_similarity:
                break
            ti = (frame_meta.get(stems[i]) or {}).get("wriva_type", "unknown")
            tj = (frame_meta.get(stems[j]) or {}).get("wriva_type", "unknown")
            if ti != tj and sim[i, j] < block_cross_modality_below:
                continue
            a, b = (min(i, j), max(i, j))
            if a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            pairs.append(
                {
                    "i": stems[a],
                    "j": stems[b],
                    "similarity": float(sim[i, j]),
                    "reason": "dino_topk",
                }
            )
            added += 1

        if gps_meters is not None:
            mi = frame_meta.get(stems[i]) or {}
            if mi.get("wriva_lat") is not None and mi.get("wriva_lon") is not None:
                for j in range(n):
                    if i == j:
                        continue
                    mj = frame_meta.get(stems[j]) or {}
                    if mj.get("wriva_lat") is None:
                        continue
                    d = _haversine_m(
                        float(mi["wriva_lat"]),
                        float(mi["wriva_lon"]),
                        float(mj["wriva_lat"]),
                        float(mj["wriva_lon"]),
                    )
                    if d <= gps_meters:
                        a, b = (min(i, j), max(i, j))
                        if (a, b) not in seen:
                            seen.add((a, b))
                            pairs.append(
                                {
                                    "i": stems[a],
                                    "j": stems[b],
                                    "similarity": float(sim[i, j]),
                                    "gps_m": d,
                                    "reason": "gps",
                                }
                            )

    return {
        "version": "ssas_pair_graph_v1",
        "n_views": n,
        "stems": stems,
        "pairs": pairs,
        "params": {
            "top_k": top_k,
            "gps_meters": gps_meters,
            "min_similarity": min_similarity,
        },
    }


def pair_graph_from_pack(
    pack_root: Path,
    cache_dir: Path,
    *,
    top_k: int = 8,
    gps_meters: Optional[float] = 50.0,
) -> Dict[str, Any]:
    import json as _json

    pack_root = pack_root.resolve()
    cache = FeatureCache(cache_dir)
    data = _json.loads((pack_root / "transforms.json").read_text(encoding="utf-8"))
    stems_order = []
    meta: Dict[str, Dict[str, Any]] = {}
    for fr in data.get("frames") or []:
        stem = Path(str(fr.get("file_path", ""))).stem
        stems_order.append(stem)
        meta[stem] = {
            "wriva_type": fr.get("wriva_type"),
            "wriva_lat": fr.get("wriva_lat"),
            "wriva_lon": fr.get("wriva_lon"),
            "wriva_alt_m": fr.get("wriva_alt_m"),
        }
    avail = [s for s in stems_order if s in cache]
    embs = cache.load_global_emb_matrix(avail)
    return build_pair_graph(avail, embs, meta, top_k=top_k, gps_meters=gps_meters)


__all__ = ["build_pair_graph", "pair_graph_from_pack"]
