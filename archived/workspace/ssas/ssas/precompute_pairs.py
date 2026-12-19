#!/usr/bin/env python3
"""Build sparse pair_graph.json from ssas_cache global embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .geometry.pair_selector import pair_graph_from_pack


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--gps-meters", type=float, default=50.0)
    args = p.parse_args()
    cache = args.cache or (args.pack / "ssas_cache")
    out = args.out or (args.pack / "pair_graph.json")
    graph = pair_graph_from_pack(
        args.pack, cache, top_k=args.top_k, gps_meters=args.gps_meters
    )
    out.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(graph['pairs'])} pairs for {graph['n_views']} views -> {out}")


if __name__ == "__main__":
    main()
