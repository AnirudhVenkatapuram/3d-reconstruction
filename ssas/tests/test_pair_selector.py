import numpy as np

from ssas.geometry.pair_selector import build_pair_graph


def test_build_pair_graph_topk():
    stems = ["a", "b", "c"]
    embs = np.eye(3, dtype=np.float32)
    meta = {s: {"wriva_type": "ground"} for s in stems}
    g = build_pair_graph(stems, embs, meta, top_k=2, gps_meters=None)
    assert g["n_views"] == 3
    assert len(g["pairs"]) >= 2
