"""Scientific protocol checks: geometry support, nesting, overlap and immutability."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from paper1_v2_build_spatial_splits import build, fps_order, reference_geometry_frames, write_json
from paper1_v2_audit_spatial_splits import audit


def frame(i, x, angle=0.0):
    c, s = math.cos(angle), math.sin(angle)
    return {"file_path": f"images/image_{i:06d}.png", "transform_matrix": [[c, -s, 0, x], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "w": 1, "h": 1}


class SpatialProtocolTest(unittest.TestCase):
    def test_fps_covers_both_trajectory_ends_and_orientation(self):
        cameras = [frame(i, i) for i in range(20)]
        order, _ = fps_order(cameras)
        self.assertEqual(set(order[:2]), {0, 19})
        self.assertEqual(order[2], 9)  # midpoint tie uses lexicographically first identity
        cameras = [frame(1, 0), frame(2, 0, math.pi), frame(3, 0, .1)]
        order, _ = fps_order(cameras)
        self.assertEqual(order[:2], [0, 1])

    def test_nested_reconstruction_heldout_fixed_targets_and_determinism(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            fs = [frame(i + 1, i, i * .01) for i in range(40)]
            for f in fs:
                path = source / f["file_path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f["file_path"].encode())
            write_json(source / "transforms.json", {"frames": fs})
            for out in (root / "a", root / "b"):
                build(source, out, "synthetic")
                self.assertTrue(audit(out)["all_checks_passed"])
            self.assertEqual((root / "a/master_split.json").read_bytes(), (root / "b/master_split.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "Refusing existing"):
                build(source, root / "a", "synthetic")
            # An RGB mutation must invalidate the provenance check.
            (source / fs[0]["file_path"]).write_bytes(b"changed")
            with self.assertRaisesRegex(AssertionError, "Image changed"):
                audit(root / "a")

    def test_physical_geometry_restored_from_canonical_similarity(self):
        d = {"frames": [frame(1, .5)], "paper1_normalization": {"center": [100, 0, 0], "scale": .01, "orientation": "original_WRIVA_axes"}}
        self.assertEqual(reference_geometry_frames(d)[0]["transform_matrix"][0][3], 150)
        self.assertEqual(d["frames"][0]["transform_matrix"][0][3], .5)


if __name__ == "__main__":
    unittest.main()
