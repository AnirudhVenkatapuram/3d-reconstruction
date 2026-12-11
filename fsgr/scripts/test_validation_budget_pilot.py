"""Budget-isolation checks; no GPU or pretrained weights are required."""
import json
from pathlib import Path
import tempfile
import unittest

import prepare_validation_budget_pilot as pilot
import prepare_recreation_budget_pilot as recreation


class BudgetIsolationTest(unittest.TestCase):
    def test_recreation_includes_all_targets_in_student_and_teacher(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent = root / "splits/reconstruction/100"
            cache = root / "parent_cache"
            parent.mkdir(parents=True)
            cache.mkdir()
            names = [f"images/im_{index:03}.png" for index in range(100)]
            context, val, test = names[:85], names[85:90], names[90:]
            for name in names:
                (parent / name).parent.mkdir(exist_ok=True)
                (parent / name).write_bytes(name.encode())
            frames = [dict(file_path=name, transform_matrix=[[index, 0, 0, 1]]) for index, name in enumerate(names)]
            pilot.write(parent / "transforms.json", dict(frames=frames, train_filenames=names, val_filenames=val, test_filenames=test))
            pilot.write(parent.parents[1] / "master_split.json", dict(pool_fps_order=list(reversed(context))))
            entries = []
            for name in names:
                stem = Path(name).stem
                (cache / (stem + ".npz")).write_bytes(stem.encode())
                entries.append(dict(stem=stem, npz=stem + ".npz"))
            pilot.write(cache / "index.json", dict(entries=entries))
            pilot.write(cache / "provenance.json", dict(single_image_context=True, train_only=True, input_sha256={name: pilot.sha(parent / name) for name in names}))
            for budget, expected in [(50, 58), (25, 37)]:
                pack, reduced_cache = recreation.subset_recreation_pack(root / "stage", dict(pack=str(parent), feature_cache_dir=str(cache)), budget)
                data = pilot.read(pack / "transforms.json")
                train = set(data["train_filenames"])
                self.assertEqual(len(train), expected)
                self.assertLess(set(val + test), train)
                self.assertEqual(train - set(val + test), set(list(reversed(context))[:expected-15]))
                self.assertEqual(set(pilot.read(reduced_cache / "provenance.json")["input_sha256"]), train)
                self.assertEqual({entry["stem"] for entry in pilot.read(reduced_cache / "index.json")["entries"]}, {Path(name).stem for name in train})
                self.assertEqual(data["val_filenames"], val)
                self.assertEqual(data["test_filenames"], test)

    def test_nested_fps_prefix_and_fixed_evaluation_and_single_image_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent = root / "splits/heldout/100"
            cache = root / "parent_cache"
            parent.mkdir(parents=True)
            cache.mkdir()
            names = [f"images/im_{index:03}.png" for index in range(100)]
            train, val, test = names[:85], names[85:90], names[90:]
            frames = [dict(file_path=name, transform_matrix=[[index, 0, 0, 1]], fl_x=17.5) for index, name in enumerate(names)]
            for name in names:
                (parent / name).parent.mkdir(exist_ok=True)
                (parent / name).write_bytes(name.encode())
            pilot.write(parent / "transforms.json", dict(frames=frames, train_filenames=train, val_filenames=val, test_filenames=test))
            pilot.write(parent.parents[1] / "master_split.json", dict(pool_fps_order=list(reversed(train))))
            entries = []
            for name in train:
                stem = Path(name).stem
                (cache / (stem + ".npz")).write_bytes(stem.encode())
                entries.append(dict(stem=stem, npz=stem + ".npz"))
            pilot.write(cache / "index.json", dict(entries=entries))
            pilot.write(cache / "provenance.json", dict(single_image_context=True, train_only=True,
                input_sha256={name: pilot.sha(parent / name) for name in train}))
            spec = dict(pack=str(parent), feature_cache_dir=str(cache))
            pack50, cache50 = pilot.subset_pack(root / "stage", spec, 50)
            pack25, cache25 = pilot.subset_pack(root / "stage", spec, 25)
            a, b = pilot.read(pack50 / "transforms.json"), pilot.read(pack25 / "transforms.json")
            self.assertEqual(len(a["train_filenames"]), 43)
            self.assertEqual(len(b["train_filenames"]), 22)
            self.assertEqual(set(a["train_filenames"]), set(list(reversed(train))[:43]))
            self.assertLess(set(b["train_filenames"]), set(a["train_filenames"]))
            self.assertEqual(a["val_filenames"], val)
            self.assertEqual(b["test_filenames"], test)
            self.assertEqual(pilot.read(pack50 / "transforms_val.json"), pilot.read(pack25 / "transforms_val.json"))
            self.assertEqual(pilot.read(pack50 / "transforms_test.json"), pilot.read(pack25 / "transforms_test.json"))
            for pack, selected_cache in [(pack50, cache50), (pack25, cache25)]:
                selected = set(pilot.read(pack / "transforms.json")["train_filenames"])
                provenance = pilot.read(selected_cache / "provenance.json")
                self.assertEqual(set(provenance["input_sha256"]), selected)
                self.assertTrue(provenance["subset_derivation"]["independent_single_image_reuse_only"])
                self.assertFalse(provenance["subset_derivation"]["geometry_multiview_cache_reused"])
                self.assertEqual({entry["stem"] for entry in pilot.read(selected_cache / "index.json")["entries"]}, {Path(name).stem for name in selected})
                self.assertEqual({path.name for path in selected_cache.glob("*.npz")}, {Path(name).stem + ".npz" for name in selected})
                for name in val + test:
                    self.assertEqual((pack / name).read_bytes(), (parent / name).read_bytes())

    def test_rejects_multiview_parent_context(self):
        # The cache itself is not a safe subset if features depend on other views.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent = root / "splits/heldout/100"
            cache = root / "cache"
            parent.mkdir(parents=True)
            cache.mkdir()
            names = [f"im_{index}.png" for index in range(85)]
            pilot.write(parent / "transforms.json", dict(train_filenames=names, val_filenames=[], test_filenames=[], frames=[]))
            pilot.write(parent.parents[1] / "master_split.json", dict(pool_fps_order=names))
            pilot.write(cache / "provenance.json", dict(single_image_context=False, train_only=True))
            with self.assertRaises(AssertionError):
                pilot.subset_pack(root / "stage", dict(pack=str(parent), feature_cache_dir=str(cache)), 50)


if __name__ == "__main__":
    unittest.main()
