import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import audit


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class AuditTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        root = Path(tmp.name); pack = root/'pack'; images = pack/'images'; images.mkdir(parents=True)
        canonical = root/'canonical'/'images'; canonical.mkdir(parents=True)
        names = [f'images/i{i}.png' for i in range(6)]
        for i, name in enumerate(names):
            target = canonical/Path(name).name
            Image.new('RGB', (4,3), (i,0,0)).save(target)
            (pack/name).symlink_to(target)
        frames = [dict(file_path=n, w=4, h=3, fl_x=2., fl_y=2., cx=2., cy=1.5,
                   transform_matrix=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]) for n in names]
        splits = dict(train=names[:4], val=names[4:5], test=names[5:])
        transform = {'frames':frames, **{k+'_filenames':v for k,v in splits.items()}}
        write(pack/'transforms.json', transform)
        for kind, values in splits.items():
            write(pack/f'transforms_{kind}.json', {'frames':[f for f in frames if f['file_path'] in values]})
        sha = audit.sha(pack/'transforms.json')
        train = splits['train']; stems = [Path(n).stem for n in train]
        contexts = {s:[s]+[o for o in stems if o != s] for s in stems}
        inputs = {n:audit.sha(pack/n) for n in train}
        canonical_manifest = root/'canonical'/'canonical_manifest.json'
        write(canonical_manifest, {'images': [{'image': n, 'image_sha256': audit.sha(pack/n)} for n in names]})
        common = {'pack':str(pack), 'transforms_sha256':sha, 'input_sha256':inputs,
                  'training_stems':stems, 'context_membership':contexts, 'train_only':True,
                  'checkpoint_sha256': {'model': 'x', 'config': 'y'},
                  'checkpoint': str(root/'teacher'), 'vggt_checkpoint': str(root/'teacher')}
        plan, prov, manifest = [root/n for n in ('plan.json','prov.json','manifest.json')]
        for p in (plan, prov, manifest): write(p, common)
        cache = root/'cache'; cache.mkdir()
        entries = []
        for s in stems:
            (cache/(s+'.npz')).write_bytes(s.encode())
            entries.append({'stem':s,'npz':s+'.npz'})
        write(cache/'index.json', {'entries':entries})
        token = dict(common, cache_sha256={p.name:audit.sha(p) for p in cache.iterdir()})
        write(cache/'provenance.json', token)
        old = root/'old_plan.json'
        write(old, {'pack':str(pack), 'input_sha256':{str(pack/'transforms.json'):sha,
                   **{str(pack/n):h for n,h in inputs.items()}}})
        prefix = root/'prefix.json'; write(prefix, {'step':1000,'next_step':1001,
                                            'first_forward':{'stem':stems[0]}})
        self.spec = dict(pack=str(pack), split_counts={'train':4,'val':1,'test':1},
            attention_plan=str(plan), attention_provenance=str(prov), attention_manifest=str(manifest),
            token_dir=str(cache), token_provenance=str(cache/'provenance.json'),
            prefix_source_plan=str(old), prefix_metadata=[str(prefix)],
            teacher_expected_sha256s=['x','y'], teacher_snapshot=str(root/'teacher'),
            canonical_images=str(canonical), canonical_manifest=str(canonical_manifest),
            canonical_manifest_expected_sha256=audit.sha(canonical_manifest))
        self.pack, self.cache, self.prov, self.canonical = pack, cache, prov, canonical

    def test_valid_then_changed_rgb(self):
        self.assertEqual(audit.check_scene(self.spec)['issues'], [])
        Image.new('RGB',(4,3),(255,0,0)).save(self.pack/'images/i0.png')
        self.assertTrue(any('RGB provenance digest mismatch' in x for x in audit.check_scene(self.spec)['issues']))

    def test_cache_tamper_and_context_leak(self):
        (self.cache/'i0.npz').write_bytes(b'tamper')
        provenance = audit.read(self.prov); provenance['context_membership']['i0'][1] = 'i5'
        write(self.prov, provenance)
        issues = audit.check_scene(self.spec)['issues']
        self.assertTrue(any('token-cache hash mismatch' in x for x in issues))
        self.assertTrue(any('non-training attention context' in x for x in issues))

    def test_camera_mismatch_and_split_overlap(self):
        path = self.pack/'transforms.json'; data = audit.read(path)
        data['val_filenames'] = [data['train_filenames'][0]]
        data['frames'][0]['w'] = 5
        write(path, data)
        issues = audit.check_scene(self.spec)['issues']
        self.assertTrue(any('split filenames overlap' in x for x in issues))
        self.assertTrue(any('dimensions disagree' in x for x in issues))

    def test_safe_child_rejects_path_escape(self):
        with self.assertRaises(ValueError): audit.safe_child(self.pack, '../old_plan.json')

    def test_canonical_symlink_exact_name_and_no_escape(self):
        self.assertEqual(audit.canonical_training_image(self.pack, 'images/i0.png', self.canonical),
                         (self.canonical/'i0.png').resolve())
        image = self.pack/'images/i0.png'
        image.unlink(); image.symlink_to(self.canonical/'i1.png')
        with self.assertRaises(ValueError):
            audit.canonical_training_image(self.pack, 'images/i0.png', self.canonical)
        other = self.canonical.parent.parent/'other'/'images'; other.mkdir(parents=True)
        Image.new('RGB', (4,3)).save(other/'i0.png')
        image.unlink(); image.symlink_to(other/'i0.png')
        with self.assertRaises(ValueError):
            audit.canonical_training_image(self.pack, 'images/i0.png', self.canonical)
        for name in ('../canonical/images/i0.png', '/tmp/outside.png', 'images/../i0.png'):
            with self.assertRaises(ValueError):
                audit.canonical_training_image(self.pack, name, self.canonical)


if __name__ == '__main__': unittest.main()
