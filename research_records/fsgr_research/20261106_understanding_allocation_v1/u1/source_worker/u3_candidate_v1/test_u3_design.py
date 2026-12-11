import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
from typed_counts import Event
from u3_design import replay_rows,fork_rows,actual_events,validate_donor_tape,choose_local_branches,launch

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Tests(unittest.TestCase):
    def test_fixed_matrices_and_event_selection(self):
        a=replay_rows();b=fork_rows({'t02':[3000,10000],'t04':[3100,10100]})
        self.assertEqual(len(a),32);self.assertEqual(len({x['task_id'] for x in a}),32)
        self.assertEqual(len(b),40);self.assertEqual(len({x['task_id'] for x in b}),40)
        self.assertTrue(all(x['donor_task'].endswith('-r0-'+x['donor']) and not x['map_reinjection'] for x in a))
        self.assertEqual(actual_events([2900,3100,10000]),[3100,10000])
        with self.assertRaises(ValueError):actual_events([10000])
        with self.assertRaises(ValueError):actual_events([3000,2900,10000])
    def test_equal_counts_distinct_identities_and_repeat(self):
        e=Event(3000,6,1,1,0,8);ids=['a','b','c','d','e','f']
        ce=np.array([1,1,1,0,0,0],dtype=bool);se=~ce;forced=np.zeros(6,dtype=bool)
        scores={'gradient':[5,4,3,5,4,3],'aligned':[1,5,3,1,5,3],'shifted':[1,2,5,1,2,5]}
        out=choose_local_branches(e,ids,ce,se,forced,scores,random_seed=17)
        for masks in out.values():self.assertEqual((int(masks['clone'].sum()),int(masks['split'].sum())),(1,1));self.assertFalse(np.any(masks['clone']&masks['split']))
        self.assertFalse(np.array_equal(out['aligned']['clone'],out['shifted']['clone']))
        self.assertTrue(np.array_equal(out['gradient']['split'],out['gradient_repeat']['split']))
        self.assertTrue(np.array_equal(out['uniform']['clone'],choose_local_branches(e,ids,ce,se,forced,scores,random_seed=17)['uniform']['clone']))
        with self.assertRaises(ValueError):choose_local_branches(Event(1,6,3,3,0,12),ids,ce,se,forced,scores,random_seed=17)
    def test_tape_hash_mask_count_rng_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);mask=root/'mask.npy';np.save(mask,np.packbits(np.array([0,1,0],dtype=np.uint8)),allow_pickle=False)
            rng={k:'a'*64 for k in ('python','numpy','torch_cpu','torch_cuda')}
            event=dict(operation='duplicate',before=3,after=4,selected=1,mask_length=3,rng_before=rng,rng_after=rng,mask_file='mask.npy',mask_sha256=sha(mask))
            m=dict(mode='adaptive_record',exact_event_count_rng_checks=True,total_operations=1,phases=[dict(step=1100,phase='grow',before=3,after=4,operations=[event])])
            p=root/'manifest.json';p.write_text(json.dumps(m));result=validate_donor_tape(root,expected_manifest_sha=sha(p))
            self.assertFalse(result['gpu_replay_verified']);mask.write_bytes(b'bad')
            with self.assertRaises(RuntimeError):validate_donor_tape(root,expected_manifest_sha=sha(p))
            with self.assertRaises(RuntimeError):validate_donor_tape(root,expected_manifest_sha='0'*64)
    def test_no_launch(self):
        with self.assertRaises(RuntimeError):launch()
