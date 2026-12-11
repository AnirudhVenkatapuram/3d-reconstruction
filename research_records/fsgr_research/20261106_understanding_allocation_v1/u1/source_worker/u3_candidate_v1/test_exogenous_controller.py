import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
from typed_counts import Event
from exogenous_controller import load_schedule,select_paired,prune_paired

def field(ids,scores,clone=(0,1,2),split=(3,4,5),forced=()):
    def m(ix):
        x=np.zeros(len(ids),dtype=bool);x[list(ix)]=True;return x
    return dict(ids=ids,clone_eligible=m(clone),split_eligible=m(split),forced_split=m(forced),scores=scores)
class Tests(unittest.TestCase):
    def test_different_rankings_share_exogenous_counts_and_corresponding_prune(self):
        e=Event(3000,6,1,1,1,7);ids=['a','b','c','d','e','f']
        qa=field(ids,[6,5,4,6,5,4]);qt=field(ids,[4,5,6,4,5,6])
        x=select_paired(e,qa,qt)
        self.assertFalse(np.array_equal(x['QA']['clone'],x['QT']['clone']))
        self.assertFalse(np.array_equal(x['QA']['split'],x['QT']['split']))
        common={i.slot for i in x['QA']['post_growth']}&{i.slot for i in x['QT']['post_growth']}
        scores={slot:0. for slot in common};scores['split:0:0']=5.
        p=prune_paired(e,x,exogenous_slot_scores=scores,forced_slots={'QA':set(),'QT':set()})
        self.assertEqual(p['selected_slots'],{'split:0:0'})
        for branch in ('QA','QT'):
            self.assertEqual(len(x[branch]['post_growth'])-int(p['masks'][branch].sum()),e.after)
    def test_independent_lineage_shortage_fails_not_position_match(self):
        e=Event(3000,6,1,1,0,8);a=field(['a','b','c','d','e','f'],[1]*6);b=field(['u','v','w','x','y','z'],[1]*6)
        with self.assertRaises(ValueError):select_paired(e,a,b)
    def test_forced_split_requires_common_legal_lineage(self):
        e=Event(3000,6,1,1,0,8);ids=['a','b','c','d','e','f']
        a=field(ids,[1]*6,forced=(3,));b=field(ids,[1]*6,split=(4,5))
        with self.assertRaises(ValueError):select_paired(e,a,b)
    def test_common_prune_shortage_fails(self):
        e=Event(1,2,0,1,3,0);ids=['a','b'];a=field(ids,[2,1],clone=(),split=(0,1));b=field(ids,[1,2],clone=(),split=(0,1));x=select_paired(e,a,b)
        common={i.slot for i in x['QA']['post_growth']}&{i.slot for i in x['QT']['post_growth']}
        with self.assertRaises(ValueError):prune_paired(e,x,exogenous_slot_scores={k:0. for k in common},forced_slots={'QA':set(),'QT':set()})
    def test_schedule_pinning_and_continuity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'s.json';p.write_text(json.dumps(dict(donor_task='U4-bicycle-s42-N',events=[dict(step=100, before=2,clones=1,splits=0,removals=0,after=3),dict(step=200,before=3,clones=0,splits=0,removals=1,after=2)])))
            h=hashlib.sha256(p.read_bytes()).hexdigest();_,events=load_schedule(p,h,expected_donor_task='U4-bicycle-s42-N');self.assertEqual(len(events),2)
            with self.assertRaises(ValueError):load_schedule(p,h,expected_donor_task='different-donor')
            p.write_text('{}')
            with self.assertRaises(RuntimeError):load_schedule(p,h,expected_donor_task='U4-bicycle-s42-N')

class PersistentAncestryTests(unittest.TestCase):
    def test_after_prune_new_identities_preserve_true_parent_not_slots(self):
        from typed_lineage import persistent_lineages
        e=Event(3000,6,1,1,1,7);ids=['a','b','c','d','e','f'];x=select_paired(e,field(ids,[6,5,4,6,5,4]),field(ids,[4,5,6,4,5,6]))
        common={i.slot for i in x['QA']['post_growth']}&{i.slot for i in x['QT']['post_growth']}; scores={k:0. for k in common};scores['split:0:0']=5.
        p=prune_paired(e,x,exogenous_slot_scores=scores,forced_slots={'QA':set(),'QT':set()})
        qa=persistent_lineages(e,x['QA']['post_growth'],p['masks']['QA']);qt=persistent_lineages(e,x['QT']['post_growth'],p['masks']['QT'])
        self.assertIn('a/c@3000',qa);self.assertIn('c/c@3000',qt)
        self.assertNotEqual(set(qa),set(qt));self.assertEqual((len(qa),len(qt)),(7,7))
        self.assertFalse(any(x.startswith('split:') for x in qa+qt))
