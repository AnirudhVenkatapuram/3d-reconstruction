import unittest
import numpy as np
from typed_counts import Event
from typed_lineage import post_growth,corresponding_prunes

def mask(n,*ids):
    x=np.zeros(n,dtype=bool);x[list(ids)]=True;return x
class Tests(unittest.TestCase):
    def test_native_order_and_child_slot_correspondence(self):
        event=Event(3000,5,1,2,2,6);ids=['a','b','c','d','e']
        a=post_growth(event,ids,mask(5,0),mask(5,1,3))
        b=post_growth(event,ids,mask(5,2),mask(5,0,4))
        self.assertEqual([(x.slot,x.parent) for x in a],[('base:a','a'),('base:c','c'),('base:e','e'),('clone:0','a'),('split:0:0','b'),('split:1:0','d'),('split:0:1','b'),('split:1:1','d')])
        common={x.slot for x in a}&{x.slot for x in b};scores={k:0. for k in common};scores['split:0:0']=5.;scores['clone:0']=4.
        selected,masks=corresponding_prunes(event,{'a':a,'b':b},scores=scores,forced={'a':set(),'b':set()})
        self.assertEqual(selected,{'split:0:0','clone:0'})
        for name,items in [('a',a),('b',b)]:
            self.assertEqual({x.slot for x,m in zip(items,masks[name]) if m},selected);self.assertEqual(len(items)-int(masks[name].sum()),6)
        self.assertNotEqual(next(x.parent for x in a if x.slot=='split:0:0'),next(x.parent for x in b if x.slot=='split:0:0'))
    def test_missing_correspondence_or_illegal_forced_fails(self):
        e=Event(1,3,0,1,1,3);ids=['a','b','c'];a=post_growth(e,ids,mask(3),mask(3,0));b=post_growth(e,ids,mask(3),mask(3,1))
        common={x.slot for x in a}&{x.slot for x in b};scores={k:0. for k in common}
        with self.assertRaises(ValueError):corresponding_prunes(e,{'a':a,'b':b},scores=scores,forced={'a':{'base:b'},'b':set()})
        with self.assertRaises(ValueError):corresponding_prunes(e,{'a':a,'b':b},scores={},forced={'a':set(),'b':set()})
    def test_invalid_masks_and_counts_fail(self):
        e=Event(1,3,1,1,0,5)
        with self.assertRaises(ValueError):post_growth(e,['a','b','c'],mask(3,0),mask(3,0))
        with self.assertRaises(ValueError):post_growth(e,['a','b','c'],[1,0,0],mask(3,1))
        with self.assertRaises(ValueError):post_growth(e,['a','a','c'],mask(3,0),mask(3,1))
        with self.assertRaises(ValueError):post_growth(e,['a','b','c'],mask(3),mask(3,1))
    def test_forced_union_and_deterministic_ties(self):
        e=Event(1,4,0,1,2,3);ids=['a','b','c','d'];a=post_growth(e,ids,mask(4),mask(4,0));b=post_growth(e,ids,mask(4),mask(4,1));common={x.slot for x in a}&{x.slot for x in b};scores={k:0. for k in common}
        selected,masks=corresponding_prunes(e,{'a':a,'b':b},scores=scores,forced={'a':{'base:c'},'b':set()})
        self.assertEqual(selected,{'base:c','base:d'});self.assertEqual(int(masks['a'].sum()),2)
