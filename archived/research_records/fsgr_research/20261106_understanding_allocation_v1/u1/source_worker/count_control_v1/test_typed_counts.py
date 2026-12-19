import unittest
import numpy as np
from typed_counts import Event, select, select_growth, select_removals, validate_schedule

class TypedCountsTests(unittest.TestCase):
    def setUp(self):
        self.e = Event(3000,5,1,1,1,6); self.ids = ['e','d','c','b','a']
        self.clone = np.array([1,1,0,0,0],dtype=bool)
        self.split = np.array([0,0,1,1,1],dtype=bool)
        self.forced = np.array([0,0,1,0,0],dtype=bool)
    def test_fixed_counts_with_distinct_rankings(self):
        c1,s1=select_growth(self.e,self.ids,[5,1,0,0,0],[0,0,0,9,8],self.clone,self.split,self.forced)
        c2,s2=select_growth(self.e,self.ids,[1,5,0,0,0],[0,0,0,8,9],self.clone,self.split,self.forced)
        self.assertEqual((int(c1.sum()),int(s1.sum())),(1,1))
        self.assertFalse(np.array_equal(c1,c2)); self.assertTrue(np.array_equal(s1,s2))
        self.assertFalse(np.any(c1 & s1))
        m=select_removals(self.e,['e','d','c/0','c/1','b','a','e/clone'],[0,1,2,3,4,5,6],np.ones(7,dtype=bool),np.zeros(7,dtype=bool))
        self.assertEqual(int(m.sum()),1); self.assertEqual(7-int(m.sum()),self.e.after)
    def test_ties_use_stable_lineage(self):
        chosen=select(['z','a','b'],[1,1,1],np.ones(3,dtype=bool),np.zeros(3,dtype=bool),2)
        self.assertEqual([x for x,v in zip(['z','a','b'],chosen) if v],['a','b'])
    def test_reject_illegal_interventions(self):
        with self.assertRaises(ValueError): select_growth(self.e,self.ids,[0]*5,[0]*5,self.clone,np.ones(5,dtype=bool),self.forced)
        with self.assertRaises(ValueError): select(self.ids,[0]*5,self.clone,self.forced,1)
        with self.assertRaises(ValueError): select(self.ids,[0]*5,self.clone,np.zeros(5,dtype=bool),3)
        with self.assertRaises(ValueError): select(self.ids,[0]*5,self.clone,np.zeros(5,dtype=bool),-1)
        with self.assertRaises(ValueError): select(self.ids,[float('nan')]*5,self.clone,np.zeros(5,dtype=bool),1)
        with self.assertRaises(ValueError): select(['a','a'],[0,1],np.ones(2,dtype=bool),np.zeros(2,dtype=bool),1)
        with self.assertRaises(ValueError): select_removals(self.e,self.ids,[0]*5,np.ones(5,dtype=bool),np.zeros(5,dtype=bool))
    def test_schedule_equation_and_continuity(self):
        validate_schedule([self.e,Event(3100,6,0,0,1,5)])
        with self.assertRaises(ValueError): Event(1,5,1,1,1,7).validate()
        with self.assertRaises(ValueError): validate_schedule([self.e,Event(3100,5,0,0,1,4)])
        with self.assertRaises(ValueError): validate_schedule([self.e,Event(3000,6,0,0,1,5)])

if __name__ == '__main__': unittest.main()
