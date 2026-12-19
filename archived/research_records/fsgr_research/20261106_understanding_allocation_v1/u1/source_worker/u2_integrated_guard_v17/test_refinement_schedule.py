import unittest
from refinement_schedule import FrozenSchedule,ScheduleRefused,witness_growth
class Strategy:
    refine_start_iter=500;refine_stop_iter=15000;refine_every=100;reset_every=3000;pause_refine_after_reset=200
    def _grow_gs(self,params,optimizers,state,step):return 'grew'
class Tests(unittest.TestCase):
    def test_bounds_and_schedule(self):
        self.assertEqual(FrozenSchedule(1001,1100,1100).event_step,1100)
        for values in ((1001,30000,1100),(1001,1099,1100),(1000,1100,1100)):
            with self.assertRaises(ScheduleRefused):FrozenSchedule(*values)
    def test_event_witness_and_missing(self):
        strategy=Strategy();original=strategy._grow_gs.__func__
        with witness_growth(strategy,1100) as seen:self.assertEqual(strategy._grow_gs(None,None,None,1100),'grew')
        self.assertTrue(seen);self.assertIs(strategy._grow_gs.__func__,original)
        with self.assertRaises(ScheduleRefused):
            with witness_growth(strategy,1100):pass
        self.assertIs(strategy._grow_gs.__func__,original)
        strategy.pause_refine_after_reset=1200
        with self.assertRaises(ScheduleRefused):
            with witness_growth(strategy,1100):pass
if __name__=='__main__':unittest.main()
