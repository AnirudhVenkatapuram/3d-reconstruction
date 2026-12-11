import copy,json,types,unittest
from pathlib import Path
from unittest.mock import patch
from campaign_worker import task_row,all_rows,apply_paired_settings,build,launch
from worker_skeleton import NotReleased

def config():
    obj=types.SimpleNamespace
    return obj(pipeline=obj(model=obj(camera_optimizer=obj(mode=None)),datamanager=obj(dataparser=obj())),machine=obj(seed=None),viewer=obj(quit_on_train_completion=False))

class Tests(unittest.TestCase):
    def test_manifest_has_64_unique_rows_and_outputs(self):
        rows=all_rows();self.assertEqual(len(rows),64);self.assertEqual(len({x['task_id'] for x in rows}),64);self.assertEqual(len({x['output_dir'] for x in rows}),64)
        self.assertEqual(len({(x['capture'],x['seed'],x['repeat'],x['arm']) for x in rows}),64)
    def test_ids_match_master_planning_manifest(self):
        path=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/PLANNED_TASKS.jsonl')
        planned=[r['task_id'] for r in map(json.loads,path.read_text().splitlines()) if r['phase']=='U2']
        self.assertEqual([r['task_id'] for r in all_rows()],planned)
    def test_wrong_identity_fails_closed(self):
        for bad in [('t02',True,0,'N'),('t04',44,0,'A'),('t02',42,2,'Z'),('t00',42,0,'R'),('t02',42,0,'bad')]:
            with self.assertRaises(ValueError):task_row(*bad)
        row=task_row('t02',42,0,'N');row['output_dir']='/tmp/unpinned'
        with self.assertRaises(RuntimeError):build(row)
    def test_native_frozen_settings(self):
        c=apply_paired_settings(config(),pack='/pack',seed=43,checkpoint='/checkpoint',output_dir='/out')
        self.assertEqual(c.pipeline.datamanager.dataparser.data.as_posix(),'/pack')
        self.assertEqual(c.pipeline.datamanager.train_cameras_sampling_seed,43)
        self.assertFalse(c.pipeline.datamanager.dataparser.load_3D_points)
        self.assertTrue(c.pipeline.model.use_absgrad);self.assertEqual(c.pipeline.model.num_random,50000)
        self.assertEqual(c.pipeline.model.densify_grad_thresh,.0008);self.assertEqual(c.pipeline.model.stop_split_at,15000)
        self.assertEqual(c.pipeline.model.camera_optimizer.mode,'off');self.assertTrue(c.load_scheduler);self.assertEqual(c.steps_per_save,1000);self.assertEqual(c.max_num_iterations,28999);self.assertEqual(1001+c.max_num_iterations-1,29999)
    def test_hard_stop(self):
        with self.assertRaises(NotReleased):launch()

class GuardWiringTests(unittest.TestCase):
    def test_teacher_guard_runs_after_existing_restored_setup(self):
        from campaign_worker import bind_feature_guard_after_setup
        calls=[]
        class T:
            def setup(self):calls.append('restore')
        def source(cap):calls.append('source');return {'capture':cap}
        def guard(t,arm,sources):calls.append('guard');return {'status':'mock'}
        bind_feature_guard_after_setup(T,arm='F',capture='t02',source_loader=source,guard_installer=guard)
        t=T();t.setup();self.assertEqual(calls,['restore','source','guard']);self.assertEqual(t._u2_teacher_guard_receipt['status'],'mock')

    def test_fa_installs_f_route_after_teacher_guard(self):
        from campaign_worker import bind_feature_guard_after_setup
        calls=[]
        class T:
            def setup(self):calls.append('restore_and_map')
        def source(cap):return {'capture':cap}
        def guard(t,arm,sources):calls.append('teacher');return {'status':'mock'}
        def adapter(t):calls.append('combined_adc_extra_backward');return object()
        bind_feature_guard_after_setup(T,arm='FA',capture='t02',source_loader=source,guard_installer=guard,fa_adapter_installer=adapter)
        t=T();t.setup();self.assertEqual(calls,['restore_and_map','teacher','combined_adc_extra_backward']);self.assertIsNotNone(t._u2_fa_route_adapter)

class ReceiptWiringTests(unittest.TestCase):
    def test_build_precedes_claim_and_receipt(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from campaign_worker import prepare_claimed,task_row
        calls=[];row=task_row('t02',42,0,'N')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'OWNER.json').write_text('owner')
            def build_(row):calls.append('build');return 'cfg','trainer',{'execution':'HARD_BLOCKED'}
            def claim_(*args):calls.append('claim');return p
            def event_(*args,**kwargs):calls.append('ready')
            with patch('campaign_worker.build',side_effect=build_),patch('campaign_lock.claim_planned_output',side_effect=claim_),patch('task_receipts.append_event',side_effect=event_):
                _,_,info=prepare_claimed(row,frozen_lock_path='frozen',expected_lock_sha256='a'*64)
            self.assertEqual(calls,['build','claim','ready']);self.assertEqual(info['task_state'],'READY_NOT_RELEASED')
