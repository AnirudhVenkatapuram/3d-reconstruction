import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import subprocess
import unittest
import row
import matrix
from gsplat.strategy.default import DefaultStrategy

HERE=Path(__file__).resolve().parent;SPEC=json.loads((HERE/'SPEC.json').read_text())
driver=row.load_pinned(SPEC['source_pins']['b3_driver']['path'],SPEC['source_pins']['b3_driver']['sha256'],'b3_driver_fixture')
route=row.load_pinned(SPEC['source_pins']['route_contract']['path'],SPEC['source_pins']['route_contract']['sha256'],'b3_route_fixture')
import sys
sys.path.insert(0,'/scratch/qzf7nj/wriva/fsgr_research/20261101_t02_paired_growth_attribution_v1/source/python')
from fsgr.feature_steered_strategy import make_feature_steered_strategy


class FakeInspector:
    @staticmethod
    def inspect_config(config,capture,seed,arm,expected):return {'base_seen':arm},[]


def model():
    return NS(max_gaussians=0,cull_alpha_thresh=.1,densify_grad_thresh=.0008,densify_size_thresh=.01,
              split_screen_size=.05,cull_scale_thresh=.5,cull_screen_size=.15,stop_screen_size_at=4000,
              warmup_length=500,stop_split_at=15000,reset_alpha_every=30,refine_every=100,use_absgrad=True)


def receipt(cap,seed,arm,context):
    return {'task_id':f'B3_{cap}_s{seed}_r0_{arm}_{context}_splatfacto_vggt',
            'b2_base_arm':'C11' if arm=='CS' else arm,'b3_route_arm':arm,
            'context':context,'trainer_setup':False,'release_authority':False}


class RowTests(unittest.TestCase):
    def check(self,cap='t02',seed=42,arm='CS',context='shifted',m=None,r=None):
        cfg=NS(pipeline=NS(model=m or model()))
        return row.inspect_candidate(cfg,r or receipt(cap,seed,arm,context),capture=cap,seed=seed,arm=arm,context=context,
            expected=SPEC,inspector=FakeInspector,driver=driver,feature_factory=make_feature_steered_strategy,
            default_class=DefaultStrategy,route_contract=route)

    def test_40_fake_configs_and_route_definitions(self):
        seen=0
        for c in ('t02','t04'):
            for s in (42,43):
                for a in ('C00','C10','C01','C11','CS'):
                    for m in ('aligned','shifted'):
                        result,issues=self.check(c,s,a,m);self.assertEqual(issues,[])
                        self.assertEqual(result['b3_map_lambda_synthetic'],.25)
                        self.assertEqual(result['b3_strategy_max_gaussians_synthetic'],0)
                        if a=='CS':self.assertEqual(result['b3_cs_magnitude_ratio_synthetic'],2.)
                        seen+=1
        self.assertEqual(seen,40)

    def test_cs_base_arm_or_context_mismatch_fails(self):
        r=receipt('t02',42,'CS','shifted');r['b2_base_arm']='C10'
        self.assertTrue(any('identity mismatch' in x for x in self.check(r=r)[1]))

    def test_algorithmic_cap_rejected(self):
        m=model();m.max_gaussians=3
        with self.assertRaisesRegex(RuntimeError,'algorithmic cap'):self.check(m=m)

    def test_pinned_loader_rejects_changed_source(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'sample.py';path.write_text('value=1\n')
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(row.load_pinned(path,digest,'sample_fixture').value,1)
            path.write_text('value=2\n')
            with self.assertRaisesRegex(RuntimeError,'identity changed'):
                row.load_pinned(path,digest,'sample_fixture_changed')

    def test_matrix_preserves_failed_and_timed_out_rows(self):
        calls=[]
        def runner(cmd,**kwargs):
            calls.append(cmd)
            if len(calls)==1:return NS(returncode=1,stdout='bad output',stderr='first error')
            if len(calls)==2:raise subprocess.TimeoutExpired(cmd,300,output=b'partial',stderr=b'timeout detail')
            return NS(returncode=0,stdout='B3_CONFIG_AUDIT_JSON={"status":"PASS"}\n',stderr='')
        result=matrix.collect(HERE/'SPEC.json',{'CUDA_VISIBLE_DEVICES':''},'fake',runner=runner)
        self.assertEqual(len(result['rows']),40);self.assertEqual(result['status'],'FAIL')
        self.assertEqual(result['rows'][0]['stderr'],'first error')
        self.assertEqual(result['rows'][1]['stdout'],'partial')
        self.assertEqual(result['rows'][1]['stderr'],'timeout detail')


if __name__=='__main__':unittest.main()
