import json
from pathlib import Path
import tempfile
import unittest

from validator import ARMS, SELECTED, sha, task_id, validate


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True))


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name); self.docs={}; self.refs={}; self.rows=[]; sources=[]
        for c in ('t02','t04'):
            for s in (42,43):
                for r in (0,1):
                    for a in ARMS:
                        src=task_id('B2',c,s,r,a)
                        checkpoint=self.root/(src+'.ckpt'); checkpoint.write_bytes(src.encode())
                        digest=sha(checkpoint)
                        sources.append({'task_id':src,'accounting_state':'COMPLETED','exit_code':'0:0',
                                        'audit_status':'PASS','checkpoint_sha256':digest})
                        if a in SELECTED:
                            self.rows.append({'task_id':task_id('A1',c,s,r,a),'source_B2_task_id':src,
                                              'source_checkpoint_path':str(checkpoint),
                                              'source_checkpoint_sha256':digest})
        self.put('b2_audit', {'phase':'B2','status':'PASS','correctness_passed':True,'tasks':sources})
        self.put('b6_decision', {'phase':'B6','status':'COMPLETE','terminal_outcome':'SCOPED_FINDING',
                                 'b2_audit_sha256':self.refs['b2_audit']['sha256']})
        self.put('validation_gate', {'status':'PASS','b2_audit_sha256':self.refs['b2_audit']['sha256'],
                    'metric':'DreamSim','candidate':'C10','comparator':'N','threshold':'0.005',
                    'repeat_averaged_within_seed':True,'seed_ids':[42,43],'repeat_ids':[0,1],
                    'per_capture_passed':{'t02':True,'t04':True},'c00_c11_comparisons_reported':True})
        self.put('exposure_audit', {'status':'PASS','fitting_reporting_overlap':0,'teacher_reporting_overlap':0,
                   'history_disclosed':True,'historical_target_included_training_disclosed':True,
                   'calibration_exposure_disclosed':True})
        artifact_files={}
        for kind in ('reporting_ids','masks','scoring_source','metric_environment'):
            path=self.root/(kind+('.py' if kind=='scoring_source' else '.json'))
            path.write_text('# mock scorer\n' if kind=='scoring_source' else '{}')
            artifact_files[kind]={'path':str(path),'sha256':sha(path)}
        hashes={k:v['sha256'] for k,v in artifact_files.items()}
        self.put('evaluation_spec', {'status':'FROZEN','reporting_counts':{'t02':10,'t04':30},
                  'metric_primary':'DreamSim','test_view_fitting':False,'test_view_teacher_context':False,
                  'new_target_dependent_evaluation_fitting':False,'artifact_hashes':hashes,'artifact_files':artifact_files})
        self.put('input_verification', {'status':'PASS','evaluation_spec_sha256':self.refs['evaluation_spec']['sha256'],
                  'exposure_audit_sha256':self.refs['exposure_audit']['sha256'],'artifact_hashes_verified':hashes,
                  'all_reporting_ids_and_masks_verified':True,'source_environment_and_script_verified':True,
                  'current_fitting_and_teacher_exclusion_verified':True})
        self.put('budget_accounting', {'status':'FINAL_ACCOUNTED','all_project_gpu_jobs_included':True,
                  'scheduler_inventory_verified_clear':True,'b6_allocated_gpu_hours':'1',
                  'prior_a1_allocated_gpu_hours':'0','overall_allocated_gpu_hours':'100'})
        for row in self.rows:
            row['input_verification_sha256']=self.refs['input_verification']['sha256']
            row['evaluation_spec_sha256']=self.refs['evaluation_spec']['sha256']
        self.lock={'status':'FROZEN_CANDIDATE','evidence':self.refs,'rows':self.rows,
                   'scientific_new_fits':0,'requested_a1_gpu_hours':'4','release_stage':'probe'}
        self.path=self.root/'lock.json'

    def put(self, name, value):
        path=self.root/(name+'.json'); write(path,value); self.docs[name]=value
        self.refs[name]={'path':str(path),'sha256':sha(path)}

    def run_check(self):
        write(self.path,self.lock)
        return validate(self.path,sha(self.path))

    def test_complete_candidate_never_releases(self):
        result=self.run_check()
        self.assertEqual(result['status'],'CANDIDATE_CHECK_PASS_NEEDS_MASTER_DECISION')
        self.assertFalse(result['release_authority'])

    def test_missing_b6_and_failing_screen_close(self):
        self.docs['b6_decision']['status']='IN_PROGRESS';self.put('b6_decision',self.docs['b6_decision'])
        self.docs['validation_gate']['per_capture_passed']['t04']=False;self.put('validation_gate',self.docs['validation_gate'])
        issues=self.run_check()['issues']
        self.assertTrue(any('B6 terminal' in x for x in issues))
        self.assertTrue(any('validation-screen' in x for x in issues))

    def test_corrupt_checkpoint_and_missing_task(self):
        Path(self.rows[0]['source_checkpoint_path']).write_bytes(b'changed')
        self.lock['rows'].pop()
        issues=self.run_check()['issues']
        self.assertTrue(any('checkpoint bytes changed' in x for x in issues))
        self.assertTrue(any('exactly 32' in x for x in issues))

    def test_exposure_and_shared_budget_close(self):
        self.docs['exposure_audit']['teacher_reporting_overlap']=1;self.put('exposure_audit',self.docs['exposure_audit'])
        self.docs['budget_accounting']['b6_allocated_gpu_hours']='3';self.put('budget_accounting',self.docs['budget_accounting'])
        issues=self.run_check()['issues']
        self.assertTrue(any('exposure protections' in x for x in issues))
        self.assertTrue(any('shared cap' in x for x in issues))

    def test_wrong_lock_digest_fails(self):
        write(self.path,self.lock)
        self.assertEqual(validate(self.path,'0'*64)['status'],'FAIL_CLOSED')

    def test_array_requires_separately_accounted_gpu_probe(self):
        self.lock['release_stage']='array'
        self.assertEqual(self.run_check()['status'],'FAIL_CLOSED')
        self.put('evaluation_probe', {'phase':'A1_EVAL_ONLY','status':'PASS','gpu_model':'NVIDIA RTX A6000',
             'evaluation_spec_sha256':self.refs['evaluation_spec']['sha256'],'checkpoint_unchanged':True,
             'no_target_teacher':True,'no_target_fitting':True,'metric_environment_verified':True,
             'slurm_id':'123','accounting_state':'COMPLETED','allocated_gpu_hours':'0.5'})
        self.docs['budget_accounting']['prior_a1_allocated_gpu_hours']='0.5'
        self.put('budget_accounting',self.docs['budget_accounting'])
        self.lock['requested_a1_gpu_hours']='3.5'
        self.assertEqual(self.run_check()['status'],'CANDIDATE_CHECK_PASS_NEEDS_MASTER_DECISION')

    def test_b2_task_failure_and_no_unsupported_optimization(self):
        self.docs['b2_audit']['tasks'][0]['accounting_state']='FAILED';self.put('b2_audit',self.docs['b2_audit'])
        self.docs['evaluation_spec']['new_target_dependent_evaluation_fitting']=True
        self.put('evaluation_spec',self.docs['evaluation_spec'])
        issues=self.run_check()['issues']
        self.assertTrue(any('failed/incomplete' in x for x in issues))
        self.assertTrue(any('evaluation settings' in x for x in issues))


if __name__ == '__main__': unittest.main()
