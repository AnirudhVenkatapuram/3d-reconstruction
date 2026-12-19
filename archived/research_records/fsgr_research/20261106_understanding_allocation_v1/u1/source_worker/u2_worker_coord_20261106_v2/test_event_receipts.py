import hashlib,json,tempfile,unittest
from pathlib import Path
import torch
from event_compare import _Captured,_TOKEN
from event_receipts import write_event,collect,ReceiptRefused

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        fields=('source_sha256','lineage_sha256','field_sha256','rng_sha256','camera_queue_sha256','camera_sampler_sha256','train_cameras_sha256','non_saliency_adc_sha256','strategy_settings_sha256')
        self.before={k:'a'*64 for k in fields};self.before.update(prefix={k:'b'*64 for k in ('checkpoint_sha256','sidecar_sha256','metadata_sha256')},observed_prior_operations=0,boundary_count=301,all_components={k:'c'*64 for k in ('optimizers','schedulers','scaler')})
        self.account='101|COMPLETED|50|gres/gpu=1|0:0\n102|COMPLETED|60|gres/gpu=1|0:0\n'
        self.frozen=dict(spec_sha256='d'*64,manifest_sha256='e'*64,source_sha256='a'*64,input_sha256='f'*64,jobs=['101','102'],accounting_sha256=hashlib.sha256(self.account.encode()).hexdigest())
        self.a,self.ash=self.create('A','101',[True,False]);self.t,self.tsh=self.create('T','102',[False,True])
    def create(self,arm,job,mask,before=None):
        task='U2-t02-42-0-'+arm;root=self.root/task;root.mkdir();owner=root/'OWNER.json';owner.write_text(json.dumps({'task_id':task}));oh=hashlib.sha256(owner.read_bytes()).hexdigest()
        row={'task_id':task,'capture':'t02','seed':42,'repeat':0,'arm':arm}
        event=_Captured(_TOKEN,row,before or self.before,{'clone':torch.tensor(mask),'split':torch.tensor([False,False])})
        return root,write_event(root,oh,job,event,spec_sha='d'*64,manifest_sha='e'*64,input_sha='f'*64)
    def run_collect(self):return collect(self.a,self.ash,self.t,self.tsh,frozen=self.frozen,accounting_text=self.account)
    def test_pair_and_no_overwrite(self):
        out=self.run_collect();self.assertEqual(out['typed_xor']['clone'],2);self.assertFalse(out['quality_result']);self.assertFalse(out['launch_allowed'])
        with self.assertRaises(FileExistsError):self.create_existing()
    def create_existing(self):
        owner=self.a/'OWNER.json';oh=hashlib.sha256(owner.read_bytes()).hexdigest();row={'task_id':self.a.name,'capture':'t02','seed':42,'repeat':0,'arm':'A'}
        event=_Captured(_TOKEN,row,self.before,{'clone':torch.tensor([True,False]),'split':torch.tensor([False,False])})
        write_event(self.a,oh,'101',event,spec_sha='d'*64,manifest_sha='e'*64,input_sha='f'*64)
    def test_tampering_and_missing_accounting(self):
        (self.a/'event_clone.bin').write_bytes(b'xx')
        with self.assertRaises(ReceiptRefused):self.run_collect()
        self.account='101|COMPLETED|50|gres/gpu=1|0:0\n';self.frozen['accounting_sha256']=hashlib.sha256(self.account.encode()).hexdigest()
        with self.assertRaises(ReceiptRefused):self.run_collect()
    def test_accounting_failure_and_excess(self):
        for state,elapsed in [('FAILED',50),('COMPLETED',14401)]:
            self.account=f'101|{state}|{elapsed}|gres/gpu=1|0:0\n102|COMPLETED|60|gres/gpu=1|0:0\n';self.frozen['accounting_sha256']=hashlib.sha256(self.account.encode()).hexdigest()
            with self.assertRaises(ReceiptRefused):self.run_collect()
    def test_mismatch_and_zero(self):
        path=self.t/'EVENT.json';r=json.loads(path.read_text());r['before']['field_sha256']='0'*64
        raw=(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n').encode();path.write_bytes(raw);self.tsh=hashlib.sha256(raw).hexdigest()
        with self.assertRaises(ReceiptRefused):self.run_collect()
        r['before']['field_sha256']=self.before['field_sha256'];data=(self.a/'event_clone.bin').read_bytes();(self.t/'event_clone.bin').write_bytes(data);r['mask_sha256']['clone']=hashlib.sha256(data).hexdigest()
        raw=(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n').encode();path.write_bytes(raw);self.tsh=hashlib.sha256(raw).hexdigest()
        with self.assertRaisesRegex(ReceiptRefused,'zero'):self.run_collect()
if __name__=='__main__':unittest.main()
