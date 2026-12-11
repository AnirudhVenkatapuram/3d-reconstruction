import copy,unittest
from compare import compare
class TestCompare(unittest.TestCase):
    def setUp(self):
        self.p={'kind':'dataclass','class':'nerfstudio.engine.trainer.TrainerConfig','fields': [['_target',{'kind':'paused'}],['output_dir',{'kind':'path','value':'old'}],['nested',{'x':1}]]}
        self.a=copy.deepcopy(self.p);self.a['fields'][0][1]={'kind':'active'};self.a['fields'][1][1]={'kind':'path','value':'new'}
        self.r={'_target':{'before':self.p['fields'][0][1],'after':self.a['fields'][0][1]},'output_dir':{'before':self.p['fields'][1][1],'after':self.a['fields'][1][1]}}
    def test_exact(self):self.assertEqual(compare(self.p,self.a,self.r)['status'],'MATCH_NOT_RELEASE')
    def test_other_change(self):
        self.a['fields'][2][1]['x']=2
        with self.assertRaises(ValueError):compare(self.p,self.a,self.r)
    def test_unauthorized_and_duplicate(self):
        self.r['_target']['after']={'kind':'spoof'}
        with self.assertRaises(ValueError):compare(self.p,self.a,self.r)
        self.a['fields'].append(['nested',{}])
        with self.assertRaises(ValueError):compare(self.p,self.a,self.r)
    def test_missing_replacement(self):
        del self.r['output_dir']
        with self.assertRaises(ValueError):compare(self.p,self.a,self.r)
if __name__=='__main__':unittest.main()
