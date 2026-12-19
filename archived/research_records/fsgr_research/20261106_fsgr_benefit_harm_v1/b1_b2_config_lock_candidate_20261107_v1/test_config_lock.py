import copy
from dataclasses import dataclass
from pathlib import Path
import json
import math
import unittest
import build_selected as b
import canonical_config as c


@dataclass
class ExampleConfig:
    target: object
    rate: float
    path: Path
    options: dict


class ConfigLockTests(unittest.TestCase):
    def test_selected_24_actual_receipt_observations(self):
        result=json.loads(b.RESULT.read_text());rows=b.extract(result)
        self.assertEqual(len(rows),24)
        self.assertEqual(len({(x['identity']['capture'],x['identity']['seed'],x['identity']['arm']) for x in rows}),24)
        self.assertTrue(all(x['full_configuration_sha256'] is None and x['release_authority'] is False for x in rows))
        for x in rows:self.assertEqual(x['selected_observations_sha256'],b.digest(x['selected_observations']))
        for cap in ('t02','t04'):
            for seed in (42,43):
                fields=[x['selected_observations']['fields_as_recorded'] for x in rows
                        if x['identity']['capture']==cap and x['identity']['seed']==seed
                        and x['identity']['arm'] in ('C00','C10','C01','C11')]
                self.assertTrue(all(x==fields[0] for x in fields))

    def test_failed_duplicate_or_identity_changed_row_refused(self):
        base=json.loads(b.RESULT.read_text())
        bad=copy.deepcopy(base);bad['rows'][0]['returncode']=1
        with self.assertRaises(ValueError):b.extract(bad)
        bad=copy.deepcopy(base);bad['rows'][0]=copy.deepcopy(bad['rows'][1])
        with self.assertRaises(ValueError):b.extract(bad)
        bad=copy.deepcopy(base);bad['rows'][0]['result']['source_receipt']['arm']='wrong'
        with self.assertRaises(ValueError):b.extract(bad)
        bad=copy.deepcopy(base);del bad['rows'][0]['result']['fields']['model_target']
        with self.assertRaises(ValueError):b.extract(bad)

    def test_canonical_dataclass_and_mapping_order(self):
        a=ExampleConfig(target=int,rate=.25,path=Path('/data/input'),options={'z':2,'a':[1,2]})
        z=ExampleConfig(target=int,rate=.25,path=Path('/data/input'),options={'a':[1,2],'z':2})
        self.assertEqual(c.canonical_bytes(a),c.canonical_bytes(z));self.assertEqual(c.digest(a),c.digest(z))
        z.rate=.5;self.assertNotEqual(c.digest(a),c.digest(z))

    def test_rejects_local_target_extras_and_nonfinite(self):
        class Local:pass
        obj=ExampleConfig(target=Local,rate=.25,path=Path('/tmp'),options={})
        with self.assertRaisesRegex(ValueError,'nonportable'):c.canonical(obj)
        obj.target=int;obj.extra='not-a-field'
        with self.assertRaisesRegex(ValueError,'dynamic'):c.canonical(obj)
        del obj.extra;obj.rate=math.nan
        with self.assertRaisesRegex(ValueError,'nonfinite'):c.canonical(obj)

    def test_refuses_cycles_aliases_and_opaque_types(self):
        cycle=[];cycle.append(cycle)
        with self.assertRaisesRegex(ValueError,'cycle'):c.canonical(cycle)
        shared=[]
        with self.assertRaisesRegex(ValueError,'shared'):c.canonical([shared,shared])
        with self.assertRaisesRegex(ValueError,'opaque'):c.canonical({1,2})


if __name__=='__main__':unittest.main()
