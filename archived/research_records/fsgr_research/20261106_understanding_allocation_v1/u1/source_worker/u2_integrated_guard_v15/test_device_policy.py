import random,unittest
import numpy as np
import torch
from device_policy import validate_device,rng_snapshot,DeviceRefused
from state_transaction import probe_transaction,StateRefused
from test_state_transaction import Tests as Fixtures

class Tests(unittest.TestCase):
    def test_unknown_device_refused(self):
        self.assertEqual(str(validate_device('cpu')),'cpu')
        for value in ('meta','cuda'):
            with self.assertRaises(DeviceRefused):validate_device(value)
    def test_rng_mutation_and_no_restoration(self):
        t,a,p=Fixtures().make()
        random_before=random.getstate();np_before=np.random.get_state()
        try:
            for mutate in (lambda:random.random(),lambda:np.random.random(),lambda:torch.rand(1)):
                t._u2_probe_discarded=False
                with self.assertRaises(StateRefused):
                    with probe_transaction(t,a,p):mutate()
                self.assertTrue(t._u2_probe_discarded)
        finally:
            random.setstate(random_before);np.random.set_state(np_before)

if __name__=='__main__':unittest.main()
