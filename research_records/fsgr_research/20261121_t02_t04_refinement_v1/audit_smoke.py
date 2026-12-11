"""CPU post-smoke correctness gate; never auto-release on quality."""
import json
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
spec=json.loads((ROOT/'SPEC.json').read_text())
out=Path(spec['output_root'])/'smoke';failures=[];comparisons=[];rows=[]
for index in spec['smoke_indices']:
    row=spec['rows'][index];path=out/row['task_id']
    try:
        receipt=json.loads((path/'FIT_RECEIPT.json').read_text())
        operation=json.loads((path/'operation_check.json').read_text())
        config=json.loads((path/'CONFIG_RECEIPT.json').read_text())
        assert receipt['status']=='SMOKE_COMPLETE' and receipt['end']==1100
        assert config['common_prefix_verified']['component_digests_verified']
        assert config['common_prefix_verified']['first_rgb_verified']
        assert operation['finite_parameters'] and operation['optimizer_bindings']
        if row['component']=='clone_opacity': assert operation['stats']['clones']>0
        rows.append({'index':index,'status':'PASS','operation':operation})
    except Exception as e: failures.append({'index':index,'error':repr(e)})
for scene in ('t02','t04'):
    try:
        left=torch.load(out/f'{scene}_s42_abs_native/first_step_tensors.pt',map_location='cpu',weights_only=False)
        right=torch.load(out/f'{scene}_s42_clone_opacity/first_step_tensors.pt',map_location='cpu',weights_only=False)
        values={}
        for group in ('parameters','gradients'):
            assert left[group].keys()==right[group].keys()
            for key,value in left[group].items():
                other=right[group][key]
                if value is None or other is None:
                    assert value is None and other is None
                    continue
                diff=float((value-other).abs().max())
                values[group+'/'+key]=diff
                if not diff<1e-4: failures.append({'scene':scene,'tensor':group+'/'+key,'max_abs':diff})
        comparisons.append({'scene':scene,'max_abs_differences':values,'gate':'strict max_abs<1e-4'})
    except Exception as e: failures.append({'scene':scene,'error':repr(e)})
result={'status':'PASS_CORRECTNESS_ONLY' if not failures else 'FAIL_OR_GAP',
        'rows':rows,'first_step_comparisons':comparisons,'failures':failures,
        'scope':'No quality decision; independent-run gate retained. No automatic full-fit release.'}
with (ROOT/'SMOKE_AUDIT.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
