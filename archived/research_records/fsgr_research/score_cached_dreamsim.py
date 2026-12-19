"""Reuse one frozen metric model; exact upstream scoring and pair checks unchanged."""
from pathlib import Path
import json,runpy,sys
import dreamsim as package
root=Path(sys.argv[1]);helper=root/'source/paper1_v2_dreamsim.py';real=package.dreamsim;cache={}
def shared(*args,**kwargs):
 signature=(repr(args),repr(kwargs))
 if not cache:cache.update(signature=signature,value=real(*args,**kwargs))
 if signature!=cache['signature']:raise RuntimeError('Metric model settings changed')
 return cache['value']
package.dreamsim=shared
main=runpy.run_path(str(helper))['main']
for path in sorted(root.glob('*/*/metrics.json')):
 output=path.parent/'metrics_dreamsim.json'
 if output.exists():continue
 sys.argv=[str(helper),'--evaluation',str(path.parent)];main()
