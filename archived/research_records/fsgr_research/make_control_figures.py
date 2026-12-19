from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
run=root/'20261019_appearance_controls'
variants=['audit','dense_photo','dense_dc_photo','dense_linear_photo','native_sh_photo','stock_continue','stock_fixed_background']
labels=['Frozen base','Bounded SH1 adapter','Bounded DC adapter','Linear SH1 adapter','Ordinary SH appearance','Native continuation','Native fixed background']
colors=['#999999','#b88642','#b88642','#b88642','#477b9f','#37866e','#37866e']
fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
for axis,split in zip(axes,['val','test']):
 values=[json.loads((run/name/(split+'.json')).read_text())['aggregate']['dreamsim'] for name in variants]
 axis.barh(labels,values,color=colors)
 axis.invert_yaxis();axis.set_xlim(0,.09)
 axis.set_xlabel('DreamSim distance, lower is better')
 axis.set_title('Validation (selection)' if split=='val' else 'Test (reporting only)')
 for i,value in enumerate(values):axis.text(value+.001,i,f'{value:.5f}',va='center',fontsize=8)
fig.suptitle('Continuation controls: one scene, one adaptation seed')
for extension in ['png','pdf']:fig.savefig(run/('continuation_controls.'+extension),dpi=180)
