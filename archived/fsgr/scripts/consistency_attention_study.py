"""Conditional fallback: native RGB training plus full/dropout consistency."""
import argparse
import copy
from pathlib import Path

import attention_followup as follow
from run_global_attention_ablation import read,write
from submit_global_attention_ablation import checked

ARMS={
    'rdr_zero':dict(weighted=False,density=0.,beta=0.,native=False,map_kind='attention',rdr_weight=0.),
    'rdr_zero_repeat':dict(weighted=False,density=0.,beta=0.,native=False,map_kind='attention',rdr_weight=0.),
    'rdr_only':dict(weighted=False,density=0.,beta=0.,native=False,map_kind='attention',rdr_weight=.1),
    'rdr_attention_zero':dict(weighted=False,density=.25,beta=0.,native=False,map_kind='attention',rdr_weight=0.,priority_mode='attention_error'),
    'rdr_attention':dict(weighted=False,density=.25,beta=0.,native=False,map_kind='attention',rdr_weight=.1,priority_mode='attention_error'),
}


def run(path,phase,index):
    import torch
    import nerfstudio.models.splatfacto as native
    from fsgr.model import FsgrModel
    from fsgr.research.gaussian_dropout import mask_opacities,scheduled_probability
    from fsgr.research.render_consistency import render_consistency
    plan,_=checked(path);task=plan['canary_tasks' if phase=='canary' else 'tasks'][index];knobs=ARMS[task['arm']]
    output=Path(task['case'])/(('canary_' if phase=='canary' else '')+task['arm'])
    original_outputs,original_render,original_loss=native.SplatfactoModel.get_outputs,native.rasterization,FsgrModel.get_loss_dict
    active={};events=dict(primary_render_unmasked=True,native_gt_objective_preserved=True,
        auxiliary_renders=0,consistency_losses=0,full_probability_seen=False,samples=[],
        sampler_rng_preserved=True,primary_adc_info_restored=True,evaluation_with_all_primitives=True,
        coupled_gradients=True,feature_loss_enabled=False,reporting_test_scored=False)

    def rasterize(*args,**kwargs):
        if active.get('auxiliary'):
            model=active['model'];probability=scheduled_probability(model.step)
            if kwargs.get('packed') is not False or len(kwargs['opacities'])!=model.num_points:
                raise RuntimeError('Auxiliary render changed native primitive indexing')
            kwargs['opacities'],keep=mask_opacities(kwargs['opacities'],probability=probability,
                seed=task['seed'],step=model.step,training=True)
            if keep is None:raise RuntimeError('Active consistency render did not apply dropout')
            events['auxiliary_renders']+=1;events['full_probability_seen']|=probability==.1
        return original_render(*args,**kwargs)

    def outputs(self,camera):
        primary=original_outputs(self,camera)
        if not self.training or not knobs['rdr_weight'] or scheduled_probability(self.step)==0:
            return primary
        info=self.info;state=self.strategy_state
        # Native pre-backward only retains the new projection gradient. Neither
        # accumulation nor density control is executed in this second forward.
        state_ids={k:id(v) for k,v in state.items()}
        cpu=torch.get_rng_state().clone();gpu=torch.cuda.get_rng_state().clone()
        missing=object();previous=self.__dict__.get('_get_background_color',missing)
        self._get_background_color=lambda:primary['background']
        active.update(model=self,auxiliary=True)
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                auxiliary=original_outputs(self,copy.deepcopy(camera))
            if auxiliary['rgb'].shape!=primary['rgb'].shape or not torch.equal(auxiliary['background'],primary['background']):
                raise RuntimeError('Consistency renders have different image coordinates/backgrounds')
        finally:
            self.info=info;active.clear()
            if previous is missing:del self._get_background_color
            else:self._get_background_color=previous
        if self.info is not info or state_ids!={k:id(v) for k,v in self.strategy_state.items()}:
            raise RuntimeError('Auxiliary forward replaced native ADC state')
        if not torch.equal(cpu,torch.get_rng_state()) or not torch.equal(gpu,torch.cuda.get_rng_state()):
            raise RuntimeError('Auxiliary render changed native sampler RNG')
        primary['rdr_rgb']=auxiliary['rgb']
        return primary

    def losses(self,outputs,batch,metrics_dict=None):
        result=original_loss(self,outputs,batch,metrics_dict)
        if 'rdr_rgb' not in outputs:return result
        full,aux=outputs['rgb'],outputs['rdr_rgb']
        if 'mask' in batch:
            mask=self._downscale_if_required(batch['mask']).to(full)
            full=full*mask;aux=aux*mask
        penalty=render_consistency(full,aux,self.ssim,ssim_weight=self.config.ssim_lambda)
        if not torch.isfinite(penalty):raise FloatingPointError('Nonfinite consistency loss')
        result['render_consistency']=knobs['rdr_weight']*penalty
        events['consistency_losses']+=1
        if self.step in [1001,1500,2000,29999]:
            sample=dict(step=self.step,raw=float(penalty.detach()),weighted=float(result['render_consistency'].detach()))
            if self.step==2000:
                grad=torch.autograd.grad(result['render_consistency'],(outputs['rgb'],outputs['rdr_rgb']),retain_graph=True)
                if any(not torch.isfinite(g).all() or not g.norm()>0 for g in grad):
                    raise RuntimeError('Consistency must differentiate through both render branches')
                if self.info['means2d'].grad is not None:raise RuntimeError('RGB-only diagnostic contaminated native ADC projection')
                sample['rgb_gradient_norms']=[float(g.norm()) for g in grad]
                sample['both_branches_finite_nonzero']=True
            events['samples'].append(sample)
        return result

    native.SplatfactoModel.get_outputs,native.rasterization,FsgrModel.get_loss_dict=outputs,rasterize,losses
    follow.ARMS=ARMS
    try:
        follow.run(path,phase,index)
        if knobs['rdr_weight']:
            expected=(2201 if phase=='canary' else 30000)-1001
            if events['auxiliary_renders']!=expected or events['consistency_losses']!=expected or not events['full_probability_seen']:
                raise RuntimeError('Consistency schedule was not fully exercised')
            if not any(s.get('both_branches_finite_nonzero') for s in events['samples']):
                raise RuntimeError('Missing actual two-branch gradient audit')
        elif events['auxiliary_renders'] or events['consistency_losses']:
            raise RuntimeError('Zero-weight consistency changed the native training graph')
    finally:
        write(output/'CONSISTENCY_AUDIT.json',events)
        native.SplatfactoModel.get_outputs,native.rasterization,FsgrModel.get_loss_dict=original_outputs,original_render,original_loss


def verify(path):
    plan,_=checked(path)
    for t in plan['canary_tasks']:
        audit=read(Path(t['case'])/('canary_'+t['arm'])/'CONSISTENCY_AUDIT.json')
        if ARMS[t['arm']]['rdr_weight']:
            if audit['auxiliary_renders']!=1200 or not audit['full_probability_seen']:
                raise RuntimeError('Incomplete consistency correctness canary')
        elif audit['auxiliary_renders']:raise RuntimeError('Zero-weight control rendered auxiliary views')
    follow.verify(path)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',action='store_true');p.add_argument('--submit',action='store_true')
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--stage',type=Path,default=Path('/scratch/qzf7nj/wriva/fsgr_research/20261029_t02_render_consistency_v1'))
    p.add_argument('--plan',type=Path);p.add_argument('--phase',choices=['canary','full','verify','collect']);p.add_argument('--task',type=int)
    args=p.parse_args()
    if args.prepare:
        repo=args.repo.resolve();extras={}
        for name in ['gaussian_dropout.py','render_consistency.py']:extras['python/fsgr/research/'+name]=repo/'fsgr/fsgr/research'/name
        for name in ['submit_global_attention_ablation.py','run_global_attention_ablation.py']:extras['scripts/'+name]=repo/'fsgr/scripts'/name
        args.plan=follow.prepare(repo,args.stage,arm_table=ARMS,entry_script=Path(__file__),extra_sources=extras,
            study_metadata=dict(phase='full_dropout_render_consistency',canary_steps=2201,arms_count=5,full_runs=15,
                original_model_source_changed=False,consistency_weight=.1,dropout_probability=.1,
                primary_questions=['Does full/dropout agreement improve on the preserved native GT objective?',
                    'Does aligned attention add value over consistency alone?'],
                scientific_release='Conditional fallback only if complete original dropout interaction/attribution fails the prespecified validation screen',
                reference_controls=['native','disabled','attention_error_adc'],validation_selected_experiment=True,
                uniform_control='Not an arm; exact zero-weight bypass and independent repeat used',template_control='Not an arm',
                reproduction_claim=False))
    if args.submit:follow.submit(args.plan)
    elif args.phase in {'canary','full'}:run(args.plan,args.phase,args.task)
    elif args.phase=='verify':verify(args.plan)
    elif args.phase=='collect':follow.collect(args.plan)
