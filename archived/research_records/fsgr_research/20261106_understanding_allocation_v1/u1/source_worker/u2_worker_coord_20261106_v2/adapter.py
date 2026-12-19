"""Isolated candidate adapter. No GPU readiness implied; never auto-install."""
import types
import torch
from route_reference import capture, apply

class RoutedAdapter:
    def __init__(self, trainer, route, after_location):
        if route not in ('F','R','S'): raise ValueError('unsupported route')
        self.trainer=trainer; self.model=trainer.pipeline.model; self.route=route
        self.after_location=after_location; self.pending=None; self.installed=False
        self.callback=None; self.original_loss=None; self.original_callback=None
        self._u2_feature_probe=None

    def install(self):
        if self.installed: raise RuntimeError('already installed')
        t=self.trainer; m=self.model
        accumulation=t.gradient_accumulation_steps
        groups=getattr(getattr(t,'optimizers',None),'parameters',None)
        if not isinstance(groups,dict) or not groups:raise RuntimeError('optimizer group inventory required')
        default_factory=getattr(accumulation,'default_factory',None)
        default=default_factory() if callable(default_factory) else None
        if any(accumulation.get(group,default)!=1 for group in groups):
            raise RuntimeError('only single-step accumulation supported')
        if not getattr(m.strategy,'absgrad',False): raise RuntimeError('requires native absgrad')
        key=getattr(m.strategy,'key_for_gradient',None)
        if key != 'means2d': raise RuntimeError('unsupported strategy gradient key')
        if not bool(m.config.enable_perceptual_loss) or not m.config.beta > 0:
            raise RuntimeError('live positive-beta feature graph required')
        candidates=[]
        for cb in t.callbacks:
            f=cb.func
            if getattr(f,'__self__',None) is m and getattr(f,'__func__',None) is getattr(m.step_post_backward,'__func__',None):
                candidates.append(cb)
        if len(candidates) != 1: raise RuntimeError('expected exactly one native ADC callback')
        cb=candidates[0]
        if cb.where_to_run != [self.after_location] or cb.args or cb.kwargs or cb.iters is not None or cb.update_every_num_iters not in (None,1):
            raise RuntimeError('unexpected ADC callback schedule or arguments')
        original_loss=m.get_loss_dict; original_callback=cb.func
        def loss_wrapper(_model, outputs, batch, metrics_dict=None):
            if self.pending is not None: raise RuntimeError('unconsumed or duplicate route capture')
            losses=original_loss(outputs,batch,metrics_dict)
            if 'main_loss' not in losses or 'perceptual_vggt' not in losses: raise RuntimeError('missing required losses')
            feature=losses['perceptual_vggt']
            if not isinstance(feature,torch.Tensor) or feature.numel()!=1 or not feature.requires_grad or not torch.isfinite(feature).all():
                raise RuntimeError('invalid live feature loss')
            applied=feature*0.0 if self.route == 'S' else feature
            if self._u2_feature_probe is not None:
                self._u2_feature_probe.observe(feature,applied,outputs.get('rgb'),getattr(_model,'_vggt',None))
            if self.route == 'S': losses['perceptual_vggt']=applied
            info=getattr(_model,'info',None)
            if not isinstance(info,dict) or key not in info: raise RuntimeError('missing ADC tensor')
            projected=info[key]; step=_model.step
            scale=float(t.grad_scaler.get_scale())
            captured=capture(losses['main_loss'],projected,scale,absgrad=True)
            self.pending=(step,scale,projected,captured)
            return losses
        def adc_wrapper(step):
            if self.pending is None: raise RuntimeError('missing or already consumed route capture')
            captured_step,scale,projected,captured=self.pending
            if captured_step != step or m.step != step or m.info.get(key) is not projected:
                raise RuntimeError('stale projected tensor or step')
            if float(t.grad_scaler.get_scale()) != scale:
                raise RuntimeError('scaler changed after backward: route is not valid')
            apply(captured,projected,self.route,absgrad=True)
            self.pending=None
            return original_callback(step=step)
        self.original_loss=original_loss; self.original_callback=original_callback; self.callback=cb
        m.get_loss_dict=types.MethodType(loss_wrapper,m); cb.func=adc_wrapper
        self.installed=True
        return self
