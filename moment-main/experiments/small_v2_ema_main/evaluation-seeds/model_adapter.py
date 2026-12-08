"""Route the trained EMA/VQ/MoE model through actual Main downstream methods.

Only method boundaries are adapted: native Main still owns normalization,
patch embedding, encoder invocation, heads and de-normalization. The unchanged
version-local training factory constructs every VQ/MoE module and state key.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import MethodType

import torch

from moment_base.common import fingerprint


HERE=Path(__file__).resolve().parent
EXP=HERE.parent
_JOB_ROUTE=ContextVar('ema_main_selected_job_route',default=None)
_MODE_TASK={'long_forecast':('forecast','forecast'),
            'classification':('embedding','classification'),
            'anomaly':('reconstruction','anomaly')}


def route_for(job,model_config):
    try:mode,task=_MODE_TASK[job['kind']]
    except KeyError as exc:raise ValueError('Unsupported selected downstream task') from exc
    banks=model_config['codebooks']
    if task=='anomaly':
        matches=[(key,spec) for key,spec in banks.items() if key=='anomaly' and spec.get('task')==task]
    else:
        matches=[(key,spec) for key,spec in banks.items()
                 if spec.get('task')==task and spec.get('group_id')==job['group_id']]
    if len(matches)!=1:
        raise ValueError(f"Expected exactly one trained {task} bank for {job.get('group_id')}")
    key,spec=matches[0]
    if type(spec.get('size')) is not int or spec['size']<1:raise ValueError('Invalid trained codebook size')
    limit=None
    if task=='forecast':
        cadence=spec.get('cadence_seconds')
        if cadence is not None and cadence<=3600:
            if type(cadence) is not int or cadence<1:raise ValueError('Invalid forecast cadence')
            limit=(512*cadence+3599)//3600
            if limit>spec['size']:
                raise ValueError('Trained forecast bank cannot represent a 512-point history')
    return dict(mode=mode,bank=key,code_limit=limit)


def current_route():return _JOB_ROUTE.get()


@contextmanager
def job_route(job,model_config):
    token=_JOB_ROUTE.set(route_for(job,model_config))
    try:yield
    finally:_JOB_ROUTE.reset(token)


@lru_cache(maxsize=1)
def _training_module():
    """Use this experiment's original model factory without a bare `model` import."""
    expected=(EXP/'compat').resolve()
    for name,module in tuple(sys.modules.items()):
        if name=='compat' or name.startswith('compat.'):
            location=getattr(module,'__file__',None)
            if location is None or not Path(location).resolve().is_relative_to(expected):
                raise ImportError(f'Refusing another experiment compatibility package: {name}: {location}')
    path=(EXP/'model.py').resolve(strict=True)
    name='_ema_main_selected_training_model'
    if name in sys.modules:
        module=sys.modules[name]
        if Path(module.__file__).resolve()!=path:raise ImportError('Training model source changed')
        return module
    sys.path.insert(0,str(EXP))
    spec=spec_from_file_location(name,path)
    module=module_from_spec(spec)
    sys.modules[name]=module
    try:spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name,None)
        raise
    return module


def native_provenance(repo,model_config):
    from moment_base.model import _verified_native
    _,provenance=_verified_native(repo)
    return dict(provenance,model_config_sha256=fingerprint(model_config))


def _inputs(x_enc,input_mask):
    if x_enc.ndim!=3 or x_enc.shape[-1]!=512:raise ValueError('Expected B x channels x 512 input')
    if input_mask is None:input_mask=torch.ones_like(x_enc[:,0,:],dtype=torch.long)
    if input_mask.shape!=(len(x_enc),512):raise ValueError('input_mask must have shape B x 512')
    return input_mask.to(x_enc.device)


@contextmanager
def bound_quantizer(model,x_enc,input_mask,visible_mask):
    """Bind one immutable bank and the exact native patch/token masks per call."""
    from momentfm.utils.masking import Masking
    route=model._downstream_route
    if route is None:raise ValueError('A verified downstream job route is required before forward')
    if model.vq_vae.training:raise RuntimeError('Downstream VQ must remain in eval mode; freeze the backbone')
    if getattr(model.vq_vae,'_collect_memory',False):
        raise RuntimeError('Do not collect/update pretraining codebook memory during downstream evaluation')
    old_visible=model._vq_visible_mask
    old_tokens=[layer._token_mask for layer in model._moe_layers]
    model.vq_vae.route([route['bank']]*len(x_enc),targets=None,code_limits=[route['code_limit']]*len(x_enc))
    model._vq_visible_mask=Masking.convert_seq_to_patch_view(
        visible_mask*input_mask,model.patch_len,model.config.patch_stride_len).bool()
    tokens=Masking.convert_seq_to_patch_view(input_mask,model.patch_len).repeat_interleave(x_enc.shape[1],dim=0).bool()
    for layer in model._moe_layers:layer.set_token_mask(tokens)
    model._last_vq_result=None
    try:yield
    finally:
        model._vq_visible_mask=old_visible
        for layer,old in zip(model._moe_layers,old_tokens):layer.set_token_mask(old)


def _require_mode(model,mode):
    route=model._downstream_route
    if route is None or route['mode']!=mode:
        raise ValueError(f'A matching {mode} downstream job route is required')


def _auxiliary(model,outputs):
    """Expose diagnostics; task adapters deliberately optimize only task loss."""
    zero=model.head.linear.weight.new_zeros(())
    outputs.moe_aux_loss=torch.stack([layer.aux_loss for layer in model._moe_layers]).mean()
    vq=model._last_vq_result
    outputs.vq_loss=vq.loss if vq is not None else zero
    outputs.vq_codebook_loss=vq.codebook_loss if vq is not None else zero
    outputs.vq_commitment_loss=vq.commitment_loss if vq is not None else zero
    outputs.vq_indices=vq.indices if vq is not None else None
    outputs.vq_perplexity=vq.perplexity if vq is not None else zero
    outputs.aux_loss=model.config.vq_loss_coef*outputs.vq_loss+model.config.moe_aux_loss_coef*outputs.moe_aux_loss
    return outputs


def _forecast(self,*,x_enc,input_mask=None,**kwargs):
    _require_mode(self,'forecast')
    valid=_inputs(x_enc,input_mask)
    with bound_quantizer(self,x_enc,valid,torch.ones_like(valid)):
        return _auxiliary(self,self._native_main.forecast(self,x_enc=x_enc,input_mask=valid,**kwargs))


def _embed(self,*,x_enc,input_mask=None,reduction='mean',**kwargs):
    _require_mode(self,'embedding')
    valid=_inputs(x_enc,input_mask)
    with bound_quantizer(self,x_enc,valid,valid):
        return _auxiliary(self,self._native_main.embed(self,x_enc=x_enc,input_mask=valid,reduction=reduction,**kwargs))


def _reconstruct(self,*,x_enc,input_mask=None,mask=None,**kwargs):
    _require_mode(self,'reconstruction')
    if 'prompt_embeds' in kwargs:raise ValueError('Selected downstream protocol does not use prompt embeddings')
    valid=_inputs(x_enc,input_mask)
    visible=torch.ones_like(valid) if mask is None else mask.to(x_enc.device)
    with bound_quantizer(self,x_enc,valid,visible):
        return _auxiliary(self,self._native_main.reconstruct(self,x_enc=x_enc,input_mask=valid,mask=visible,**kwargs))


def _reconstruction(self,*,x_enc,input_mask=None,mask=None,**kwargs):
    _require_mode(self,'reconstruction')
    valid=_inputs(x_enc,input_mask)
    visible=(self.mask_generator.generate_mask(x=x_enc,input_mask=valid).to(x_enc.device)
             if mask is None else mask.to(x_enc.device))
    with bound_quantizer(self,x_enc,valid,visible):
        # Retain the original training adapter's native call and diagnostics.
        return self._training_reconstruction(x_enc=x_enc,input_mask=valid,mask=visible,**kwargs)


def build_native(repo,model_config,mode,horizon=None):
    """Construct the exact training modules, then add thin native task wrappers."""
    from moment_base.model import _verified_native
    if mode not in {'pretrain','reconstruction','forecast','embedding'}:raise ValueError('Unsupported downstream model mode')
    if mode=='forecast' and (type(horizon) is not int or horizon<1):raise ValueError('Forecast horizon must be a positive integer')
    expected=dict(seq_len=512,patch_len=8,patch_stride_len=8,d_model=512,num_layers=6,num_heads=8,d_ff=2048,d_kv=64)
    if any(model_config.get(k)!=v for k,v in expected.items()):
        raise ValueError('EMA Main requires seq512/patch8 and Small 6 layers, 8 heads, D512, FFN2048')
    if model_config.get('moe_num_experts',8)!=8 or model_config.get('moe_top_k',2)!=2:
        raise ValueError('EMA Main MoE requires 8 experts and top-2')
    native,provenance=_verified_native(repo)
    training=_training_module()
    config_path=EXP/'configs/t5-small.json'
    t5=json.loads(config_path.read_text(encoding='utf-8'))
    if any(model_config.get(key)!=value for key,value in t5.items()):
        raise ValueError('Downstream T5 configuration differs from the unchanged training factory')
    vq=json.loads((EXP/'configs/vq_ema.json').read_text(encoding='utf-8'))
    for key in ('vq_latent_dim','vq_initial_codebook_size','vq_commitment_cost','vq_loss_coef',
                'moe_num_experts','moe_top_k','moe_aux_loss_coef'):
        if model_config.get(key)!=vq[key]:
            raise ValueError(f'Downstream VQ/MoE configuration differs from training: {key}')
    model,source=training.build_model(config_path,deepcopy(model_config['codebooks']),
                                    ema_decay=model_config['ema_decay'],project_root=repo)
    architecture={k:model_config[k] for k in ('num_layers','num_heads','d_ff','d_model')}
    if source['architecture']!=architecture or source['total_parameters']!=173842248:
        raise ValueError('Training factory returned an unexpected EMA Main architecture or parameter count')
    model._native_main=native.MOMENT
    model._training_reconstruction=model.reconstruction
    model._downstream_route=deepcopy(current_route())
    intended='reconstruction' if mode=='pretrain' else mode
    if model._downstream_route is not None and model._downstream_route['mode']!=intended:
        raise ValueError('Native task differs from the verified downstream route')
    if mode=='forecast':
        model.config.forecast_horizon=horizon
        model.head=native.MOMENT._get_head(model,'forecasting')
        if tuple(model.head.linear.weight.shape)!=(horizon,64*512):raise ValueError('Native forecast head geometry differs')
    model.task_name={'forecast':'forecasting','embedding':'embedding'}.get(mode,'reconstruction')
    model.config.task_name=model.task_name
    model.forecast=MethodType(_forecast,model)
    model.embed=MethodType(_embed,model)
    model.reconstruct=MethodType(_reconstruct,model)
    model.reconstruction=MethodType(_reconstruction,model)
    # Factories are used for preflight and frozen-backbone transfer only.
    # Head-only train mode is subsequently configured by the existing vendor.
    model.eval()
    provenance.update(model_config_sha256=fingerprint(model_config),parameter_count=sum(p.numel() for p in model.parameters()),
                      reconstruction_parameter_count=source['total_parameters'],mode=mode,
                      initialization='unchanged version-local EMA Main training factory; no Hub weights')
    model.moment_base_provenance=provenance
    return model
