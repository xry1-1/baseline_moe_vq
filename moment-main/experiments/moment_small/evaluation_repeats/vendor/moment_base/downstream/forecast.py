"""All-channel native forecast LP, bounded CPU-to-device channel streaming."""
import math
import hashlib
import json
import os
from pathlib import Path
import re
import uuid
from functools import partial

import numpy as np
import torch

from moment_base.common import fingerprint, safe_relative
from moment_base.model import build_native, transfer_backbone, configure_linear_probe
from moment_base.recovery.checkpoints import load_checkpoint, run_lock
from moment_base.downstream.artifacts import verified_fit, verified_test, commit_test, load_final
from moment_base.downstream.neural import fit_head, load_fitted_head


def settings(kind,dataset_id,horizon,*,seed=13):
    short=kind=='short_forecast'
    if kind not in {'long_forecast','short_forecast'}:raise ValueError('Forecast task kind')
    horizons=([6,8,18] if short else [24,36,48,60] if dataset_id in {'national_illness','ILI'} else [96,192,336,720])
    if horizon not in horizons:raise ValueError('Unsupported forecast horizon')
    return dict(epochs=5 if short or dataset_id not in {'national_illness','ILI'} else 10,
                logical_batch=16,chunk_size=64,learning_rate=.002 if short else .0001,
                minimum_learning_rate=.00001,weight_decay=0.,metric='smape' if short else 'mse',
                seed=seed,precision='float32',clip=None,loss='smape' if short else 'mse',
                loss_provenance='official short linear_probing_short_horizon.yaml: loss_type smape' if short else 'long forecast MSE',
                minimum_lr_provenance='implementation_choice: cosine terminal 1e-5')


def validate_head(model,config,horizon):
    linear=model.head.linear
    if (tuple(linear.weight.shape)!=(horizon,64*config['d_model'])
            or tuple(linear.bias.shape)!=(horizon,)
            or sum(p.numel() for p in model.head.parameters())!=(64*config['d_model']+1)*horizon):
        raise ValueError('Forecast head must retain all 64 native patch features')


def _chunks(examples,chunk_size,device):
    if not 1<=chunk_size<=64:raise ValueError('Channel chunk must be 1..64')
    pairs=[]
    for i,row in enumerate(examples):
        x,y,valid=row['x'],row['y'],row['x_valid']
        if (not isinstance(x,np.ndarray) or x.shape!=(len(row['channel_ids']),512)
                or valid.shape!=x.shape or y.shape!=row['y_valid'].shape
                or y.shape[0]!=x.shape[0]):raise ValueError('CPU cached forecast geometry')
        for channel in range(len(x)):
            pairs.append((i,channel))
            if len(pairs)==chunk_size:
                yield _pack(examples,pairs,device);pairs=[]
    if pairs:yield _pack(examples,pairs,device)


def _pack(examples,pairs,device):
    # np.stack happens only after the CPU pair slice is bounded.
    x=np.stack([examples[i]['x'][c] for i,c in pairs])
    mask=np.stack([examples[i]['x_valid'][c] for i,c in pairs])
    y=np.stack([examples[i]['y'][c] for i,c in pairs])
    valid=np.stack([examples[i]['y_valid'][c] for i,c in pairs])
    if not np.isfinite(x).all():raise ValueError('Nonfinite cached history')
    if not mask.reshape(len(mask),64,8).all(-1).any(-1).all():
        raise ValueError('Forecast sequence lacks a fully observed native patch')
    if not np.isfinite(y[valid]).all():raise ValueError('Nonfinite observed target')
    return (pairs,torch.from_numpy(x[:,None,:]).to(device),torch.from_numpy(mask).to(device),
            torch.from_numpy(y).to(device),torch.from_numpy(valid).to(device))


def _forward(model,x,mask,h):
    pred=model.forecast(x_enc=x,input_mask=mask).forecast.float()
    if pred.shape!=(len(x),1,h):raise ValueError('Native forecast output geometry')
    if not torch.isfinite(pred).all():raise ValueError('Nonfinite forecast prediction')
    return pred[:,0,:]


def update(model,optimizer,examples,*,chunk_size=64,loss='mse',clip=None):
    count=sum(int(row['y_valid'].sum()) for row in examples)
    optimizer.zero_grad(set_to_none=True)
    if not count:return dict(count=0,loss_sum=0.,updated=False)
    model.train(True);device=next(model.parameters()).device;total=0.
    for _,x,mask,y,valid in _chunks(examples,chunk_size,device):
        pred=_forward(model,x,mask,y.shape[-1]);p=pred[valid];t=y[valid]
        if not len(t):continue
        if loss=='mse':values=(p-t).square()
        elif loss=='smape':
            denom=p.abs()+t.abs()
            safe_denom=torch.where(denom>0,denom,torch.ones_like(denom))
            values=200*(p-t).abs()/safe_denom
        else:raise ValueError('Unknown fit loss')
        value=values.sum();(value/count).backward();total+=float(value.detach())
    if clip is not None:torch.nn.utils.clip_grad_norm_(model.head.parameters(),clip,error_if_nonfinite=True)
    for p in model.head.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():raise ValueError('Nonfinite head gradient')
    optimizer.step()
    return dict(count=count,loss_sum=total,updated=True)


def evaluate(model,dataset,*,chunk_size=64,sink=None,metric='mse',logical_batch=16):
    model.eval();device=next(model.parameters()).device;sse=absolute=smape=0.;count=0
    for start in range(0,len(dataset),logical_batch):
        examples=[dataset[i] for i in range(start,min(start+logical_batch,len(dataset)))]
        with torch.no_grad():
            for pairs,x,mask,y,valid in _chunks(examples,chunk_size,device):
                pred=_forward(model,x,mask,y.shape[-1]);p=pred[valid].double();t=y[valid].double()
                delta=(p-t).abs();sse+=float(delta.square().sum());absolute+=float(delta.sum())
                denom=p.abs()+t.abs();smape+=float(torch.where(denom>0,200*delta/denom.clamp_min(1e-300),0).sum())
                count+=len(t)
                if sink is not None:sink([(start+i,c) for i,c in pairs],pred.cpu().numpy())
    return dict(count=count,squared_sum=sse,absolute_sum=absolute,smape_sum=smape,
                mse=sse/count if count else None,mae=absolute/count if count else None,
                smape=smape/count if count else None)


def _coverage_record(row,c):
    return [row['sample_id'],row['source_id'],row['case_id'],row['target_start'],
            row['channel_ids'][c],int(row['y_valid'][c].sum())]


def _digest_update(digest,record):
    digest.update(json.dumps(record,ensure_ascii=True,separators=(',',':')).encode('ascii')+b'\n')


def coverage(dataset,scaler_identity):
    """Bounded scan of fixed cache order, including zero-valid-target pairs."""
    digest=hashlib.sha256();pairs=elements=0
    for i in range(len(dataset)):
        row=dataset[i]
        if row['scaler_identity']!=scaler_identity:raise ValueError('Cache scaler binding mismatch')
        for c in range(len(row['channel_ids'])):
            rec=_coverage_record(row,c);_digest_update(digest,rec);pairs+=1;elements+=rec[-1]
    return dict(samples=len(dataset),pairs=pairs,elements=elements,order_sha256=digest.hexdigest())


def _job_dir(context,job_id):
    if not isinstance(job_id,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}',job_id):
        raise ValueError('Unsafe job ID')
    return safe_relative(Path(context['jobs_root']),job_id)


def _datasets(job,cache):
    short=job['kind']=='short_forecast';view='short_forecast' if short else 'forecast'
    group=cache.group(job['group_id'])
    if group['dataset_id']!=job['dataset_id']:raise ValueError('Canonical dataset/group mismatch')
    cfg=settings(job['kind'],job['dataset_id'],job['horizon'])
    if short:
        matches=re.fullmatch(r'(m[34])_(yearly|quarterly|monthly)_dataset',job['dataset_id'])
        if not matches or job['horizon']!={'yearly':6,'quarterly':8,'monthly':18}[matches[2]]:
            raise ValueError('Only M3/M4 annual/quarterly/monthly transfer is defined')
    target_only=short and job['dataset_id'].startswith('m3_')
    splits=('test',) if target_only else ('train','val','test')
    datasets={split:cache.dataset(view,split,job['group_id'],job['horizon']) for split in splits}
    if any(not len(ds) for ds in datasets.values()):raise ValueError('Empty required forecast split')
    scaler=group['scalers'][view]['identity']
    summaries={s:coverage(ds,scaler) for s,ds in datasets.items()}
    return cfg,datasets,scaler,summaries


def _make_binding(job,context,payload,cfg,datasets,scaler,summaries):
    short=job['kind']=='short_forecast'
    protocol=dict(name='M4-sMAPE' if short else 'all-element-MSE-MAE',
                  units='raw' if short else 'train_standardized',
                  zero_zero='contribution_zero',missing='observed target elements only; all pairs retained',
                  source='M4 source60 split90/10, target unseen40' if short else 'TRAIN scaler; all-channel user override of paper F1.1',
                  comparability='available-public-data extension; M4 holdout does not substitute FRED' if short else 'all-channel extension',
                  loss=cfg['loss'],loss_provenance=cfg['loss_provenance'],
                  minimum_lr_provenance=cfg['minimum_lr_provenance'])
    return dict(run_identity=payload['run_identity'],checkpoint_sha256=payload['_recovery']['checkpoint_sha256'],
                job_id=job['job_id'],kind=job['kind'],dataset_id=job['dataset_id'],group_id=job['group_id'],horizon=job['horizon'],
                model_config_sha256=fingerprint(context['model_config']),cache_identity=context['cache'].identity,
                view_identity={s:ds.identity for s,ds in datasets.items()},
                case_order_identity=summaries,scaler_identity=scaler,logical_batch=16,
                execution_profile=dict(device=str(context['device']),precision='float32',channel_chunk=64,
                                       nested_workers=0,torch_version=str(torch.__version__),numpy_version=str(np.__version__)),
                head_shape=[job['horizon'],64*context['model_config']['d_model']],metric_protocol=protocol,config=cfg)


def run_job(job,context,stage='all'):
    """Forecast adapter; exact public dictionary contract is in task-6-report.md.

    M3 jobs carry source_job_id/source_group_id/source_dataset_id and can only
    consume that already-committed M4 fit. Missing fit is an explicit status.
    """
    if stage not in {'all','test-only'}:raise ValueError('Unknown job stage')
    payload=load_final(context,loader=load_checkpoint)
    cfg,datasets,scaler,summaries=_datasets(job,context['cache'])
    cfg['seed']=context.get('evaluation_seed',13)
    binding=_make_binding(job,context,payload,cfg,datasets,scaler,summaries)
    root=_job_dir(context,job['job_id']);fit_dir=root;fit_binding=binding
    target_only=job['kind']=='short_forecast' and job['dataset_id'].startswith('m3_')
    if target_only:
        source=dict(job_id=job['source_job_id'],group_id=job['source_group_id'],
                    dataset_id=job['source_dataset_id'],kind='short_forecast',horizon=job['horizon'])
        if source['dataset_id']!='m4_'+job['dataset_id'][3:]:raise ValueError('Transfer source frequency mismatch')
        if source['job_id']==job['job_id']:raise ValueError('Source/target job identity collision')
        scfg,sdata,sscaler,ssummaries=_datasets(source,context['cache'])
        fit_binding=_make_binding(source,context,payload,scfg,sdata,sscaler,ssummaries)
        fit_dir=_job_dir(context,source['job_id'])
        binding.update(source_job_id=source['job_id'],source_fit_binding_sha256=fingerprint(fit_binding))
    with run_lock(root):
        fit=verified_fit(fit_dir,fit_binding)
        if fit is None and (stage=='test-only' or target_only):
            return dict(status='missing-fit',job_id=job['job_id'],source_job_id=job.get('source_job_id',job['job_id']))
        test=verified_test(root,binding,fit_dir=fit_dir,fit_binding=fit_binding)
        if test is not None:return dict(status='complete',job_id=job['job_id'],fit=fit,test=test,reused=True)
        if (root/'test.json').exists():raise ValueError('Existing TEST commit corrupt or mismatched')
        torch.manual_seed(cfg['seed'])
        model=build_native(Path(context['repo']),context['model_config'],'forecast',horizon=job['horizon'])
        provenance=getattr(model,'moment_base_provenance',None)
        if provenance is not None:
            trained=payload['settings']['model']
            if any(provenance[k]!=trained[k] for k in ('source_sha256','model_config_sha256')):
                raise ValueError('Native/config differs from final pretraining binding')
        validate_head(model,context['model_config'],job['horizon'])
        transfer_backbone(model,payload['model_state_dict']);model.to(context['device']);configure_linear_probe(model)
        if fit is None:
            fit=fit_head(model,datasets['train'],datasets['val'],root,binding,cfg,
                         partial(update,chunk_size=cfg['chunk_size'],loss=cfg['loss'],clip=cfg['clip']),
                         partial(evaluate,chunk_size=cfg['chunk_size'],metric=cfg['metric']))
        else:load_fitted_head(model,fit_dir,fit_binding)
        target=datasets['test'];expected_coverage=summaries['test'];h=job['horizon']
        name=f'predictions-{uuid.uuid4().hex}.f32';path=safe_relative(root,name)
        # Unique incomplete files are ignored after interruption; restart TEST
        # from zero, without reusing partial metrics or predictions.
        with path.open('xb') as file:file.truncate(expected_coverage['pairs']*h*4)
        output=np.memmap(path,mode='r+',dtype=np.float32,shape=(expected_coverage['pairs'],h))
        digest=hashlib.sha256();actual_elements=actual_pairs=0;last_i=-1;last_row=None
        expected_pair=(0,0)
        def sink(pairs,predictions):
            nonlocal actual_elements,actual_pairs,last_i,last_row,expected_pair
            for pair,prediction in zip(pairs,predictions):
                if pair!=expected_pair:raise ValueError('Prediction pair ordering/duplication mismatch')
                i,c=pair
                if i!=last_i:last_row=target[i];last_i=i
                record=_coverage_record(last_row,c);_digest_update(digest,record)
                actual_elements+=record[-1];output[actual_pairs]=prediction;actual_pairs+=1
                expected_pair=(i,c+1) if c+1<len(last_row['channel_ids']) else (i+1,0)
        try:
            metrics=evaluate(model,target,chunk_size=64,sink=sink,metric=cfg['metric'])
            output.flush()
        finally:output._mmap.close()
        with path.open('r+b') as file:os.fsync(file.fileno())
        actual=dict(samples=last_i+1,pairs=actual_pairs,elements=actual_elements,order_sha256=digest.hexdigest())
        if metrics['count']!=actual_elements:raise ValueError('Metric/coverage element mismatch')
        test=commit_test(root,binding,dict(files={'predictions':name},fit_commit_sha256=fit['commit_sha256'],
                         expected_coverage=expected_coverage,actual_coverage=actual,
                         expected_elements=expected_coverage['elements'],actual_elements=actual_elements,
                         prediction_shape=[actual_pairs,h],prediction_dtype='float32',metrics=metrics,
                         truth='reconstruct fixed cache TEST view in sample/channel order'),
                         fit_dir=fit_dir,fit_binding=fit_binding)
        return dict(status='complete',job_id=job['job_id'],fit=fit,test=test,reused=False)
