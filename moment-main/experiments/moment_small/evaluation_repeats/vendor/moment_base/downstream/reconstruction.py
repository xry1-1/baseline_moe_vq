"""Native pretrained reconstruction, all-observed anomaly and masked imputation."""
from collections import Counter
from dataclasses import asdict, is_dataclass
import hashlib
import importlib.util
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import re
import sys
import uuid
import warnings
import numpy as np
import torch
from moment_base.common import fingerprint, sha256_file, safe_relative
from moment_base.pretraining.engine import make_visible_mask, MASK_POLICY
from moment_base.model import build_native, strict_load, configure_linear_probe
from moment_base.recovery.checkpoints import load_checkpoint, run_lock
from moment_base.downstream.artifacts import load_final, verified_fit, verified_test, commit_fit, commit_test
from moment_base.downstream.neural import fit_head, load_fitted_head, save_tensor

METRIC_SHA='1c50c56c19944aead21fdddef67f9bff68fad3728310a7d38f9368224a66673c'
MASK_RATES=(.125,.25,.375,.5)
IMPUTATION_DATASETS=frozenset({'ETTh1','ETTh2','ETTm1','ETTm2','electricity','weather'})


class MaskedDataset:
    """Fixed VAL/TEST uses local CPU RNG; TRAIN masks are drawn at logical update."""
    def __init__(self,dataset,rate,*,training=False,seed=13):
        if rate is not None and rate not in MASK_RATES:raise ValueError('Unsupported imputation rate')
        self.dataset,self.rate,self.training,self.seed=dataset,rate,training,seed
        self.identity=fingerprint(dict(base=getattr(dataset,'identity','fixture'),rate=rate,training=training,
                                       seed=seed,mask_policy=MASK_POLICY))
    def __len__(self):return len(self.dataset)
    def __getitem__(self,i):
        row=dict(self.dataset[i]);valid=np.asarray(row['x_valid'],dtype=bool)
        if self.training and self.rate is not None:
            row['mask_rate']=self.rate;return row
        if self.rate is None:visible=valid.copy()
        else:
            visible=np.empty_like(valid)
            for c,channel in enumerate(row['channel_ids']):
                identity=dict(seed=self.seed,sample_id=row['sample_id'],channel=channel,rate=self.rate,policy=MASK_POLICY)
                local_seed=int(fingerprint(identity)[:16],16)%(2**63)
                generator=torch.Generator(device='cpu').manual_seed(local_seed)
                visible[c]=make_visible_mask(torch.from_numpy(valid[c:c+1]),self.rate,generator=generator)[0].numpy()
        row['observed_mask']=visible
        row['score_mask']=valid if self.rate is None else valid&~visible
        return row


def _prepare(examples):
    rows=[dict(row) for row in examples]
    if any('mask_rate' in r for r in rows):
        rates={r.get('mask_rate') for r in rows}
        if len(rates)!=1 or None in rates:raise ValueError('Mixed logical mask rates')
        valid=np.concatenate([r['x_valid'] for r in rows])
        visible=make_visible_mask(torch.from_numpy(valid),rates.pop()).numpy();start=0
        for row in rows:
            n=len(row['x']);row['observed_mask']=visible[start:start+n]
            row['score_mask']=row['x_valid']&~row['observed_mask'];start+=n
    return rows


def _chunks(examples,chunk_size,device):
    if not 1<=chunk_size<=64:raise ValueError('Channel chunk must be 1..64')
    pairs=[]
    for i,row in enumerate(examples):
        if row['x'].shape!=(len(row['channel_ids']),512):raise ValueError('Reconstruction input geometry')
        for c in range(len(row['x'])):
            pairs.append((i,c))
            if len(pairs)==chunk_size:yield _pack(examples,pairs,device);pairs=[]
    if pairs:yield _pack(examples,pairs,device)


def _pack(rows,pairs,device):
    x=np.stack([r['x'][c] for i,c in pairs for r in [rows[i]]])
    valid=np.stack([rows[i]['x_valid'][c] for i,c in pairs])
    visible=np.stack([rows[i]['observed_mask'][c] for i,c in pairs])
    score=np.stack([rows[i]['score_mask'][c] for i,c in pairs])
    if not np.isfinite(x[valid]).all() or (score&~valid).any() or (visible&~valid).any():
        raise ValueError('Invalid reconstruction input/mask')
    if ((score.any(-1))&(~visible.any(-1))).any():raise ValueError('Targets have no visible observed point')
    # Inactive all-invalid rows do not enter RevIN. Their output is absent, never scored.
    active=visible.any(-1);x=np.where(valid,x,0)
    return (pairs,active,torch.from_numpy(x[active,None]).to(device),
            torch.from_numpy(valid[active]).to(device),torch.from_numpy(visible[active]).to(device),
            torch.from_numpy(score[active]).to(device))


def _forward(model,x,valid,visible):
    pred=model.reconstruct(x_enc=x,input_mask=valid,mask=visible).reconstruction.float()
    if pred.shape!=x.shape or not torch.isfinite(pred).all():raise ValueError('Invalid native reconstruction')
    return pred[:,0]


def update(model,optimizer,examples,*,chunk_size=64):
    examples=_prepare(examples);count=sum(int(r['score_mask'].sum()) for r in examples)
    optimizer.zero_grad(set_to_none=True)
    if not count:return dict(updated=False,count=0,loss_sum=0.)
    model.train(True);device=next(model.parameters()).device;total=0.
    for _,active,x,valid,visible,score in _chunks(examples,chunk_size,device):
        if not len(x) or not score.any():continue
        pred=_forward(model,x,valid,visible);value=(pred[score]-x[:,0][score]).square().sum()
        (value/count).backward();total+=float(value.detach())
    for parameter in model.head.parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():raise ValueError('Nonfinite head gradient')
    optimizer.step();return dict(updated=True,count=count,loss_sum=total)


def evaluate(model,dataset,*,chunk_size=64,sink=None,logical_batch=16):
    model.eval();device=next(model.parameters()).device;count=0;sse=absolute=0.
    for start in range(0,len(dataset),logical_batch):
        examples=[dataset[i] for i in range(start,min(start+logical_batch,len(dataset)))]
        if any('observed_mask' not in r for r in examples):raise ValueError('Evaluation requires fixed mask')
        with torch.no_grad():
            for pairs,active,x,valid,visible,score in _chunks(examples,chunk_size,device):
                # NaN is an explicit nonprediction for all-invalid rows, excluded from scoring.
                predictions=np.full((len(pairs),512),np.nan,np.float32)
                if len(x):
                    pred=_forward(model,x,valid,visible);delta=(pred[score].double()-x[:,0][score].double()).abs()
                    sse+=float(delta.square().sum());absolute+=float(delta.sum());count+=int(score.sum())
                    predictions[active]=pred.cpu().numpy()
                if sink is not None:sink([(start+i,c) for i,c in pairs],predictions)
    return dict(count=count,squared_sum=sse,absolute_sum=absolute,mse=sse/count if count else None,
                mae=absolute/count if count else None)


def reference_metrics(research_repo,scores,labels):
    """Execute exact original file; retain finite fields and diagnose undefined ones."""
    path=Path(research_repo)/'moment/utils/anomaly_detection_metrics.py'
    if sha256_file(path)!=METRIC_SHA:raise ValueError('Pinned anomaly metric checksum mismatch')
    scores=np.asarray(scores);labels=np.asarray(labels)
    if (scores.ndim!=1 or labels.shape!=scores.shape or not len(scores)
            or scores.dtype.kind not in 'fiu' or not np.isfinite(scores).all()
            or not np.isin(labels,[0,1]).all()):raise ValueError('Anomaly metric input preconditions')
    name='_moment_base_pinned_anomaly_'+METRIC_SHA
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
        sys.modules[name]=module
        try:spec.loader.exec_module(module)
        except BaseException:sys.modules.pop(name,None);raise
    module=sys.modules[name]
    if (inspect.signature(module.get_anomaly_detection_metrics).parameters['n_splits'].default!=100
            or inspect.signature(module.generate_curve).parameters['version'].default!='opt'
            or inspect.signature(module.generate_curve).parameters['thre'].default!=250):
        raise ValueError('Pinned metric API defaults incompatible')
    counts=Counter()
    # Count repeated diagnostics immediately, without retaining every warning
    # object (the uncapped reference can emit thousands). catch_warnings restores
    # the scoped handler and filter even when the reference raises.
    with warnings.catch_warnings():
        warnings.simplefilter('always')
        def count_warning(message,category,filename,lineno,file=None,line=None):
            counts[(category.__name__,str(message),lineno)]+=1
        warnings.showwarning=count_warning
        result=module.get_anomaly_detection_metrics(scores,labels,n_splits=100)
    if not is_dataclass(result):raise ValueError('Metric result must be reference dataclass')
    raw=asdict(result);keys={'adjbestf1','raucroc','raucpr','vusroc','vuspr','keoghscore'}
    if set(raw)!=keys:raise ValueError('Reference metric fields differ')
    metrics={};statuses={};positive=int(np.count_nonzero(labels));negative=len(labels)-positive
    for key,value in raw.items():
        if value is None:
            if key!='keoghscore':raise ValueError('Unexpected missing reference metric')
            metrics[key]=None;statuses[key]='not_computed_by_reference_entry'
        elif np.ndim(value)!=0:raise ValueError('Non-scalar reference result')
        elif np.isfinite(value):metrics[key]=float(value);statuses[key]='finite_reference_value'
        else:
            metrics[key]=None
            statuses[key]=('undefined_no_positive_labels; reference empty-range failures' if not positive else
                           'undefined_no_negative_labels; ROC zero denominator' if not negative and 'roc' in key else
                           'unknown_nonfinite_reference_result; nested exceptions may be swallowed')
    window=int(module.estimate_sliding_window_size(labels))
    import platform
    protocol=dict(source_path=str(path),source_sha256=METRIC_SHA,callable='get_anomaly_detection_metrics',
                  n_splits=100,version='opt',thre=250,L=window,max_window=2*window,window_cap=None,
                  score_dtype=str(scores.dtype),label_dtype=str(labels.dtype),count=len(labels),positive=positive,
                  negative=negative,numpy_error_policy=np.geterr(),python=platform.python_version(),
                  numpy=np.__version__,joblib=importlib.metadata.version('joblib'),
                  oracle='TEST labels select adjusted-best-F1 threshold and first-to-last-positive VUS window',
                  limitations='Uncapped original VUS can require large memory; returned NaNs do not prove API compatibility',
                  score_sha256=hashlib.sha256(scores.tobytes()).hexdigest(),label_sha256=hashlib.sha256(labels.tobytes()).hexdigest())
    return dict(metrics=metrics,statuses=statuses,protocol=protocol,
                warnings=[dict(category=k[0],message=k[1],line=k[2],count=n) for k,n in counts.items()])


def settings(kind,mode,rate=None,*,seed=13):
    if kind not in {'anomaly','imputation'} or mode not in {'zero-shot','linear-probe'}:raise ValueError('Reconstruction kind/mode')
    if (kind=='imputation' and rate not in MASK_RATES) or (kind=='anomaly' and rate is not None):raise ValueError('Task mask rate')
    return dict(epochs=10 if kind=='anomaly' else 5,logical_batch=16,chunk_size=64,
                learning_rate=5e-5 if kind=='anomaly' else 1e-4,minimum_learning_rate=1e-5,
                minimum_lr_provenance='implementation_choice: cosine terminal 1e-5',weight_decay=0.,
                seed=seed,metric='mse',precision='float32',mask_rate=rate,mode=mode,
                mask_policy='all_observed' if kind=='anomaly' else MASK_POLICY,
                train_mask='fresh whole-logical-group CPU Torch RNG; checkpointed by neural engine',
                eval_mask='fixed per sample/channel/rate SHA seed, local CPU Torch Generator',
                train_val_stride=1,test_stride=512,tail='keep all real points; incomplete patches visible/unscored for imputation')


def _record(row,c):
    valid=row['x_valid'][c];score=row.get('score_mask',row['x_valid'])[c]
    visible=row.get('observed_mask',row['x_valid'])[c]
    return [row['sample_id'],row['source_id'],row['case_id'],row['channel_ids'][c],
            hashlib.sha256(np.asarray(row['raw_index_ranges'],dtype='<i8').tobytes()).hexdigest(),
            hashlib.sha256(valid.tobytes()+visible.tobytes()+score.tobytes()).hexdigest(),int(score.sum())]


def _digest(digest,record):digest.update(json.dumps(record,ensure_ascii=True,separators=(',',':')).encode()+b'\n')


def coverage(dataset,scaler):
    digest=hashlib.sha256();pairs=elements=observed=partial=0
    for i in range(len(dataset)):
        row=dataset[i]
        if row['scaler_identity']!=scaler:raise ValueError('Reconstruction scaler binding mismatch')
        for c in range(len(row['channel_ids'])):
            record=_record(row,c);_digest(digest,record);pairs+=1;elements+=record[-1]
            valid=row['x_valid'][c];observed+=int(valid.sum())
            patch=valid.reshape(64,8);partial+=int(patch[~patch.all(-1)].sum())
    return dict(samples=len(dataset),pairs=pairs,elements=elements,observed_elements=observed,
                partial_observed_points=partial,order_sha256=digest.hexdigest())


def validate_head(model,config):
    if (tuple(model.head.linear.weight.shape)!=(8,config['d_model'])
            or tuple(model.head.linear.bias.shape)!=(8,)
            or sum(p.numel() for p in model.head.parameters())!=(config['d_model']+1)*8):
        raise ValueError('Native pretrained reconstruction head must be d_model -> patch8')


def run_job(job,context,stage='all'):
    if stage not in {'all','test-only'}:raise ValueError('Reconstruction stage')
    cfg=settings(job['kind'],job['mode'],job.get('mask_rate'),seed=context.get('evaluation_seed',13))
    if job['kind']=='imputation' and job['dataset_id'] not in IMPUTATION_DATASETS:raise ValueError('Imputation requires one of six declared datasets')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}',job['job_id']):raise ValueError('Unsafe job ID')
    payload=load_final(context,loader=load_checkpoint);cache=context['cache'];group=cache.group(job['group_id'])
    if group['dataset_id']!=job['dataset_id']:raise ValueError('Canonical dataset/group mismatch')
    view='reconstruction' if job['kind']=='anomaly' else 'imputation';zero=job['mode']=='zero-shot'
    splits=('test',) if zero else ('train','val','test');scaler=group['scalers'][view]['identity']
    # Keep the committed data/mask identities identical to the original run.
    # Only head initialization/dropout/order use the new evaluation seed.
    data={s:MaskedDataset(cache.dataset(view,s,job['group_id']),cfg['mask_rate'],training=s=='train',seed=13) for s in splits}
    if any(not len(ds) for ds in data.values()):raise ValueError('Empty required reconstruction split')
    summaries={s:coverage(ds,scaler) for s,ds in data.items()}
    protocol=dict(name='all-observed pointwise squared reconstruction error' if job['kind']=='anomaly' else 'hidden-valid-element MSE/MAE',
        units='prepared TRAIN-standardized',mask_policy=cfg['mask_policy'],no_test_fit=True,
        pooling='cache-declared value max / label OR bins, owned splits, original index ranges preserved',
        corrections='header detection and partial final bins/windows retained; invalid natural missing points excluded',
        tail=cfg['tail'])
    if job['kind']=='anomaly':
        metric_path=Path(context['research_repo'])/'moment/utils/anomaly_detection_metrics.py'
        if sha256_file(metric_path)!=METRIC_SHA:raise ValueError('Pinned anomaly metric checksum mismatch')
        protocol.update(source_sha256=METRIC_SHA,n_splits=100,version='opt',thre=250,window_cap=None,
                        window='TEST-label first-to-last-positive span L; max window2L; TEST-label oracle',
                        metric_score_dtype='float64',metric_label_dtype='int64')
    binding=dict(run_identity=payload['run_identity'],checkpoint_sha256=payload['_recovery']['checkpoint_sha256'],
        job_id=job['job_id'],kind=job['kind'],mode=job['mode'],mask_rate=cfg['mask_rate'],dataset_id=job['dataset_id'],group_id=job['group_id'],
        model_config_sha256=fingerprint(context['model_config']),cache_identity=cache.identity,
        view_identity={s:ds.identity for s,ds in data.items()},case_order_identity=summaries,scaler_identity=scaler,
        logical_batch=16,execution_profile=dict(device=str(context['device']),precision='float32',channel_chunk=64,
        nested_workers=0,torch_version=str(torch.__version__),numpy_version=np.__version__),
        head_shape=[8,context['model_config']['d_model']],metric_protocol=protocol,config=cfg)
    root=safe_relative(Path(context['jobs_root']),job['job_id'])
    with run_lock(root):
        fit=verified_fit(root,binding)
        if fit is None and (root/'fit.json').exists():raise ValueError('Existing fit is corrupt or mismatched')
        if fit is None and stage=='test-only' and not zero:return dict(status='missing-fit',job_id=job['job_id'])
        test=verified_test(root,binding)
        if test is not None:return dict(status='complete',job_id=job['job_id'],fit=fit,test=test,reused=True)
        if (root/'test.json').exists():raise ValueError('Existing TEST commit is corrupt or mismatched')
        model=build_native(Path(context['repo']),context['model_config'],'reconstruction')
        provenance=model.moment_base_provenance;trained=payload['settings']['model']
        if any(provenance[k]!=trained[k] for k in ('source_sha256','model_config_sha256')):
            raise ValueError('Native/config differs from final pretraining binding')
        validate_head(model,context['model_config']);strict_load(model,payload['model_state_dict']);model.to(context['device'])
        configure_linear_probe(model)
        if fit is None:
            if zero:
                name=save_tensor(root,model.head.state_dict(),'pretrained-head')
                fit=commit_fit(root,binding,dict(files={'head':name},artifact_origin='pretrained_reconstruction_head',
                    fit_performed=False,new_fit_steps=0,final_checkpoint_sha256=binding['checkpoint_sha256']))
            else:
                # Initial fit seed only; neural progress restores saved CPU/CUDA RNG afterward.
                torch.manual_seed(cfg['seed'])
                fit=fit_head(model,data['train'],data['val'],root,binding,cfg,update,evaluate)
        else:load_fitted_head(model,root,binding)
        target=data['test'];expected=summaries['test']
        if expected['elements']==0:
            return dict(status='unscorable',job_id=job['job_id'],fit=fit,reason='No hidden valid TEST targets under full-patch mask policy',coverage=expected)
        return _test(model,target,root,binding,fit,expected,job,context)


def _test(model,target,root,binding,fit,expected,job,context):
    """Fresh bounded disk writers; incomplete TEST is always restarted from zero."""
    sizes={'predictions':((expected['pairs'],512),np.float32),'score_masks':((expected['pairs'],512),np.bool_),
           'observed_masks':((expected['pairs'],512),np.bool_),
           'index_map':((expected['elements'],2),np.int64),'scores':((expected['elements'],),np.float64)}
    anomaly=job['kind']=='anomaly'
    if anomaly:sizes['labels']=((expected['elements'],),np.int64)
    files={};arrays={}
    for key,(shape,dtype) in sizes.items():
        name=f'{key}-{uuid.uuid4().hex}.npy';files[key]=name
        arrays[key]=np.lib.format.open_memmap(safe_relative(root,name),mode='w+',dtype=dtype,shape=shape)
    order_name=f'windows-{uuid.uuid4().hex}.jsonl';files['windows']=order_name
    count=pairs_seen=observed=partial=0;next_pair=(0,0);digest=hashlib.sha256();last_i=-1;last_row=None
    anomaly_identity=None;previous_end=None
    with safe_relative(root,order_name).open('x',encoding='utf-8',newline='\n') as stream:
        def sink(pairs,predictions):
            nonlocal count,pairs_seen,next_pair,last_i,last_row,observed,partial,anomaly_identity,previous_end
            for pair,pred in zip(pairs,predictions):
                if pair!=next_pair:raise ValueError('TEST pair order/duplication mismatch')
                i,c=pair
                if i!=last_i:last_row=target[i];last_i=i
                row=last_row;score=row['score_mask'][c];valid=row['x_valid'][c];n=int(score.sum())
                if not np.isfinite(pred[score]).all():raise ValueError('Nonfinite scored TEST prediction')
                ranges=np.asarray(row['raw_index_ranges']);mapping=ranges[score]
                if mapping.shape!=(n,2) or (mapping[:,0]<0).any() or (mapping[:,1]<=mapping[:,0]).any():
                    raise ValueError('Invalid original TEST index mapping')
                if anomaly:
                    identity=(row['source_id'],row['case_id'],row['channel_ids'][c])
                    if anomaly_identity is None:anomaly_identity=identity
                    if identity!=anomaly_identity or len(row['channel_ids'])!=1:raise ValueError('Anomaly job must own one chronological univariate series')
                    if n and (np.any(mapping[1:,0]<mapping[:-1,1]) or (previous_end is not None and mapping[0,0]<previous_end)):
                        raise ValueError('Anomaly TEST time overlap/reorder')
                    if n:previous_end=int(mapping[-1,1])
                    labels=np.asarray(row['anomaly_labels'])[score]
                    if not np.isin(labels,[0,1]).all():raise ValueError('Nonbinary anomaly label')
                    arrays['labels'][count:count+n]=labels
                delta=pred[score].astype(np.float64)-row['x'][c,score].astype(np.float64)
                arrays['scores'][count:count+n]=delta**2;arrays['index_map'][count:count+n]=mapping
                arrays['predictions'][pairs_seen]=pred;arrays['score_masks'][pairs_seen]=score
                arrays['observed_masks'][pairs_seen]=row['observed_mask'][c]
                rec=_record(row,c);_digest(digest,rec)
                stream.write(json.dumps(dict(pair=list(pair),identity=rec[:4],scored_start=count,scored_stop=count+n,
                    valid_points=int(valid.sum()),raw_index_ranges=ranges.tolist()),ensure_ascii=True)+'\n')
                count+=n;pairs_seen+=1;observed+=int(valid.sum());patch=valid.reshape(64,8)
                partial+=int(patch[~patch.all(-1)].sum())
                next_pair=(i,c+1) if c+1<len(row['channel_ids']) else (i+1,0)
        try:
            metrics=evaluate(model,target,sink=sink)
            for array in arrays.values():array.flush()
            stream.flush();os.fsync(stream.fileno())
        finally:
            for array in arrays.values():array._mmap.close()
    for name in files.values():
        with safe_relative(root,name).open('r+b') as file:os.fsync(file.fileno())
    actual=dict(samples=last_i+1,pairs=pairs_seen,elements=count,observed_elements=observed,
                partial_observed_points=partial,order_sha256=digest.hexdigest())
    metadata=dict(files=files,fit_commit_sha256=fit['commit_sha256'],expected_coverage=expected,actual_coverage=actual,
        expected_elements=expected['elements'],actual_elements=count,metrics=metrics,
        partial_observed_visible=partial if not anomaly else 0,
        truth='bound TEST cache; score/observed masks and raw interval map saved; padded intervals[-1,-1]',
        nonprediction='NaN only for all-invalid rows; never in scored predictions',
        prediction_dtype='float32-npy',prediction_array_shape=[pairs_seen,512])
    if anomaly:
        scores=np.load(root/files['scores'],mmap_mode='r',allow_pickle=False)
        labels=np.load(root/files['labels'],mmap_mode='r',allow_pickle=False)
        try:metadata['metric_reference']=reference_metrics(context['research_repo'],scores,labels)
        finally:scores._mmap.close();labels._mmap.close()
    test=commit_test(root,binding,metadata)
    return dict(status='complete',job_id=job['job_id'],fit=fit,test=test,reused=False)
