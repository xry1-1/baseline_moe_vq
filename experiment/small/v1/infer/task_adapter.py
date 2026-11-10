"""Read-only source FITs and fresh, frozen inference for all downstream tasks.

Only ``evaluate_case`` accepts truth. The task forward accepts actor tensors,
removes every hidden value before normalization, and never fits a model or reads
source predictions/embedding caches. Source split identities are metadata only.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

V1 = Path(__file__).resolve().parent.parent
DOWNSTREAM = V1 / 'downstream'
for _path in (DOWNSTREAM / 'vendor', DOWNSTREAM):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from moment_base.common import _no_links, fingerprint, safe_relative


class MissingFitError(FileNotFoundError):
    """An inference invocation cannot create the missing source artifact."""


def _json(path):
    value = json.loads(_no_links(Path(path)).read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Expected source JSON object: ' + str(path))
    fingerprint(value)
    return value


def source_context(v1, checkpoint, cache, source_downstream, device, small_config=None):
    """Verify the final checkpoint and existing plan/owner without any writes."""
    from checkpoint_adapter import load_final, prepare_context
    from moment_base.downstream.collect import _validate_plan
    v1, source = _no_links(Path(v1).resolve()), _no_links(Path(source_downstream).resolve())
    if v1 != V1:
        raise ValueError('Inference must use its version-local source and adapters')
    context = prepare_context(v1, checkpoint, cache, source, device, small_config=small_config)
    saved = _json(source / 'context.json')
    if saved != context:
        raise ValueError('Requested checkpoint/cache/device/config differs from source context')
    plan = _json(source / 'plan.json')
    _validate_plan(plan)
    if plan.get('cache_identity') != cache.identity:
        raise ValueError('Source plan/shared-cache identity mismatch')
    expected_owner = dict(schema='small-v1-downstream-output-v1',
                          checkpoint_sha256=context['vq_checkpoint_sha256'],
                          plan_identity=plan['plan_identity'], context=context)
    if _json(source / 'source-binding.json') != expected_owner:
        raise ValueError('Source output ownership differs from verified checkpoint/plan/context')
    live = dict(context, cache=cache, _infer_source_plan=plan)
    payload = load_final(live)
    return live, payload, plan


def _source_job(job):
    if job['kind'] == 'short_forecast' and job['dataset_id'].startswith('m3_'):
        expected = 'm4_' + job['dataset_id'][3:]
        if job.get('source_dataset_id') != expected:
            raise ValueError('M3/M4 source frequency mismatch')
        frequency = job['dataset_id'].split('_')[1]
        if job.get('horizon') != {'yearly':6, 'quarterly':8, 'monthly':18}.get(frequency):
            raise ValueError('M3/M4 source frequency/horizon mismatch')
        if job.get('source_job_id') == job['job_id']:
            raise ValueError('M3/M4 source job identity collision')
        return dict(job_id=job['source_job_id'], group_id=job['source_group_id'],
                    dataset_id=expected, kind='short_forecast', horizon=job['horizon'])
    return job


def _dataset(job, cache, split):
    kind = job['kind']
    view = {'long_forecast':'forecast', 'anomaly':'reconstruction'}.get(kind, kind)
    original = cache.group(job['group_id'])
    if original['dataset_id'] != job['dataset_id']:
        raise ValueError('Canonical dataset/group mismatch')
    ds = cache.dataset(view, split, job['group_id'], job.get('horizon', 0))
    if kind in {'imputation', 'anomaly'}:
        from moment_base.downstream.reconstruction import MaskedDataset
        ds = MaskedDataset(ds, job.get('mask_rate'), training=split=='train', seed=13)
    return ds, original['scalers'][view]['identity']


def _splits(job):
    if job.get('mode') == 'zero-shot' or (job['kind']=='short_forecast' and job['dataset_id'].startswith('m3_')):
        return ('test',)
    return ('train','test') if job['kind']=='classification' else ('train','val','test')


def _anchors(job, context, payload):
    """Independently reconstruct identities, never TRAIN/VAL sample arrays."""
    cache = context['cache']
    identities, counts = {}, {}
    scaler = None
    for split in _splits(job):
        ds, scaler = _dataset(job, cache, split)
        identities[split], counts[split] = ds.identity, len(ds)
        if not counts[split]:
            raise ValueError('Empty required source split: ' + split)
    expected = dict(run_identity=payload['run_identity'],
                    checkpoint_sha256=payload['_recovery']['checkpoint_sha256'],
                    model_config_sha256=fingerprint(context['model_config']),
                    cache_identity=cache.identity, view_identity=identities,
                    scaler_identity=scaler, logical_batch=1 if job['kind']=='classification' else 16)
    for key in ('job_id','kind','dataset_id','group_id','horizon','mode','mask_rate'):
        if key in job:
            expected[key] = job[key]
    if job['kind']=='anomaly':
        expected['mask_rate'] = None
    return expected, counts


def _profile(kind, device):
    result = dict(device=str(device), precision='float32', channel_chunk=64, nested_workers=0,
                  torch_version=str(torch.__version__), numpy_version=np.__version__)
    if kind == 'classification':
        import sklearn
        result.update(n_jobs=1, sklearn_version=sklearn.__version__)
    return result


def read_source_fit(job, context, payload, source_root):
    """Checksum-verify a source-owned FIT, anchored to requested identities.

    M3 consumes the exact matching committed M4 head. The source's original
    case-order digests remain verified metadata; only TEST rows are revisited.
    """
    from moment_base.downstream.artifacts import verified_fit
    source_job = _source_job(job)
    source_root = _no_links(Path(source_root).resolve())
    if 'pretrain_run' in context and Path(context['pretrain_run']).resolve() != source_root:
        raise ValueError('Source FIT root differs from verified downstream context')
    if Path(context['jobs_root']).resolve() != source_root / 'jobs':
        raise ValueError('Source jobs root differs from verified downstream context')
    identifier = source_job['job_id']
    if not isinstance(identifier,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}',identifier):
        raise ValueError('Unsafe source job ID')
    root = safe_relative(source_root / 'jobs', identifier)
    path = root / 'fit.json'
    if not path.is_file():
        raise MissingFitError('Missing committed source FIT: ' + identifier)
    envelope = _json(path)
    binding = envelope.get('binding')
    if not isinstance(binding,dict):
        raise ValueError('Source FIT binding is missing')
    fit = verified_fit(root, binding)
    if fit is None:
        raise ValueError('Source FIT checksum or binding mismatch: ' + identifier)
    anchors, counts = _anchors(source_job, context, payload)
    if any(binding.get(key) != value for key,value in anchors.items()):
        raise ValueError('Source FIT differs from checkpoint/cache/job/config/view anchors')
    if binding.get('execution_profile') != _profile(source_job['kind'], context['device']):
        raise ValueError('Source FIT execution profile differs from requested inference profile')
    orders = binding.get('case_order_identity')
    if (not isinstance(orders,dict) or set(orders)!=set(counts)
            or any(not isinstance(orders[s],dict) or orders[s].get('samples')!=n for s,n in counts.items())):
        raise ValueError('Source FIT split coverage differs from shared cache')
    d_model = context['model_config']['d_model']
    kind = source_job['kind']
    if kind in {'long_forecast','short_forecast'}:
        from moment_base.downstream.forecast import settings
        if binding.get('config') != settings(kind,source_job['dataset_id'],source_job['horizon']):
            raise ValueError('Source forecast FIT settings mismatch')
        shape = [source_job['horizon'],64*d_model]
    elif kind in {'anomaly','imputation'}:
        from moment_base.downstream.reconstruction import settings, METRIC_SHA
        if binding.get('config') != settings(kind,source_job['mode'],source_job.get('mask_rate')):
            raise ValueError('Source reconstruction FIT settings mismatch')
        if kind=='anomaly' and binding.get('metric_protocol',{}).get('source_sha256') != METRIC_SHA:
            raise ValueError('Source anomaly FIT metric source mismatch')
        shape = [8,d_model]
    elif kind=='classification':
        channels = orders['test'].get('channels')
        if not channels or channels != orders['train'].get('channels'):
            raise ValueError('Source classification channel order mismatch')
        shape = [len(channels)*d_model]
    else:
        raise ValueError('Unsupported source task kind')
    if binding.get('head_shape') != shape or 'head' not in fit['files']:
        raise ValueError('Source FIT head geometry or artifact missing')
    return fit, binding, root


def _coverage(job, dataset, scaler):
    if job['kind']=='classification':
        from moment_base.downstream.classification import _order
        return _order(dataset, scaler)
    if job['kind'] in {'long_forecast','short_forecast'}:
        from moment_base.downstream.forecast import coverage
    else:
        from moment_base.downstream.reconstruction import coverage
    return coverage(dataset, scaler)


def _freeze(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


@dataclass
class Task:
    job: dict
    dataset: object
    model: torch.nn.Module
    proxy_model: torch.nn.Module
    fit: dict
    binding: dict
    classifier: object = None

    def __post_init__(self):
        if self.model is self.proxy_model:
            raise ValueError('Task and reconstruction proxy must use separate models')
        _freeze(self.model)
        _freeze(self.proxy_model)

    def predict_chunk(self, x, valid, observed):
        """Predict channel chunks from observed actor tensors only, under no-grad."""
        if (x.ndim!=3 or tuple(x.shape[1:])!=(1,512) or valid.shape!=(len(x),512)
                or observed.shape!=valid.shape or valid.dtype!=torch.bool or observed.dtype!=torch.bool):
            raise ValueError('Actor chunk geometry/mask dtype')
        if (observed & ~valid).any():
            raise ValueError('Observed mask includes naturally missing input')
        if not torch.isfinite(x[:,0][observed]).all():
            raise ValueError('Nonfinite observed actor input')
        # Apply before any model/RevIN call; torch.where also removes hidden NaN.
        x = torch.where(observed[:,None,:], x, torch.zeros_like(x))
        kind = self.job['kind']
        self.last_active = np.ones(len(x),dtype=bool)
        with torch.no_grad():
            if kind=='classification':
                patches = observed.reshape(-1,64,8)
                full, any_valid = patches.all(-1), patches.any(-1)
                if not any_valid.any(-1).all():
                    raise ValueError('Unscorable classification channel has no observed point')
                pool = torch.where(full.any(-1)[:,None], full, any_valid)
                encoded = self.model.embed(x_enc=x,input_mask=observed,reduction='none').embeddings
                if encoded.ndim!=4 or tuple(encoded.shape[:3])!=(len(x),1,64):
                    raise ValueError('Native classification embedding geometry')
                result = (encoded[:,0].float()*pool[:,:,None]).sum(1)/pool.sum(1)[:,None]
            elif kind in {'long_forecast','short_forecast'}:
                if not observed.reshape(-1,64,8).all(-1).any(-1).all():
                    raise ValueError('Forecast channel lacks a fully observed native patch')
                result = self.model.forecast(x_enc=x,input_mask=observed).forecast.float()
                if result.shape!=(len(x),1,self.job['horizon']):
                    raise ValueError('Native forecast output geometry')
                result = result[:,0]
            elif kind in {'imputation','anomaly'}:
                active = observed.any(-1)
                self.last_active = active.detach().cpu().numpy().copy()
                result = torch.full((len(x),512),float('nan'),device=x.device,dtype=torch.float32)
                if active.any():
                    reconstruction = self.model.reconstruct(x_enc=x[active],input_mask=valid[active],
                                                            mask=observed[active]).reconstruction.float()
                    if reconstruction.shape!=x[active].shape or not torch.isfinite(reconstruction).all():
                        raise ValueError('Invalid native reconstruction output')
                    result[active] = reconstruction[:,0]
                return result.detach().cpu().numpy()
            else:
                raise ValueError('Unsupported inference task kind')
            if not torch.isfinite(result).all():
                raise ValueError('Nonfinite task prediction/features')
            return result.detach().cpu().numpy()

    def finish_prediction(self, outputs):
        if not outputs:
            raise ValueError('No channel chunks to finish')
        result = np.concatenate(outputs,axis=0)
        if self.job['kind']!='classification':
            return {'prediction':result}
        if self.classifier is None:
            raise ValueError('Missing frozen classifier')
        features = result.reshape(1,-1)
        prediction = np.asarray(self.classifier.predict(features))
        margins = np.asarray(self.classifier.decision_function(features))
        if prediction.shape!=(1,) or not np.isfinite(margins).all():
            raise ValueError('Invalid classifier prediction or decision margins')
        return dict(prediction=prediction, margins=margins, features=features,
                    classes=np.asarray(self.classifier.classes_))


def prepare_task(job, context, payload, source_root):
    """Build two separate frozen models; reuse only verified head/classifier."""
    from model_adapter import build_native
    from moment_base.model import strict_load, transfer_backbone
    if job['kind']=='classification':
        from moment_base.downstream.classification import excluded
        if excluded(job['dataset_id']):
            raise ValueError('User-excluded classification dataset')
    plan = context.get('_infer_source_plan')
    if plan is not None and job not in plan['jobs']:
        raise ValueError('Requested job is not an exact member of verified source plan')
    fit, fit_binding, fit_root = read_source_fit(job,context,payload,source_root)
    dataset, scaler = _dataset(job,context['cache'],'test')
    binding = dict(fit_binding)
    if _source_job(job) != job:
        anchors, _ = _anchors(job,context,payload)
        binding.update(anchors,source_job_id=job['source_job_id'],
                       source_fit_binding_sha256=fingerprint(fit_binding),
                       case_order_identity={'test':_coverage(job,dataset,scaler)})
    else:
        if _coverage(job,dataset,scaler) != fit_binding['case_order_identity']['test']:
            raise ValueError('Source FIT TEST order/coverage mismatch')
    mode = ('forecast' if job['kind'] in {'long_forecast','short_forecast'} else
            'embedding' if job['kind']=='classification' else 'reconstruction')
    repo, config = Path(context['repo']), context['model_config']
    kwargs = {'horizon':job['horizon']} if mode=='forecast' else {}
    model = build_native(repo,config,mode,**kwargs)
    proxy = build_native(repo,config,'reconstruction')
    for current in (model,proxy):
        provenance = current.moment_base_provenance
        if any(provenance[key]!=payload['settings']['model'][key]
               for key in ('source_sha256','model_config_sha256')):
            raise ValueError('Model source/config differs from final checkpoint')
    strict_load(proxy,payload['model_state_dict'])
    if mode=='forecast':
        transfer_backbone(model,payload['model_state_dict'])
    else:
        strict_load(model,payload['model_state_dict'])
    classifier = None
    head_path = safe_relative(fit_root,fit['files']['head']['path'])
    if mode=='embedding':
        import joblib
        classifier = joblib.load(head_path)
        if int(classifier.n_features_in_) != fit_binding['head_shape'][0]:
            raise ValueError('Classifier feature count differs from source FIT')
    else:
        fitted = torch.load(head_path,map_location='cpu',weights_only=True)
        strict_load(model.head,fitted)
        if job.get('mode')=='zero-shot':
            # Zero-shot FIT may only be an exact copy of the original head.
            if any(not torch.equal(value,payload['model_state_dict']['head.'+name])
                   for name,value in model.head.state_dict().items()):
                raise ValueError('Zero-shot source FIT differs from exact pretrained reconstruction head')
    model.to(context['device']);proxy.to(context['device'])
    return Task(job,dataset,model,proxy,fit,binding,classifier)


def evaluate_case(job, row, prediction):
    """Truth-only metric boundary; returned arrays never enter adaptation."""
    kind = job['kind']
    pred = np.asarray(prediction['prediction'])
    if kind=='classification':
        if pred.shape!=(1,):
            raise ValueError('Classifier case output geometry')
        return dict(count=1,correct=int(pred[0]==row['label'])), {}
    if kind in {'long_forecast','short_forecast'}:
        truth, mask = np.asarray(row['y']), np.asarray(row['y_valid'],bool)
    elif kind in {'imputation','anomaly'}:
        truth, mask = np.asarray(row['x']), np.asarray(row['score_mask'],bool)
        if np.any(mask & ~np.asarray(row['x_valid'],bool)):
            raise ValueError('Scoring mask includes missing input')
    else:
        raise ValueError('Unsupported metric task kind')
    if pred.shape!=truth.shape or mask.shape!=truth.shape:
        raise ValueError('Prediction/truth/mask geometry mismatch')
    p,t = pred[mask].astype(np.float64),truth[mask].astype(np.float64)
    if not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError('Nonfinite scored prediction or target')
    delta = np.abs(p-t)
    totals = dict(count=int(mask.sum()),squared_sum=float(np.square(delta).sum()),
                  absolute_sum=float(delta.sum()))
    if kind in {'long_forecast','short_forecast'}:
        denominator = np.abs(p)+np.abs(t)
        totals['smape_sum'] = float(np.divide(200*delta,denominator,
                                             out=np.zeros_like(delta),where=denominator>0).sum())
    extras = {}
    if kind=='anomaly':
        if len(pred)!=1 or len(row['channel_ids'])!=1:
            raise ValueError('Anomaly job must own one chronological univariate series')
        labels = np.asarray(row['anomaly_labels'])[mask[0]]
        mapping = np.asarray(row['raw_index_ranges'],np.int64)[mask[0]]
        if (not np.isin(labels,[0,1]).all() or mapping.shape!=(len(t),2)
                or np.any(mapping[:,0]<0) or np.any(mapping[:,1]<=mapping[:,0])
                or np.any(mapping[1:,0]<mapping[:-1,1])):
            raise ValueError('Invalid anomaly labels or chronological raw intervals')
        extras = dict(anomaly_scores=np.square(p-t),anomaly_labels=labels.astype(np.int64),index_map=mapping)
    return totals,extras
