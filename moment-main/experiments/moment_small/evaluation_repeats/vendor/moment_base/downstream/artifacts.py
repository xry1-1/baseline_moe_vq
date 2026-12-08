"""Immutable fit/test envelopes. Verification never deserializes model payloads."""
import json
import math
from pathlib import Path

from moment_base.common import fingerprint, safe_relative, sha256_file, write_new_json
from moment_base.recovery.checkpoints import run_lock, fsync_directory

SCHEMA = 'moment-downstream-artifact-v1'
REQUIRED = {'run_identity','checkpoint_sha256','job_id','model_config_sha256',
            'cache_identity','view_identity','case_order_identity','scaler_identity',
            'logical_batch','execution_profile','head_shape','metric_protocol'}


def load_final(context,*,loader=None):
    """Verify the enhanced Small/v1 final through its explicit format adapter."""
    from checkpoint_adapter import load_final as load_vq_final
    return load_vq_final(context, loader=loader)


def _binding(binding):
    if not REQUIRED <= set(binding): raise ValueError('Incomplete job binding')
    fingerprint(binding)


def _coverage(data,binding,files=None):
    if (data['expected_coverage'] != data['actual_coverage']
            or type(data['expected_elements']) is not int
            or type(data['actual_elements']) is not int
            or data['expected_elements'] <= 0
            or data['expected_elements'] != data['actual_elements']):
        raise ValueError('Incomplete or reordered TEST coverage')
    bound=binding['case_order_identity']
    if isinstance(bound,dict) and 'test' in bound and data['expected_coverage']!=bound['test']:
        raise ValueError('TEST coverage differs from bound target')
    if isinstance(data['expected_coverage'],dict):
        if data['expected_coverage']['elements']!=data['expected_elements']:
            raise ValueError('Coverage/element count mismatch')
    if 'metrics' in data and 'count' in data['metrics'] and data['metrics']['count']!=data['actual_elements']:
        raise ValueError('Metric/coverage count mismatch')
    if 'prediction_shape' in data and files is not None:
        shape=data['prediction_shape']
        if (not shape or any(type(x) is not int or x<=0 for x in shape)
                or data['prediction_dtype']!='float32'
                or files['predictions']['size']!=math.prod(shape)*4):
            raise ValueError('Prediction byte size/shape mismatch')


def _verify(root,binding,kind,*,fit_dir=None,fit_binding=None):
    _binding(binding); root=Path(root)
    try:
        path=safe_relative(root,kind+'.json')
        value=json.loads(path.read_text(encoding='utf-8'))
        fingerprint(value)  # Reject noncanonical/nonfinite JSON trees before trusting metadata.
        if (value['schema']!=SCHEMA or value['kind']!=kind or value['binding']!=binding
                or value['binding_sha256']!=fingerprint(binding)):return None
        if not value['files']:return None
        for desc in value['files'].values():
            p=safe_relative(root,desc['path'])
            if p.stat().st_size!=desc['size'] or sha256_file(p)!=desc['sha256']:return None
        if kind=='test':
            _coverage(value['metadata'],binding,value['files'])
            fit=verified_fit(fit_dir or root,fit_binding or binding)
            if fit is None or value['metadata']['fit_commit_sha256']!=fit['commit_sha256']:return None
        return dict(value,commit_sha256=sha256_file(path))
    except (OSError,ValueError,KeyError,TypeError,AttributeError):return None


def verified_fit(job_dir,binding):return _verify(job_dir,binding,'fit')


def verified_test(job_dir,binding,*,fit_dir=None,fit_binding=None):
    return _verify(job_dir,binding,'test',fit_dir=fit_dir,fit_binding=fit_binding)


def _commit(root,binding,data,kind,*,fit_dir=None,fit_binding=None):
    _binding(binding);root=Path(root)
    with run_lock(root):
        if kind=='test':
            _coverage(data,binding)
            fit=verified_fit(fit_dir or root,fit_binding or binding)
            if fit is None or data['fit_commit_sha256']!=fit['commit_sha256']:
                raise ValueError('TEST requires matching verified fit')
        files={}
        for name,relative in data['files'].items():
            p=safe_relative(root,relative)
            if p.name in {'fit.json','test.json','writer.lock'}:raise ValueError('Reserved artifact path')
            files[name]=dict(path=relative,size=p.stat().st_size,sha256=sha256_file(p))
        if not files:raise ValueError('No artifact files')
        if kind=='test':_coverage(data,binding,files)
        value=dict(schema=SCHEMA,kind=kind,binding=binding,binding_sha256=fingerprint(binding),
                   files=files,metadata={k:v for k,v in data.items() if k!='files'})
        path=safe_relative(root,kind+'.json');write_new_json(path,value);fsync_directory(root)
        return dict(value,commit_sha256=sha256_file(path))


def commit_fit(job_dir,binding,artifacts):return _commit(job_dir,binding,artifacts,'fit')


def commit_test(job_dir,binding,artifacts,*,fit_dir=None,fit_binding=None):
    return _commit(job_dir,binding,artifacts,'test',fit_dir=fit_dir,fit_binding=fit_binding)
