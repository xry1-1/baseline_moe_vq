"""Verify and export committed TEST results; never build a model or refit a head.

Public API: collect(run: Path, plan: dict, context: dict) -> dict. Context is the
serialized Task8 context, independently supplied by the caller, not recovered
from an arbitrary execution/result file. See task-9-report.md for CSV contracts.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import uuid

from moment_base.common import (_no_links, fingerprint, publish_json, safe_relative,
                                sha256_file, write_new_json)
from moment_base.downstream.artifacts import verified_fit, verified_test
from moment_base.downstream.worker import prepare_execution, verify_group_result
from moment_base.recovery.checkpoints import run_lock

SCHEMA = 'moment-downstream-collection-v1'
ANOMALY_METRICS = ('adjbestf1','raucroc','raucpr','vusroc','vuspr','keoghscore')
METRIC_FIELDS = ('job_id','task','dataset','group_id','horizon','mode','mask_rate',
    'channel','channels','split','metric_family','metric','value','metric_status',
    'sample_count','element_count','channel_pair_count','units','seconds','time_status',
    'run_identity','checkpoint_sha256','model_config_sha256','cache_identity',
    'view_identity','scaler_identity','case_order_identity','metric_protocol',
    'source_job_id','source_dataset_id','source_fit_commit_sha256','fit_commit_sha256',
    'test_commit_sha256','fit_performed','fit_origin','comparison_scope','paper_delta',
    'per_channel_metrics_status','metric_reference','execution_profile','head_shape','config','fit_metadata')
COVERAGE_FIELDS = ('job_id','task','dataset','group_id','source_id','status','reason','sample_count',
    'element_count','channel_pair_count','channels','expected_coverage','actual_coverage',
    'independent_cache_coverage','test_commit_sha256')


def _read(path):
    value = json.loads(_no_links(path).read_text(encoding='utf-8'))
    fingerprint(value)
    return value


def _subset(binding, expected):
    _object(binding,'artifact binding')
    if any(binding.get(k) != v for k,v in expected.items()):
        raise ValueError('Artifact differs from independently requested binding')


def _object(value, name):
    if not isinstance(value,dict): raise ValueError(name+' must be a JSON object')
    return value


def _artifact_structure(value, kind):
    """Validate persisted containers before either verifier/export dereferences.

    This is an input boundary, not an AttributeError catch: programming defects
    still propagate, while malformed finite JSON becomes a rejected artifact.
    """
    value = _object(value,kind+' artifact')
    binding = _object(value.get('binding'),kind+' binding')
    for key in ('view_identity','case_order_identity','execution_profile','metric_protocol'):
        _object(binding.get(key),kind+' binding.'+key)
    for split,coverage in binding['case_order_identity'].items():
        _object(coverage,kind+' coverage.'+split)
    if not isinstance(binding.get('head_shape'),list):
        raise ValueError(kind+' head_shape must be a JSON array')
    if 'config' in binding: _object(binding['config'],kind+' config')
    files = _object(value.get('files'),kind+' files')
    for desc in files.values():
        desc = _object(desc,kind+' file descriptor')
        if not isinstance(desc.get('path'),str): raise ValueError(kind+' file path must be a string')
    meta = _object(value.get('metadata'),kind+' metadata')
    if kind=='test':
        for key in ('expected_coverage','actual_coverage','metrics'):
            _object(meta.get(key),kind+' metadata.'+key)
        if 'metric_reference' in meta:
            ref = _object(meta['metric_reference'],'metric_reference')
            for key in ('metrics','statuses','protocol'):
                if key in ref: _object(ref[key],'metric_reference.'+key)
            if 'warnings' in ref and not isinstance(ref['warnings'],list):
                raise ValueError('metric_reference.warnings must be a JSON array')
    return value


def _history_jobs(value):
    jobs = value.get('jobs')
    if not isinstance(jobs,list): raise ValueError('Invocation jobs must be a JSON array')
    for result in jobs:
        result = _object(result,'invocation job')
        if result.get('status') not in ('complete','excluded','missing-fit','unscorable','failed','blocked'):
            raise ValueError('Invalid invocation job status')
        if result['status']=='complete':
            _artifact_structure(result.get('fit'),'fit')
            _artifact_structure(result.get('test'),'test')


def _validate_plan(plan):
    if (plan.get('schema') != 'moment-downstream-plan-v1'
            or plan.get('plan_identity') != fingerprint({k:v for k,v in plan.items() if k!='plan_identity'})):
        raise ValueError('Invalid/modified downstream plan')
    jobs = [j for group in plan['groups'] for j in group['jobs']]
    if jobs != plan['jobs'] or len({j['job_id'] for j in jobs}) != len(jobs):
        raise ValueError('Plan job membership mismatch/duplicate')
    for group in plan['groups']:
        if any(j['group_id']!=group['group_id'] or j['dataset_id']!=group['dataset_id'] for j in group['jobs']):
            raise ValueError('Plan group membership mismatch')


def _target_coverage(cache, job, scaler):
    """Only bounded cache rows; never prediction arrays, model or source-head fit."""
    kind = job['kind']
    view = {'long_forecast':'forecast','anomaly':'reconstruction'}.get(kind,kind)
    ds = cache.dataset(view,'test',job['group_id'],job.get('horizon',0))
    if kind in {'anomaly','imputation'}:
        from moment_base.downstream.reconstruction import MaskedDataset, coverage
        ds = MaskedDataset(ds,job.get('mask_rate'),training=False,seed=13)
    elif kind == 'classification':
        coverage = _classification_coverage
    else:
        from moment_base.downstream.forecast import coverage
    expected = coverage(ds,scaler)
    channels = {}
    for i in range(len(ds)):
        channels.update(dict.fromkeys(ds[i]['channel_ids']))
    return expected, list(channels)


def _classification_coverage(dataset, scaler):
    """Recompute Task7 documented case digest through public cache rows only."""
    digest, channels = hashlib.sha256(), None
    for i in range(len(dataset)):
        row = dataset[i]
        if row['scaler_identity']!=scaler: raise ValueError('Classification scaler mismatch')
        if channels is None: channels = row['channel_ids']
        if row['channel_ids']!=channels: raise ValueError('Classification channel order changed')
        record = [row['sample_id'],row['source_id'],row['case_id'],row['channel_ids'],int(row['label'])]
        digest.update(json.dumps(record,separators=(',',':'),ensure_ascii=True).encode()+b'\n')
    return dict(samples=len(dataset),elements=len(dataset),channels=channels,order_sha256=digest.hexdigest())


def _npy_shape(path):
    """Read just a bounded NPY header, validating payload bytes without pickle."""
    import numpy as np
    with path.open('rb') as file:
        version = np.lib.format.read_magic(file)
        if version == (1,0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(file,max_header_size=16384)
        elif version == (2,0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(file,max_header_size=16384)
        else:
            raise ValueError('Unsupported prediction NPY version')
        if dtype.hasobject or path.stat().st_size != file.tell()+math.prod(shape)*dtype.itemsize:
            raise ValueError('Incomplete/unsafe NPY payload')
    return shape, dtype


def _array_contract(root, test, job, expected):
    files, meta = test['files'],test['metadata']
    if job['kind'] in {'long_forecast','short_forecast'}:
        shape = [expected['pairs'],job['horizon']]
        if meta.get('prediction_shape') != shape or meta.get('prediction_dtype')!='float32':
            raise ValueError('Forecast prediction geometry mismatch')
    elif job['kind']=='classification':
        shape,dtype = _npy_shape(safe_relative(root,files['predictions']['path']))
        if shape!=(expected['samples'],) or dtype.kind not in 'iu':
            raise ValueError('Classification prediction geometry/type mismatch')
    else:
        # All reconstruction payloads are NPY apart from the streamed JSONL map.
        shapes = {}
        for name,desc in files.items():
            if desc['path'].endswith('.npy'):
                shapes[name] = _npy_shape(safe_relative(root,desc['path']))
        if 'predictions' not in shapes or shapes['predictions'][0]!=(expected['pairs'],512):
            raise ValueError('Reconstruction prediction geometry mismatch')
        if shapes['predictions'][1].name!='float32':
            raise ValueError('Reconstruction prediction dtype mismatch')
        for name in ('observed_masks','score_masks'):
            if name not in shapes or shapes[name][0]!=(expected['pairs'],512) or shapes[name][1].kind!='b':
                raise ValueError('Reconstruction mask geometry mismatch')
        for name,shape,dtype in [('scores',(expected['elements'],),'float64'),
                                 ('index_map',(expected['elements'],2),'int64')]:
            if name not in shapes or shapes[name][0]!=shape or shapes[name][1].name!=dtype:
                raise ValueError('Reconstruction score/index geometry/type mismatch')
        if job['kind']=='anomaly' and ('labels' not in shapes or
                shapes['labels'][0]!=(expected['elements'],) or shapes['labels'][1].name!='int64'):
            raise ValueError('Anomaly label geometry/type mismatch')


def _number(value):
    return type(value) in (int,float) and math.isfinite(value)


def _metrics(test, kind):
    meta = test['metadata']; m = meta.get('metrics',{})
    count = m.get('count')
    if type(count) is not int or count<=0 or count!=meta['actual_elements']:
        raise ValueError('Metric denominator does not equal verified TEST elements')
    if kind=='classification':
        specs = [('accuracy','correct',1)]
    else:
        specs = [('mse','squared_sum',1),('mae','absolute_sum',1)]
        if kind=='short_forecast': specs.append(('smape','smape_sum',1))
    rows = []
    for name,total,multiplier in specs:
        numerator = m.get(total)
        if numerator is None:
            value,status = None,'undefined_missing_components'
        else:
            if not _number(numerator) or numerator<0 or (kind=='classification' and
                    (type(numerator) is not int or numerator>count)):
                raise ValueError('Invalid metric numerator')
            value,status = multiplier*numerator/count,'defined'
            declared = m.get(name)
            if declared is not None and (not _number(declared) or not math.isclose(value,declared,rel_tol=1e-9,abs_tol=1e-12)):
                raise ValueError('Metric differs from full element/case weighted components')
        rows.append(dict(metric_family='classification' if kind=='classification' else 'reconstruction' if kind=='anomaly' else kind,
                         metric=name,value=value,metric_status=status))
    if kind=='anomaly':
        ref = meta.get('metric_reference',{})
        for name in ANOMALY_METRICS:
            value = ref.get('metrics',{}).get(name)
            if value is not None and not _number(value):
                raise ValueError('Nonfinite anomaly reference metric')
            rows.append(dict(metric_family='anomaly_reference',metric=name,value=value,units='official_reference_convention',
                metric_status=ref.get('statuses',{}).get(name,'undefined_not_recorded') if value is None
                              else ref.get('statuses',{}).get(name,'defined_reference'),metric_reference=ref))
    return rows


def _attempts(run, plan, execution):
    """Attempt history is diagnostic; a missing result cannot hide committed TEST."""
    diagnostics = []
    state = safe_relative(run,'downstream-state')
    if not state.exists(): return diagnostics
    for folder in sorted(state.iterdir()):
        if not folder.is_dir() or folder.name=='datasets': continue
        try:
            _no_links(folder)
            if _read(folder/'plan.json')!=plan or _read(folder/'execution.json')!=execution:
                raise ValueError('Invocation does not match independently requested execution')
            for group in plan['groups']:
                key = fingerprint({'group_id':group['group_id']})
                request_path,result_path = folder/(key+'.request.json'),folder/(key+'.result.json')
                if not result_path.exists():
                    diagnostics.append(dict(invocation=folder.name,group_id=group['group_id'],status='incomplete',reason='No committed group result'))
                    continue
                request,result = _read(request_path),_read(result_path)
                if (request.get('schema')!='moment-downstream-request-v1' or request.get('group')!=group
                        or request.get('context')!=execution['context'] or request.get('invocation')!=folder.name
                        or Path(request['result']).absolute()!=result_path.absolute()
                        or result.get('schema')!='moment-downstream-worker-v1'
                        or result.get('group_id')!=group['group_id']
                        or result.get('request_identity')!=fingerprint(request)
                        or result.get('status') not in {'complete','failed','incomplete','blocked'}):
                    raise ValueError('Invalid group request/result binding')
                _history_jobs(result)
                verify_group_result(group,result,Path(execution['context']['jobs_root']),execution['expected_bindings'])
                diagnostics.append(dict(invocation=folder.name,group_id=group['group_id'],status=result['status'],
                    group_elapsed_seconds=result.get('elapsed_seconds'),jobs=result['jobs']))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            diagnostics.append(dict(invocation=folder.name,status='rejected-invocation',reason=str(exc)))
    return diagnostics


def _scope(job):
    if job['kind']=='long_forecast':
        reported = job['horizon'] in ((24,60) if job['dataset_id']=='national_illness' else (96,720))
        return dict(channel_protocol='all-channel user override',horizon_scope='paper main setting' if reported else 'common benchmark/default completion extension',
                    comparison='requires matching paper size, row, units and channel protocol; direct delta disabled')
    if job['kind']=='short_forecast':
        return dict(transfer='M4 source to M3 target' if job['dataset_id'].startswith('m3_') else 'M4 source to unseen40% M4 available-public-data extension',
                    paper='v3 Table21 M4→M3, FRED→M3/M4; M4→M4 is dash',comparison='no direct paper delta for nonmatching transfer protocol')
    return dict(comparison='requires matching paper size, row, normalization, mode and metric; no baseline supplied')


def _csv(fields, rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out,fieldnames=fields,extrasaction='ignore');writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v,ensure_ascii=True,sort_keys=True,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in row.items() if k in fields})
    return out.getvalue()


def _publish_text(path, content):
    """Replace only collection-owned exports, with an exclusive first publish."""
    owner = path.with_name('.'+path.name+'.owner.json')
    marker = dict(schema='moment-collection-text-owner-v1',target=path.name)
    if path.exists():
        if _read(owner)!=marker: raise FileExistsError('Unowned collection export')
    elif owner.exists(): raise FileExistsError('Orphan collection export ownership')
    stage = path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with stage.open('x',encoding='utf-8',newline='') as file:
            file.write(content);file.flush();os.fsync(file.fileno())
        if path.exists(): os.replace(stage,path)
        else:
            os.link(stage,path);write_new_json(owner,marker)
    finally: stage.unlink(missing_ok=True)


def collect(run, plan, context):
    """Verify requested final/cache, export unique planned committed TEST jobs.

    Returns JSON-safe schema moment-downstream-collection-v1. Writes owned
    results/{metrics.csv,coverage.csv,summary.txt,summary.json}; summary.json is
    published last and binds export hashes. Raises on invalid requested inputs;
    individual missing/rejected jobs stay visible in coverage and diagnostics.
    """
    from moment_base.data.cache import open_cache
    run = _no_links(Path(run).absolute());_validate_plan(plan)
    context = dict(context)
    if (Path(context['pretrain_run']).absolute()!=run or
            Path(context['jobs_root']).absolute()!=run/'jobs'):
        raise ValueError('Collection requires requested run and its fixed jobs directory')
    fingerprint(context)  # Serialized caller contract, no implicit Path/object coercion.
    execution = prepare_execution(plan,context)
    metrics,rows = [],[]
    diagnostics = _attempts(run,plan,execution)
    seen = set()
    with open_cache(Path(context['cache_root'])) as cache:
        if cache.identity!=execution['cache_identity']: raise ValueError('Cache changed during collection')
        diagnostics.extend(cache.manifest.get('coverage',{}).get('missing_branches',[]))
        for job in plan['jobs']:
            row = dict(job_id=job['job_id'],task=job['kind'],dataset=job['dataset_id'],group_id=job['group_id'])
            try:
                root = safe_relative(run/'jobs',job['job_id'])
                if not (root/'test.json').exists():
                    row.update(status='missing',reason='No committed TEST; partial arrays are not results');rows.append(row);continue
                stored = _artifact_structure(_read(root/'test.json'),'test');binding = stored['binding']
                anchor = execution['expected_bindings'][job['job_id']];_subset(binding,anchor)
                source_id = job.get('source_job_id',job['job_id'])
                fit_root = safe_relative(run/'jobs',source_id)
                fit_binding = _artifact_structure(_read(fit_root/'fit.json'),'fit')['binding']
                _subset(fit_binding,execution['expected_bindings'][source_id])
                if source_id==job['job_id'] and fit_binding!=binding:
                    raise ValueError('Same-job FIT/TEST binding mismatch')
                if source_id!=job['job_id'] and binding.get('source_fit_binding_sha256')!=fingerprint(fit_binding):
                    raise ValueError('Transfer source FIT binding mismatch')
                fit = verified_fit(fit_root,fit_binding)
                test = verified_test(root,binding,fit_dir=fit_root,fit_binding=fit_binding)
                if fit is None or test is None: raise ValueError('FIT/TEST commit, payload hash or declared coverage invalid')
                if job.get('mode')=='zero-shot':
                    origin = fit['metadata']
                    if (origin.get('artifact_origin')!='pretrained_reconstruction_head' or origin.get('fit_performed') is not False
                            or type(origin.get('new_fit_steps')) is not int or origin['new_fit_steps']!=0
                            or origin.get('final_checkpoint_sha256')!=anchor['checkpoint_sha256']):
                        raise ValueError('Zero-shot requires explicit verified pretrained-head provenance')
                expected,channels = _target_coverage(cache,job,anchor['scaler_identity'])
                meta = test['metadata']
                if (meta['expected_coverage']!=expected or meta['actual_coverage']!=expected
                        or meta['expected_elements']!=expected['elements']):
                    raise ValueError('TEST coverage differs from independent full cache target scan')
                _array_contract(root,test,job,expected)
                values = _metrics(test,job['kind'])
                identity = (job['job_id'],test['commit_sha256'])
                if identity in seen: continue
                seen.add(identity)
                default_mode = ('zero-shot-transfer' if job['dataset_id'].startswith('m3_') else 'linear-probe-source-holdout') if job['kind']=='short_forecast' else 'linear-probe'
                common = dict(row,horizon=job.get('horizon'),mode=job.get('mode',default_mode),mask_rate=job.get('mask_rate'),
                    split='test',channel='concatenated' if job['kind']=='classification' else 'all',channels=channels,
                    sample_count=expected['samples'],element_count=expected['elements'],channel_pair_count=expected.get('pairs'),
                    units=binding['metric_protocol'].get('units','accuracy_fraction' if job['kind']=='classification' else 'unspecified'),
                    seconds=None,time_status='unrecorded_job_time',
                    source_job_id=source_id,source_dataset_id=fit_binding.get('dataset_id'),source_fit_commit_sha256=fit['commit_sha256'],
                    fit_commit_sha256=fit['commit_sha256'],test_commit_sha256=test['commit_sha256'],
                    fit_performed=fit['metadata'].get('fit_performed'),fit_origin=fit['metadata'].get('artifact_origin','not_recorded'),
                    fit_metadata=fit['metadata'],execution_profile=binding['execution_profile'],head_shape=binding['head_shape'],config=binding.get('config'),
                    comparison_scope=_scope(job),paper_delta=None,per_channel_metrics_status='aggregate_only_not_recorded')
                for key in ('run_identity','checkpoint_sha256','model_config_sha256','cache_identity',
                            'view_identity','scaler_identity','case_order_identity','metric_protocol'):
                    common[key] = binding[key]
                metrics.extend(dict(common,**value) for value in values)
                row.update(status='complete',sample_count=expected['samples'],element_count=expected['elements'],
                    channel_pair_count=expected.get('pairs'),channels=channels,expected_coverage=meta['expected_coverage'],
                    actual_coverage=meta['actual_coverage'],independent_cache_coverage=expected,test_commit_sha256=test['commit_sha256'])
            except (OSError,ValueError,KeyError,TypeError,StopIteration) as exc:
                row.update(status='rejected',reason=str(exc))
            rows.append(row)
    for category in ('missing','excluded','extension'):
        for item in plan.get(category,[]):
            diagnostics.append(dict(item,category=category))
            if category!='extension':
                rows.append(dict(task=item.get('kind'),dataset=item.get('dataset_id'),group_id=item.get('group_id'),
                                 source_id=item.get('source_id'),
                                 status=category,reason=item.get('reason',item.get('reasons',category))))
    protocols = _read(Path(__file__).parents[1]/'SOURCE_AND_PROTOCOLS.json')
    result = dict(schema=SCHEMA,plan_identity=plan['plan_identity'],run_identity=context['checkpoint_expected']['run_identity'],
        checkpoint_sha256=execution['checkpoint_sha256'],cache_identity=execution['cache_identity'],
        counts=dict(Counter(r['status'] for r in rows)),metrics=metrics,coverage=rows,diagnostics=diagnostics,
        source_and_protocols=protocols,validation='committed artifacts and independently verified cache TEST coverage')
    directory = safe_relative(run,'results')
    with run_lock(directory):
        exports = {'metrics.csv':_csv(METRIC_FIELDS,metrics),'coverage.csv':_csv(COVERAGE_FIELDS,rows),
            'summary.txt':f"Verified TEST jobs: {sum(r['status']=='complete' for r in rows)}\n"+
                f"Coverage statuses: {json.dumps(result['counts'],sort_keys=True)}\n"+
                'Per-job times not recorded. No paper baseline or direct delta supplied.\n'+
                'See summary.json for source bindings, protocols, coverage and diagnostics.\n'}
        for name,content in exports.items(): _publish_text(safe_relative(directory,name),content)
        result['exports'] = {name:dict(sha256=sha256_file(directory/name)) for name in exports}
        publish_json(safe_relative(directory,'summary.json'),result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--plan',required=True,type=Path)
    parser.add_argument('--context',required=True,type=Path)
    args = parser.parse_args(argv)
    result = collect(args.run,_read(args.plan),_read(args.context))
    print(json.dumps(dict(schema=result['schema'],counts=result['counts'],results=str(args.run/'results')),sort_keys=True))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
