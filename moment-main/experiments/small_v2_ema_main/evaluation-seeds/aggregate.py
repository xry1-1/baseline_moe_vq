"""Verify and aggregate complete downstream runs of one frozen checkpoint.

Each seed contributes the same 21 task jobs, never a different dataset subset.
Per-seed exports remain untouched. Formal mean and sample standard deviation
are reported only when every requested seed supplies a finite metric value.
"""
from collections import Counter
import csv
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
from statistics import fmean,stdev
from uuid import uuid4

DEFAULT_SEEDS=(13,14,15,16,17)
SCHEMA='ema-main-downstream-multiseed-collection-v1'
METRIC_FIELDS=('job_id','task','dataset','group_id','horizon','mode','mask_rate',
    'channel','channels','split','metric_family','metric','value','metric_status',
    'sample_count','element_count','channel_pair_count','units','seconds','time_status',
    'run_identity','checkpoint_sha256','model_config_sha256','cache_identity',
    'view_identity','scaler_identity','case_order_identity','metric_protocol',
    'source_job_id','source_dataset_id','source_fit_commit_sha256','fit_commit_sha256',
    'test_commit_sha256','fit_performed','fit_origin','comparison_scope','paper_delta',
    'per_channel_metrics_status','metric_reference','execution_profile','head_shape','config','fit_metadata')
COVERAGE_FIELDS=('job_id','task','dataset','group_id','source_id','status','reason','sample_count',
    'element_count','channel_pair_count','channels','expected_coverage','actual_coverage',
    'independent_cache_coverage','test_commit_sha256')
STAT_FIELDS=('task','dataset','horizon','mode','mask_rate','split','metric_family','metric','units',
    'n_expected','n_valid','mean','sample_std','min','max','missing_seeds','unavailable_seeds',
    'status','source_metric_statuses','checkpoint_sha256','cache_identity')
ANOMALIES=('135_UCR_Anomaly_InternalBleeding16_1200_4187_4199',
    '027_UCR_Anomaly_DISTORTEDInternalBleeding16_1200_4187_4199',
    '034_UCR_Anomaly_DISTORTEDInternalBleeding6_1500_3474_3629')


def _jobs():
    rows=[]
    for dataset in ('ETTh1','ETTm1','weather'):
        for horizon in (96,192,336,720):
            rows.append(('long_forecast',dataset,horizon,'linear-probe',('mse','mae')))
    for dataset in ('PenDigits','GunPoint','ArticularyWordRecognition'):
        rows.append(('classification',dataset,None,'svm',('accuracy',)))
    for dataset in ANOMALIES:
        for mode in ('zero-shot','linear-probe'):
            rows.append(('anomaly',dataset,None,mode,
                ('mse','mae','adjbestf1','raucroc','raucpr','vusroc','vuspr','keoghscore')))
    return rows


EXPECTED_JOBS=tuple(_jobs())
EXPECTED_METRICS=tuple((task,dataset,str(horizon) if horizon is not None else '',mode,metric,'test')
    for task,dataset,horizon,mode,metrics in EXPECTED_JOBS for metric in metrics)
EXPECTED_METRIC_SET=frozenset(EXPECTED_METRICS)
EXPECTED_JOB_SET=frozenset(row[:4] for row in EXPECTED_JOBS)


def _path(path):
    path=Path(os.path.abspath(path))
    for item in (path,*path.parents):
        if item.is_symlink() or (hasattr(item,'is_junction') and item.is_junction()):
            raise ValueError('Linked aggregation artifact path is forbidden')
    return path


def _pairs(pairs):
    value={}
    for key,item in pairs:
        if key in value:raise ValueError(f'Duplicate JSON key: {key}')
        value[key]=item
    return value


def _finite(value):
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('Nonfinite JSON metric or metadata')
    if isinstance(value,dict):
        for item in value.values():_finite(item)
    elif isinstance(value,list):
        for item in value:_finite(item)


def _json(path):
    value=json.loads(_path(path).read_text(encoding='utf-8-sig'),object_pairs_hook=_pairs)
    if not isinstance(value,dict):raise ValueError('Expected JSON object')
    _finite(value)
    return value


def _object(text,name):
    try:value=json.loads(text,object_pairs_hook=_pairs)
    except (TypeError,json.JSONDecodeError) as exc:raise ValueError(f'Invalid {name} JSON field') from exc
    if not isinstance(value,dict):raise ValueError(f'{name} must be an object')
    _finite(value)
    return value


def _render(value):
    if isinstance(value,(dict,list)):return json.dumps(value,ensure_ascii=True,sort_keys=True,allow_nan=False)
    return '' if value is None else str(value)


def _csv(path,fields):
    with _path(path).open(encoding='utf-8-sig',newline='') as handle:
        reader=csv.DictReader(handle)
        if reader.fieldnames!=list(fields):raise ValueError(f'CSV columns differ from moment-small-main: {path.name}')
        rows=list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError('Malformed CSV row width')
    return rows


def _row_key(row):
    return tuple(row[key] for key in ('task','dataset','horizon','mode','metric','split'))


def _check_seed(value,seed,name):
    candidates=[]
    for obj in (value,value.get('context',{}),value.get('context',{}).get('model_config',{})):
        if not isinstance(obj,dict):continue
        candidates.extend(obj[key] for key in ('evaluation_seed','seed') if key in obj)
    if not candidates or any(type(v) is not int or v!=seed for v in candidates):
        raise ValueError(f'{name} evaluation seed differs from seed-{seed}')


def _identity(source,completion,summary):
    context=source.get('context',{})
    if not isinstance(context,dict):raise ValueError('Source binding context must be an object')
    checkpoint=summary.get('checkpoint_sha256');cache=summary.get('cache_identity')
    if not isinstance(checkpoint,str) or not checkpoint or not isinstance(cache,str) or not cache:
        raise ValueError('Missing checkpoint/cache identity')
    for obj in (context,completion,context.get('checkpoint_expected',{})):
        if not isinstance(obj,dict):raise ValueError('Invalid checkpoint identity binding')
        for key,expected in (('checkpoint_sha256',checkpoint),('cache_identity',cache)):
            if key in obj and obj[key]!=expected:raise ValueError('Checkpoint/cache identity mismatch')
    if context.get('checkpoint_sha256')!=checkpoint or completion.get('checkpoint_sha256')!=checkpoint:
        raise ValueError('Checkpoint identity is not bound to source and completion records')
    return checkpoint,cache


def _compare_export(rows,declared,fields,name):
    if not isinstance(declared,list) or len(rows)!=len(declared):raise ValueError(f'{name} row count differs from summary')
    # Compare every exported field, including the preserved JSON metadata.
    for actual,expected in zip(rows,declared):
        if not isinstance(expected,dict) or any(actual[field]!=_render(expected.get(field)) for field in fields):
            raise ValueError(f'{name} CSV differs from summary contents')


def _validate_metric_set(rows,seed,identity):
    if len(rows)!=75:raise ValueError('A complete seed must contain exactly 75 metric rows')
    mapped={};by_job={}
    for row in rows:
        key=_row_key(row)
        if key in mapped:raise ValueError('Duplicate metric key within one seed')
        if key not in EXPECTED_METRIC_SET:raise ValueError('Metric does not belong to the selected 21 tasks')
        if (row['checkpoint_sha256'],row['cache_identity'])!=identity:
            raise ValueError('Metric checkpoint/cache identity differs')
        if not row['job_id']:raise ValueError('Missing metric job ID')
        semantic=(row['task'],row['dataset'],int(row['horizon']) if row['horizon'] else None,row['mode'])
        if row['job_id'] in by_job and by_job[row['job_id']]!=semantic:
            raise ValueError('One job ID refers to different selected tasks')
        by_job[row['job_id']]=semantic
        if row['mask_rate']:raise ValueError('Selected suite has no imputation mask-rate jobs')
        if row['value']:
            try:value=float(row['value'])
            except ValueError as exc:raise ValueError('Nonnumeric metric value') from exc
            if not math.isfinite(value):raise ValueError('Nonfinite metric value')
            if row['metric'] in {'accuracy','adjbestf1','raucroc','raucpr','vusroc','vuspr'} and not 0<=value<=1:
                raise ValueError('Detection/classification metric outside 0–1')
        elif not row['metric_status'] or row['metric_status'] in {'defined','finite_reference_value'}:
            raise ValueError('Unavailable metric needs an explicit source status')
        if row['task']!='classification':
            config=_object(row['config'],'config')
            if config.get('seed')!=seed:raise ValueError('Task configuration seed differs from evaluation seed')
        mapped[key]=row
    if set(mapped)!=EXPECTED_METRIC_SET or len(by_job)!=21 or set(by_job.values())!=EXPECTED_JOB_SET:
        raise ValueError('Seed does not cover all 21 selected jobs/75 metrics')
    return mapped,by_job


def _validate_coverage(rows,by_job):
    if len(rows)!=21 or len({row['job_id'] for row in rows})!=21 or {row['job_id'] for row in rows}!=set(by_job):
        raise ValueError('Coverage does not contain exactly the 21 metric jobs')
    for row in rows:
        task,dataset,_,_=by_job[row['job_id']]
        if row['task']!=task or row['dataset']!=dataset or row['status']!='complete':
            raise ValueError('Coverage task or completion status differs')
        expected=_object(row['expected_coverage'],'expected_coverage')
        if (expected!=_object(row['actual_coverage'],'actual_coverage') or
                expected!=_object(row['independent_cache_coverage'],'independent_cache_coverage')):
            raise ValueError('Expected, actual and independent cache coverage differ')
        for key,cov in (('sample_count','samples'),('element_count','elements')):
            if not row[key].isdigit() or int(row[key])!=expected.get(cov) or int(row[key])<=0:
                raise ValueError('Coverage denominators differ from the committed target')


def _load_seed(root,seed):
    folder=_path(root/f'seed-{seed}')
    completion_path=folder/'completion.json'
    if not completion_path.is_file():return dict(seed=seed,status='pending',reason='No complete per-seed commit')
    completion=_json(completion_path)
    _check_seed(completion,seed,'Completion')
    if completion.get('status')!='complete':
        return dict(seed=seed,status='failed' if completion.get('status')=='failed' else 'pending',
                    reason='Per-seed completion is '+str(completion.get('status')))
    if completion.get('counts')!={'complete':21} or completion.get('logical_jobs',21)!=21:
        raise ValueError('Completion record does not prove exactly 21 selected jobs')
    source=_json(folder/'source-binding.json');summary=_json(folder/'results/summary.json')
    _check_seed(source,seed,'Source binding')
    if summary.get('schema')!='moment-downstream-collection-v1' or summary.get('counts')!={'complete':21}:
        raise ValueError('Summary does not prove all 21 jobs complete')
    identity=_identity(source,completion,summary)
    for name in ('metrics.csv','coverage.csv'):
        digest=sha256(_path(folder/'results'/name).read_bytes()).hexdigest()
        if summary.get('exports',{}).get(name,{}).get('sha256')!=digest:
            raise ValueError(f'{name} checksum/hash differs from summary export')
    metrics=_csv(folder/'results/metrics.csv',METRIC_FIELDS)
    coverage=_csv(folder/'results/coverage.csv',COVERAGE_FIELDS)
    _compare_export(metrics,summary.get('metrics'),METRIC_FIELDS,'Metrics')
    _compare_export(coverage,summary.get('coverage'),COVERAGE_FIELDS,'Coverage')
    mapped,by_job=_validate_metric_set(metrics,seed,identity)
    _validate_coverage(coverage,by_job)
    return dict(seed=seed,status='complete',identity=identity,source=source,metrics=metrics,coverage=coverage,mapped=mapped)


def _metadata(row):
    fields=('group_id','channel','channels','sample_count','element_count','channel_pair_count','metric_family',
        'units','scaler_identity','case_order_identity','metric_protocol','head_shape')
    result={key:row[key] for key in fields}
    # Anomaly MaskedDataset fingerprints include cfg.seed even when rate=None
    # and all points are visible. Cache + exact case/mask/scaler coverage above
    # still pins identical data. Other task views must match byte-for-byte.
    if row['task']!='anomaly':result['view_identity']=row['view_identity']
    return result


def _suite_anchor(root,seeds):
    for name in ('suite-binding.json','source-binding.json'):
        path=root/name
        if path.is_file():
            value=_json(path)
            if 'evaluation_seeds' in value and value['evaluation_seeds']!=list(seeds):
                raise ValueError('Suite seed list differs from requested seeds')
            context=value.get('context',value)
            if not isinstance(context,dict):raise ValueError('Invalid suite context anchor')
            return context,value.get('evaluation_source')
    return {},None


def _publish(path,raw):
    path=_path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+path.name+'.'+uuid4().hex+'.tmp')
    try:
        with temporary.open('xb') as handle:handle.write(raw);handle.flush();os.fsync(handle.fileno())
        os.replace(temporary,path)
    finally:temporary.unlink(missing_ok=True)


def _write_csv(path,fields,rows):
    out=io.StringIO(newline='');writer=csv.DictWriter(out,fieldnames=fields)
    writer.writeheader()
    for row in rows:writer.writerow({field:_render(row.get(field)) for field in fields})
    _publish(path,out.getvalue().encode('utf-8'))


def aggregate_suite(root,seeds=DEFAULT_SEEDS,strict=False):
    """Export verified complete seeds and a 75-row aligned statistical table.

    Running/incomplete seeds are pending and do not enter formal statistics.
    Malformed or inconsistent seeds are rejected; ``strict=True`` raises on a
    rejected/failed seed instead of publishing an incomplete collection.
    """
    root=_path(root);seeds=tuple(seeds)
    if len(seeds)<2 or len(set(seeds))!=len(seeds) or any(type(s) is not int or s<0 for s in seeds):
        raise ValueError('Supply at least two distinct nonnegative integer evaluation seeds')
    anchor,source_anchor=_suite_anchor(root,seeds)
    accepted=[];states=[];identity=None;reference=None
    for seed in seeds:
        try:
            value=_load_seed(root,seed)
            if value['status']=='complete':
                current=value['identity']
                if identity is not None and current!=identity:raise ValueError('Cross-seed checkpoint/cache identity differs')
                for key,expected in zip(('checkpoint_sha256','cache_identity'),current):
                    if key in anchor and anchor[key]!=expected:raise ValueError('Seed identity differs from the suite checkpoint/cache anchor')
                current_source=value['source'].get('evaluation_source')
                if source_anchor is not None and current_source!=source_anchor:
                    raise ValueError('Per-seed evaluation source differs from suite source binding')
                base_views=value['source'].get('context',{}).get('base_view_identities')
                if base_views is not None and (not isinstance(base_views,dict) or not base_views):
                    raise ValueError('Invalid underlying cache view identities')
                if 'base_view_identities' in anchor and base_views!=anchor['base_view_identities']:
                    raise ValueError('Underlying cache views differ from suite source binding')
                if reference is not None:
                    if current_source!=reference['source'].get('evaluation_source'):
                        raise ValueError('Cross-seed evaluation source differs')
                    if base_views!=reference['source'].get('context',{}).get('base_view_identities'):
                        raise ValueError('Cross-seed underlying cache view identities differ')
                    for key,row in value['mapped'].items():
                        if _metadata(row)!=_metadata(reference['mapped'][key]):
                            raise ValueError('Cross-seed task data/scaler/coverage/protocol differs')
                identity=current
                reference=reference or value
                accepted.append(value)
            elif strict and value['status']=='failed':
                raise ValueError(value['reason'])
            states.append({key:value[key] for key in ('seed','status','reason') if key in value})
        except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
            if strict:raise ValueError(f'seed-{seed}: {exc}') from exc
            states.append(dict(seed=seed,status='rejected',reason=str(exc)))
    table=[];lookup={item['seed']:item['mapped'] for item in accepted}
    for key in EXPECTED_METRICS:
        entries={seed:lookup[seed][key] for seed in seeds if seed in lookup}
        available={seed:float(row['value']) for seed,row in entries.items() if row['value']!=''}
        template=next(iter(entries.values()),None)
        complete=len(available)==len(seeds)
        missing=[seed for seed in seeds if seed not in entries]
        unavailable=[seed for seed,row in entries.items() if row['value']=='']
        status=('complete' if complete else 'not_computed' if len(entries)==len(seeds) and not available
                and key[4]=='keoghscore' and all('not_computed' in r['metric_status'] for r in entries.values())
                else 'incomplete' if missing else 'unavailable')
        task,dataset,horizon,mode,metric,split=key
        values=list(available.values())
        table.append(dict(task=task,dataset=dataset,horizon=horizon,mode=mode,mask_rate='',split=split,
            metric_family=template['metric_family'] if template else task,metric=metric,
            units=template['units'] if template else '',n_expected=len(seeds),n_valid=len(available),
            mean=fmean(values) if complete else None,sample_std=stdev(values) if complete else None,
            min=min(values) if complete else None,max=max(values) if complete else None,
            missing_seeds=missing,unavailable_seeds=unavailable,status=status,
            source_metric_statuses={str(seed):row['metric_status'] for seed,row in entries.items()},
            checkpoint_sha256=identity[0] if identity else anchor.get('checkpoint_sha256'),
            cache_identity=identity[1] if identity else anchor.get('cache_identity')))
    counts=dict(Counter(row['status'] for row in states))
    complete_seeds=[row['seed'] for row in states if row['status']=='complete']
    status='complete' if len(complete_seeds)==len(seeds) else 'failed' if any(row['status'] in {'failed','rejected'} for row in states) else 'incomplete'
    result=dict(schema=SCHEMA,status=status,evaluation_seeds=list(seeds),counts=counts,seeds=states,
        complete_seeds=complete_seeds,pending_seeds=[r['seed'] for r in states if r['status']=='pending'],
        rejected_seeds=[r['seed'] for r in states if r['status']=='rejected'],
        failed_seeds=[r['seed'] for r in states if r['status']=='failed'],
        expected_jobs=len(seeds)*21,complete_jobs=len(accepted)*21,
        metric_rows=sum(len(r['metrics']) for r in accepted),statistic_rows=len(table),
        statistic_statuses=dict(Counter(row['status'] for row in table)),
        checkpoint_sha256=identity[0] if identity else anchor.get('checkpoint_sha256'),
        cache_identity=identity[1] if identity else anchor.get('cache_identity'),
        statistics=dict(scope='downstream fitting seeds of one frozen pretrained checkpoint',
            standard_deviation='sample standard deviation; ddof=1',
            completeness='mean/std/min/max require finite values from every requested seed',
            unavailable='source nulls stay unavailable; not substituted with zero',
            deterministic_tasks='Fixed TRAIN-only SVM folds and frozen zero-shot paths can have zero seed variance',
            anomaly_views='MaskedDataset identity includes evaluation seed; same underlying cache, scaler and exact case/mask coverage required'))
    directory=_path(root/'results');owner=directory/'AGGREGATE_OWNER.json'
    ownership=dict(schema=SCHEMA,evaluation_seeds=list(seeds))
    if owner.exists():
        if _json(owner)!=ownership:raise ValueError('Aggregation output belongs to another seed suite')
    elif directory.exists() and any(directory.iterdir()):
        raise ValueError('Refusing to overwrite an unowned aggregate results directory')
    else:_publish(owner,(json.dumps(ownership,sort_keys=True)+'\n').encode())
    all_metrics=[dict(row,evaluation_seed=item['seed']) for item in accepted for row in item['metrics']]
    all_coverage=[dict(row,evaluation_seed=item['seed']) for item in accepted for row in item['coverage']]
    _write_csv(directory/'metrics_all_seeds.csv',(*METRIC_FIELDS,'evaluation_seed'),all_metrics)
    _write_csv(directory/'coverage_all_seeds.csv',(*COVERAGE_FIELDS,'evaluation_seed'),all_coverage)
    _write_csv(directory/'metrics_mean_std.csv',STAT_FIELDS,table)
    result['exports']={name:dict(sha256=sha256((directory/name).read_bytes()).hexdigest()) for name in
        ('metrics_all_seeds.csv','coverage_all_seeds.csv','metrics_mean_std.csv')}
    _publish(directory/'summary.json',(json.dumps(result,ensure_ascii=True,indent=2,allow_nan=False)+'\n').encode('utf-8'))
    return result
