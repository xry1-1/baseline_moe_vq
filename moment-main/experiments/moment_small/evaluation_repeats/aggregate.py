"""Validate the original result and four repeats, then export five-run statistics."""
import argparse
from contextlib import contextmanager
import csv
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import statistics
import time
from uuid import uuid4

SEEDS=(13,14,15,16,17)


def run_dir(base,seed):
    return Path(base)/('selected-best-01' if seed==13 else f'selected-best-repeat-seed{seed}-01')


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def _key(row):return row['job_id'],row['metric']


def _csv_matches(value,expected):
    if expected is None:return value==''
    if isinstance(expected,(dict,list)):
        return json.loads(value)==expected
    if isinstance(expected,bool):return value==str(expected)
    if isinstance(expected,(int,float)):return float(value)==expected
    return value==expected


def read_run(folder,seed,expected_jobs=21):
    folder=Path(folder);results=folder/'results'
    summary=json.loads((results/'summary.json').read_text(encoding='utf-8'))
    if summary['counts']!={'complete':expected_jobs}:
        raise ValueError(f'{folder.name}: not all {expected_jobs} jobs complete')
    for name in ['metrics.csv','coverage.csv']:
        if digest(results/name)!=summary['exports'][name]['sha256']:
            raise ValueError(f'{folder.name}: {name} SHA checksum mismatch')
    with (results/'metrics.csv').open(encoding='utf-8-sig',newline='') as f:csv_rows=list(csv.DictReader(f))
    with (results/'coverage.csv').open(encoding='utf-8-sig',newline='') as f:coverage=list(csv.DictReader(f))
    metrics=summary['metrics']
    if expected_jobs==21 and len(metrics)!=75:raise ValueError('Expected exactly75 metric records for21 selected jobs')
    if len(coverage)!=expected_jobs or any(r['status']!='complete' for r in coverage):
        raise ValueError('Invalid coverage completion')
    metric_map={_key(r):r for r in metrics}
    if len(metric_map)!=len(metrics) or len(csv_rows)!=len(metrics) or len({_key(r) for r in csv_rows})!=len(metrics):
        raise ValueError('Duplicate or incomplete metrics')
    if {r['job_id'] for r in metrics}!={r['job_id'] for r in coverage}:
        raise ValueError('Coverage/metric job set differs')
    required={'long_forecast':{'mse','mae'},'classification':{'accuracy'},
        'anomaly':{'mse','mae','adjbestf1','raucroc','raucpr','vusroc','vuspr','keoghscore'}}
    for job in coverage:
        entries=[r for r in metrics if r['job_id']==job['job_id']]
        if job['task'] not in required or {r['metric'] for r in entries}!=required[job['task']]:
            raise ValueError('Missing or unsupported task metrics')
    summary_coverage={r['job_id']:r for r in summary['coverage']}
    for row in coverage:
        if any(not _csv_matches(v,summary_coverage[row['job_id']].get(k)) for k,v in row.items()):
            raise ValueError('Coverage CSV/summary differ')
        if not (json.loads(row['expected_coverage'])==json.loads(row['actual_coverage'])==json.loads(row['independent_cache_coverage'])):
            raise ValueError('Expected/actual/independent cache coverage differ')
    for row in csv_rows:
        expected=metric_map[_key(row)]
        if any(not _csv_matches(v,expected.get(k)) for k,v in row.items()):
            raise ValueError('Metric CSV/summary differ')
    if seed!=13:
        owner=json.loads((folder/'source-binding.json').read_text(encoding='utf-8'))
        if owner['context'].get('evaluation_seed')!=seed:raise ValueError('Output belongs to a different evaluation seed')
    for row in metrics:
        if row['split']!='test' or row['checkpoint_sha256']!=summary['checkpoint_sha256'] or row['cache_identity']!=summary['cache_identity']:
            raise ValueError('Metric source identity differs from summary')
        value=row['value']
        if value is not None and (not isinstance(value,(int,float)) or not math.isfinite(value)):
            raise ValueError('Nonfinite metric value')
        if value is None and not (row['metric']=='keoghscore' and row['metric_status']=='not_computed_by_reference_entry'):
            raise ValueError('Unexpected missing metric')
        config=row.get('config')
        if config is not None and config.get('seed')!=seed:raise ValueError('Head config uses the wrong seed')
        if seed!=13 and row['task']=='classification' and row['execution_profile'].get('evaluation_seed')!=seed:
            raise ValueError('Classification repeat seed not recorded')
    return dict(folder=str(folder),seed=seed,metrics=metrics,csv_rows=csv_rows,summary=summary,
        metrics_sha256=digest(results/'metrics.csv'),coverage_sha256=digest(results/'coverage.csv'))


def _same_protocol(reference,other):
    keys=('task','dataset','group_id','horizon','mode','mask_rate','metric','metric_status','units',
          'sample_count','element_count','channel_pair_count','channels','split','checkpoint_sha256','cache_identity',
          'model_config_sha256','view_identity','scaler_identity','case_order_identity','head_shape','metric_protocol')
    for key in keys:
        if reference.get(key)!=other.get(key):raise ValueError(f'Five-run protocol differs: {key}')
    for name in ['config','execution_profile']:
        a=dict(reference.get(name) or {});b=dict(other.get(name) or {})
        for x in ['seed','evaluation_seed']:a.pop(x,None);b.pop(x,None)
        if a!=b:raise ValueError(f'Five-run protocol differs: {name}')


def _atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+path.name+'.'+uuid4().hex+'.tmp')
    try:
        with temporary.open('w',encoding='utf-8',newline='') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(temporary,path)
    finally:temporary.unlink(missing_ok=True)


def _table(path,fields,rows):
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    _atomic(path,stream.getvalue())


@contextmanager
def series_lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as handle:
        if os.name=='posix':
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX)
        else:
            import msvcrt
            # Windows permits locking beyond EOF. Do not initialize a marker
            # byte before locking: another writer may already hold that byte.
            deadline=time.monotonic()+120
            while True:
                try:handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1);break
                except OSError:
                    if time.monotonic()>=deadline:raise TimeoutError('Five-run aggregate lock is busy')
                    time.sleep(.2)
        yield


def aggregate(base):
    base=Path(base).resolve();target=base/'selected-best-five-runs-01/results'
    with series_lock(target.parent/'aggregate.lock'):
        original=read_run(run_dir(base,13),13)
        reference={_key(r):r for r in original['metrics']}
        complete=[original];progress=[dict(seed=13,status='complete',output=original['folder'],reason='')]
        for seed in SEEDS[1:]:
            folder=run_dir(base,seed)
            if not (folder/'results/summary.json').exists():
                state=(folder/'eval.status').read_text().strip() if (folder/'eval.status').exists() else 'pending'
                progress.append(dict(seed=seed,status=state,output=str(folder),reason='Awaiting complete verified results'))
                continue
            try:
                summary=json.loads((folder/'results/summary.json').read_text())
                if summary.get('counts')!={'complete':21}:
                    progress.append(dict(seed=seed,status='incomplete',output=str(folder),reason=str(summary.get('counts'))));continue
                result=read_run(folder,seed)
                if {_key(r) for r in result['metrics']}!=set(reference):raise ValueError('Repeat task/metric set differs')
                for row in result['metrics']:_same_protocol(reference[_key(row)],row)
                complete.append(result);progress.append(dict(seed=seed,status='complete',output=str(folder),reason=''))
            except (ValueError,KeyError,OSError,TypeError) as error:
                progress.append(dict(seed=seed,status='rejected',output=str(folder),reason=str(error)))
        full=len(complete)==5
        status='complete' if full else 'invalid' if any(r['status']=='rejected' for r in progress) else 'partial'
        maps=[{_key(r):r for r in run['metrics']} for run in complete]
        stats=[]
        for row in original['metrics']:
            numbers=[m[_key(row)]['value'] for m in maps if m[_key(row)]['value'] is not None]
            scope='deterministic_same_checkpoint' if row['task']=='classification' or row.get('mode')=='zero-shot' else 'downstream_head_seed'
            record={k:row.get(k) for k in ('job_id','task','dataset','horizon','mode','metric','units')}
            record.update(n_runs=len(numbers),n_expected=5,mean=None,std_sample=None,median=None,min=None,max=None,
                status='awaiting_five_complete_runs',randomness_scope=scope,checkpoint_sha256=row['checkpoint_sha256'])
            if row['value'] is None:record['status']='not_computed_by_reference_entry'
            elif full:
                record.update(mean=math.fsum(numbers)/5,std_sample=statistics.stdev(numbers),median=statistics.median(numbers),
                    min=min(numbers),max=max(numbers),status='complete')
            stats.append(record)
        long=[]
        for run in complete:
            for row in run['csv_rows']:long.append(dict(row,seed=run['seed'],source_output=run['folder']))
        _table(target/'runs.csv',('seed','status','output','reason'),progress)
        _table(target/'metrics_all_runs.csv',('seed','source_output',*original['csv_rows'][0].keys()),long)
        _table(target/'metrics_stats.csv',tuple(stats[0].keys()),stats)
        result=dict(schema='moment-main-small-five-downstream-runs-v1',status=status,completed_runs=len(complete),expected_runs=5,
            seeds=list(SEEDS),checkpoint_sha256=original['summary']['checkpoint_sha256'],cache_identity=original['summary']['cache_identity'],
            jobs_per_run=21,metrics_per_run=len(reference),progress=progress,
            statistics='mean and sample standard deviation (ddof=1) only after five verified runs; Keogh stays undefined',
            scope='One pretrained checkpoint; downstream head training seeds vary. SVM and zero-shot stay deterministic.',
            sources=[{k:r[k] for k in ['seed','folder','metrics_sha256','coverage_sha256']} for r in complete])
        _atomic(target/'summary.json',json.dumps(result,indent=2,allow_nan=False)+'\n')
        _atomic(target/'summary.txt',f'Status: {status}\nVerified runs: {len(complete)}/5\nSeeds: 13,14,15,16,17\nSame pretrained checkpoint; downstream head seed variability.\n')
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--check-only',action='store_true');parser.add_argument('--checkpoint',type=Path)
    args=parser.parse_args()
    if args.check_only:
        original=read_run(run_dir(args.base,13),13)
        if args.checkpoint and digest(args.checkpoint)!=original['summary']['checkpoint_sha256']:
            raise ValueError('Checkpoint changed since original test; keep the original weights for all five runs')
        print(json.dumps(dict(event='original_verified',jobs=21,seed=13,checkpoint_sha256=original['summary']['checkpoint_sha256'])))
    else:
        result=aggregate(args.base);print(json.dumps(dict(event='five_runs_aggregate',status=result['status'],completed_runs=result['completed_runs'])))
        if result['status']=='invalid':return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
