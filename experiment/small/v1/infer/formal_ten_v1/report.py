"""Export validated full-TEST summaries without changing native inference files."""
import csv
import io
import json
import math
import os
from pathlib import Path
import uuid


def _atomic(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    temporary = path.parent / ('.' + path.name + '-' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name != 'nt':
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _csv(path, rows, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    _atomic(path, stream.getvalue().encode('utf-8-sig'))


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _reject_constant(token):
    raise ValueError('nonfinite JSON constant: ' + token)


def _validate(summary, item, method, protocol):
    if not isinstance(summary, dict):
        raise ValueError('summary must be a JSON object')
    expected = dict(job=item['job'], method=method, test_cases=item['test_cases'],
                    source_fit_sha256=item['source_fit_sha256'], frozen_tensors_equal=True,
                    **{key: protocol[key] for key in ('checkpoint_sha256', 'config', 'code_identity')})
    if 'cache_identity' in protocol:
        expected['cache_identity'] = protocol['cache_identity']
    for key, value in expected.items():
        if key not in summary or summary[key] != value:
            raise ValueError('summary mismatch: ' + key)
    if summary['frozen_tensors_equal'] is not True or type(summary['test_cases']) is not int:
        raise ValueError('invalid frozen flag or test_cases type')
    cursor = summary.get('cursor')
    if type(cursor) is not int or not 0 <= cursor <= item['test_cases']:
        raise ValueError('invalid cursor')
    status = summary.get('status')
    if status not in ('complete', 'interrupted', 'smoke_complete', 'in_progress'):
        raise ValueError('unknown summary status')
    if status != 'complete':
        return None
    if cursor != item['test_cases']:
        raise ValueError('complete summary does not cover full TEST')
    metrics, totals = summary.get('metrics'), summary.get('totals')
    if not isinstance(metrics, dict) or not metrics or not isinstance(totals, dict):
        raise ValueError('missing metrics or totals')
    for key, value in metrics.items():
        if value is not None and not _finite(value):
            raise ValueError('metric must be finite or null: ' + key)
        if value is not None and ((key in ('mse', 'mae', 'smape') and value < 0)
                                  or (key == 'accuracy' and not 0 <= value <= 1)):
            raise ValueError('metric outside valid range: ' + key)
    required = {'classification': ('accuracy',), 'long_forecast': ('mse', 'mae', 'smape'),
                'imputation': ('mse', 'mae')}.get(item['job']['kind'], ())
    if any(not _finite(metrics.get(key)) for key in required):
        raise ValueError('missing or nonfinite required task metrics')
    count = totals.get('count')
    if type(count) is not int or count <= 0:
        raise ValueError('completed totals.count must be a positive integer')
    if 'test_elements' in item and count != item['test_elements']:
        raise ValueError('totals.count differs from protocol test_elements')
    if item['job']['kind'] == 'classification':
        correct = totals.get('correct')
        if count != item['test_cases'] or type(correct) is not int or not 0 <= correct <= count:
            raise ValueError('invalid classification count/correct')
        if not math.isclose(metrics['accuracy'], correct / count, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('classification accuracy disagrees with totals')
    result = dict(metrics)
    for key in ('count', 'correct'):
        if key in totals:
            value = totals[key]
            if type(value) is not int or value < 0 or (key == 'correct' and value > count):
                raise ValueError('invalid totals.' + key)
            if key in metrics and (type(metrics[key]) is not int or metrics[key] != value):
                raise ValueError('metric and totals disagree: ' + key)
            result[key] = value
    return result


def export_results(output: Path, protocol: dict) -> dict:
    """Atomically refresh three reports; incomplete and invalid groups stay pending."""
    output = Path(output)
    rows, completed, pending, invalid, by_job = [], [], [], [], {}
    metadata = ['model', 'inference_method', 'task', 'dataset', 'mode', 'horizon', 'mask_rate', 'job_id',
                'status', 'completed_cases', 'test_cases', 'frozen_tensors_equal', 'checkpoint_sha256', 'source_fit_sha256', 'code_identity']
    for item in protocol['selected']:
        job = item['job']
        job_id = job['job_id']
        if not isinstance(job_id, str) or Path(job_id).name != job_id or job_id in ('.', '..'):
            raise ValueError('invalid protocol job_id')
        if type(item['test_cases']) is not int or item['test_cases'] <= 0:
            raise ValueError('protocol test_cases must be positive integers')
        for method in protocol['methods']:
            if method not in ('static', 'jitrl'):
                raise ValueError('unknown protocol method')
            group = dict(job_id=job_id, method=method, dataset=job['dataset_id'])
            path = output / 'jobs' / job_id / method / 'summary.json'
            if not path.exists():
                pending.append(dict(group, reason='missing_summary'))
                continue
            try:
                summary = json.loads(path.read_text(encoding='utf-8'), parse_constant=_reject_constant)
                metrics = _validate(summary, item, method, protocol)
                if metrics is None:
                    pending.append(dict(group, reason=summary['status'], cursor=summary['cursor']))
                    continue
                if set(metrics).intersection(metadata):
                    raise ValueError('metric collides with report metadata')
            except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
                invalid.append(dict(group, path=str(path), reason=str(error)))
                pending.append(dict(group, reason='invalid_summary'))
                continue
            row = dict(model='VQ-VAE-small+MoE', inference_method=method, task=job['kind'],
                       dataset=job['dataset_id'], mode=job.get('mode', ''), horizon=job.get('horizon', ''),
                       mask_rate=job.get('mask_rate', ''), job_id=job_id, status='complete',
                       completed_cases=summary['cursor'], test_cases=item['test_cases'], frozen_tensors_equal=True,
                       **{key: summary[key] for key in ('checkpoint_sha256', 'source_fit_sha256', 'code_identity')})
            row.update(metrics)
            rows.append(row)
            completed.append(group)
            by_job.setdefault(job_id, {})[method] = row
    pairs = []
    pair_metadata = ['job_id', 'task', 'dataset', 'mode', 'horizon', 'mask_rate', 'test_cases']
    pair_fields = pair_metadata + [f'{method}_{metric}' for metric in ('count', 'correct', 'mse', 'mae', 'smape', 'accuracy')
                                   for method in ('static', 'jitrl')] + [f'{metric}_improvement_pct' for metric in ('mse', 'mae', 'smape')] + ['accuracy_change_pp']
    for methods in by_job.values():
        if not all(method in methods for method in ('static', 'jitrl')):
            continue
        static, jitrl = methods['static'], methods['jitrl']
        if static['count'] != jitrl['count']:
            invalid.append(dict(job_id=static['job_id'], method='comparison', reason='paired metric counts differ'))
            continue
        pair = {key: static[key] for key in pair_metadata}
        for metric in ('count', 'correct', 'mse', 'mae', 'smape', 'accuracy'):
            for method in ('static', 'jitrl'):
                pair[f'{method}_{metric}'] = methods[method].get(metric)
        for metric in ('mse', 'mae', 'smape', 'accuracy'):
            baseline, adapted = static.get(metric), jitrl.get(metric)
            change = None
            if baseline is not None and adapted is not None:
                change = (adapted - baseline) * 100 if metric == 'accuracy' else (baseline - adapted) / baseline * 100 if baseline else None
            pair['accuracy_change_pp' if metric == 'accuracy' else metric + '_improvement_pct'] = change if change is not None and _finite(change) else None
        pairs.append(pair)
    report = dict(schema='jitrl-vq-formal-status-v1', expected_evaluations=len(protocol['selected']) * len(protocol['methods']),
                  completed_evaluations=len(rows), pending_evaluations=len(pending), expected_jobs=len(protocol['selected']),
                  completed_jobs=len(pairs), all_complete=not pending and not invalid, has_errors=bool(invalid),
                  completed=completed, pending=pending, invalid_summaries=invalid)
    metric_fields = sorted({key for row in rows for key in row if key not in metadata})
    _csv(output / 'completed_metrics.csv', rows, metadata + metric_fields)
    _csv(output / 'comparison.csv', pairs, pair_fields)
    _atomic(output / 'formal_status.json', (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))
    return report
