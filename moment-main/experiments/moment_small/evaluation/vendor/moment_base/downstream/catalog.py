"""Metadata-only downstream planning; no numerical/model imports or execution."""
import json
from pathlib import Path
import re

from moment_base.common import fingerprint

IMPUTATION = {'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'electricity', 'weather'}
FREQUENCIES = {'yearly': 6, 'quarterly': 8, 'monthly': 18}


def _job(group, kind, **kwargs):
    value = dict(group_id=group['group_id'], dataset_id=group['dataset_id'], kind=kind, **kwargs)
    value['job_id'] = kind + '-' + fingerprint(value)
    return value


def _estimate(cache, group, jobs, d_model):
    # Conservative raw-geometry disk allowance, not a memory/performance promise.
    # Sum metadata only; never materialize cases, channels or dataset examples.
    points = pairs = 0
    for ref in group['records']:
        record = cache.record(ref)
        channels = len(record['channel_ids'])
        points += max(512, record['time_stop'] - record['time_start']) * channels
        pairs += channels
    total = 0
    for job in jobs:
        if job['kind'] in {'long_forecast', 'short_forecast'}:
            horizon = job['horizon']
            total += points * horizon * 4 + (64*d_model+1)*horizon*4*12
        elif job['kind'] == 'classification':
            # Embeddings + serialized SVC allowance; SVC RAM can still exhaust.
            total += pairs*d_model*4*4 + pairs*64
        else:
            total += points*32 + (8*d_model+8)*4*12
    return total


def plan_jobs(cache, cfg):
    """Return groups/jobs plus separate excluded/missing/extension diagnostics.

    cfg accepts the frozen downstream config and optional extension_group_ids,
    model_d_model (768 default). Exact cache group IDs are the scheduling unit.
    Extensions require explicit exact-group selection; user exclusions cannot
    be opted back in. Estimates cover retained payloads with head-state margin,
    not an upper bound on allocator/RAM demand or unlimited interruption debris.
    """
    fixed = dict(workers=5, nested_workers=0, group_by='dataset', long_forecast_channels='all')
    for name, value in fixed.items():
        if name in cfg and (cfg[name] != value or isinstance(cfg[name], bool)):
            raise ValueError('Unsupported execution override: ' + name)
    d_model = cfg.get('model_d_model', 768)
    if type(d_model) is not int or d_model <= 0:
        raise ValueError('Invalid model_d_model')
    selected = cfg.get('extension_group_ids', [])
    if not isinstance(selected, list) or any(not isinstance(x, str) for x in selected):
        raise ValueError('extension_group_ids must be explicit IDs')
    selected = set(selected)
    catalog = json.loads((Path(__file__).parents[1]/'configs'/'catalog.json').read_text(encoding='utf-8'))
    frozen = catalog['classification']
    long_ids = {Path(f).stem for f in catalog['long_forecast']['files']}
    class_ids = set(frozen['ucr'] + frozen['uea'])
    excluded_ids = set(frozen['excluded_by_user'])
    rows = sorted(cache.manifest['groups'], key=lambda g: g['group_id'])
    if len({g['group_id'] for g in rows}) != len(rows):
        raise ValueError('Duplicate cache group')
    if selected - {g['group_id'] for g in rows}:
        raise ValueError('Unknown selected extension group')
    result = dict(schema='moment-downstream-plan-v1', cache_identity=cache.identity,
                  groups=[], jobs=[], excluded=[], missing=[], extension=[],
                  resource_policy=dict(workers=5, nested_workers=0, loader_workers=0,
                                       cpu_threads=1, gpu_chunk=64, prefetch=0),
                  disclosures=[catalog['long_forecast']['extension'],
                               'Disk estimates use raw metadata with margin; allocation failures remain explicit.'])
    by_dataset = {}
    for g in rows:
        by_dataset.setdefault(g['dataset_id'], []).append(g)
    for g in rows:
        name, kind, gid = g['dataset_id'], g['kind'], g['group_id']
        base = dict(group_id=gid, dataset_id=name)
        jobs = []
        exclusions = g['plan'].get('excluded', [])
        view = {'classification': 'classification', 'anomaly': 'reconstruction',
                'long_forecast': 'forecast', 'monash': 'short_forecast'}.get(kind)
        reasons = [e for e in exclusions if view in e.get('views', [])]
        if kind == 'classification' and name in excluded_ids:
            reasons.append(dict(reason='User excluded UEA dataset'))
        if reasons:
            result['excluded'].append(dict(base, status='excluded', reasons=reasons))
            continue
        short = name in {f'{source}_{freq}_dataset' for source in ('m3', 'm4') for freq in FREQUENCIES}
        is_extension = ((kind == 'classification' and name not in class_ids)
                        or (kind == 'anomaly' and g.get('family', name) != 'KDD21'))
        if is_extension:
            result['extension'].append(dict(base, status='selected' if gid in selected else 'not-selected',
                                            reason='Outside frozen default downstream catalog'))
            if gid not in selected:
                continue
        if kind == 'classification':
            jobs.append(_job(g, kind, mode='svm'))
        elif kind == 'long_forecast' and name in long_ids:
            horizons = [24, 36, 48, 60] if name == 'national_illness' else [96, 192, 336, 720]
            jobs.extend(_job(g, kind, horizon=h, epochs=10 if name == 'national_illness' else 5) for h in horizons)
            if name in IMPUTATION:
                jobs.extend(_job(g, 'imputation', mode=mode, mask_rate=rate)
                            for mode in ('zero-shot', 'linear-probe') for rate in (.125, .25, .375, .5))
        elif kind == 'monash' and short:
            jobs.append(_job(g, 'short_forecast', horizon=FREQUENCIES[name.split('_')[1]]))
            if name.startswith('m4_'):
                result['extension'].append(dict(base, status='selected', reason='Approved M4 source to unseen40% M4 evaluation'))
        elif kind == 'anomaly':
            jobs.extend(_job(g, kind, mode=mode) for mode in ('zero-shot', 'linear-probe'))
        if not jobs:
            continue  # Other pretraining sources have no approved downstream task.
        missing_views = sorted({('forecast' if j['kind']=='long_forecast' else
                                 'reconstruction' if j['kind']=='anomaly' else j['kind'])
                                for j in jobs} - set(g['views']))
        if missing_views or g['plan'].get('missing'):
            result['missing'].append(dict(base, status='missing', views=missing_views,
                                          reasons=g['plan'].get('missing', [])))
            continue
        deps = []
        if short and name.startswith('m3_'):
            source_name = 'm4_' + name[3:]
            sources = by_dataset.get(source_name, [])
            if len(sources) > 1:
                raise ValueError('Ambiguous M4 source group: ' + source_name)
            source_gid = sources[0]['group_id'] if sources else 'missing:' + source_name
            source = dict(group_id=source_gid, dataset_id=source_name)
            source_job = _job(source, 'short_forecast', horizon=jobs[0]['horizon'])
            jobs[0].update(source_job_id=source_job['job_id'], source_group_id=source_gid,
                           source_dataset_id=source_name)
            deps.append(source_gid)
        item = dict(base, jobs=jobs, depends_on=deps,
                    estimated_bytes=_estimate(cache, g, jobs, d_model))
        result['groups'].append(item); result['jobs'].extend(jobs)
    expected = [(n, 'classification') for n in sorted(class_ids-excluded_ids)]
    expected += [(n, 'long_forecast') for n in sorted(long_ids)]
    expected += [(f'{source}_{freq}_dataset', 'short_forecast') for source in ('m3','m4') for freq in FREQUENCIES]
    for name, kind in expected:
        if name not in by_dataset:
            result['missing'].append(dict(dataset_id=name, kind=kind, status='missing', reason='Not present in committed cache'))
    present_kdd = set()
    for g in rows:
        if g['kind'] == 'anomaly' and g.get('family') == 'KDD21':
            match = re.match(r'(\d{3})_', g['dataset_id'])
            if match:
                present_kdd.add(int(match[1]))
    for number in catalog['anomaly']['included_ids']:
        if number not in present_kdd:
            result['missing'].append(dict(family='KDD21', public_id=number, kind='anomaly',
                                          status='missing', reason='Not present in committed cache'))
    for item in cache.manifest.get('coverage', {}).get('missing_branches', []):
        result['missing'].append(dict(item, status='missing'))
    result['plan_identity'] = fingerprint(result)
    return result
