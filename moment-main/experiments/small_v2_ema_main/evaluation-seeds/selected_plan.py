"""Same nine datasets and 21 jobs; one serial suite per evaluation seed."""
import json
from eval_common import VENDOR,select_groups
from moment_base.common import fingerprint

DEFAULT_HORIZONS=(96,192,336,720)

def build_plan(cache,config,selected=None,horizons=DEFAULT_HORIZONS):
    from moment_base.downstream.catalog import _job,_estimate
    from moment_base.downstream.forecast import settings
    from moment_base.downstream.classification import excluded
    selected=select_groups(cache) if selected is None else list(selected)
    horizons=tuple(horizons)
    if not horizons or len(set(horizons))!=len(horizons) or any(type(h) is not int or h not in DEFAULT_HORIZONS for h in horizons):
        raise ValueError('Forecast horizons must be distinct members of 96/192/336/720')
    if not selected or len({g['group_id'] for g in selected})!=len(selected):raise ValueError('Distinct dataset groups required')
    views={'long_forecast':'forecast','classification':'classification','anomaly':'reconstruction'}
    groups=[]
    for group in selected:
        kind=group['kind'];view=views[kind]
        if (view not in group['views'] or group['plan'].get('missing')
                or any(view in x.get('views',()) for x in group['plan'].get('excluded',()))
                or (kind=='classification' and excluded(group['dataset_id']))):
            raise ValueError(f"Dataset has no eligible protocol: {group['dataset_id']}")
        if kind=='long_forecast':jobs=[_job(group,kind,horizon=h,epochs=settings(kind,group['dataset_id'],h)['epochs']) for h in horizons]
        elif kind=='classification':jobs=[_job(group,kind,mode='svm')]
        else:jobs=[_job(group,kind,mode=m) for m in ['zero-shot','linear-probe']]
        groups.append(dict(group_id=group['group_id'],dataset_id=group['dataset_id'],jobs=jobs,depends_on=[],
            estimated_bytes=_estimate(cache,group,jobs,config['d_model'])))
    protocol=json.loads((VENDOR/'moment_base/configs/downstream.json').read_text(encoding='utf-8'))
    value=dict(schema='moment-downstream-plan-v1',cache_identity=cache.identity,groups=groups,
        jobs=[j for g in groups for j in g['jobs']],excluded=[],missing=[],extension=[],
        resource_policy=dict(workers=1,nested_workers=0,loader_workers=0,cpu_threads=1,gpu_chunk=64,prefetch=0),
        disclosures=[protocol['protocol_extension'],'Evaluation covers the explicitly selected datasets.'])
    value['plan_identity']=fingerprint(value)
    return value
