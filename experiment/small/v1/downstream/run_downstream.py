"""Plan/run/collect frozen-backbone downstream tasks from the completed VQ run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
V1 = HERE.parent
sys.path.insert(0, str(HERE/'vendor'))
sys.path.insert(0, str(HERE))

from moment_base.common import _no_links, fingerprint, publish_json
from checkpoint_adapter import prepare_context


def worker_pythonpath(inherited):
    # Workers start with cwd=vendor, not this script's directory. sys.path edits
    # in the controller are process-local, so export adapter imports explicitly.
    roots = [str(HERE), str(HERE/'vendor')]
    for item in str(inherited or '').split(os.pathsep):
        if item and item not in roots: roots.append(item)
    return os.pathsep.join(roots)


def is_excluded(dataset_id):
    return str(dataset_id).replace('\\','/').rsplit('/',1)[-1].casefold() in {'facedetection','insectwingbeat'}


def exclude_user_datasets(plan, cache_groups):
    """Hard exclusion before launching any dataset worker or reading TEST rows."""
    result = dict(plan)
    groups = [group for group in plan['groups'] if not is_excluded(group['dataset_id'])]
    diagnostics = {item['group_id']:dict(item) for item in plan.get('excluded',[]) if 'group_id' in item}
    for group in [*plan['groups'], *cache_groups]:
        if is_excluded(group['dataset_id']):
            diagnostics[group['group_id']] = dict(group_id=group['group_id'],dataset_id=group['dataset_id'],
                status='excluded',reasons=[dict(reason='User excluded both fine-tuning and TEST')])
    result.update(groups=groups,jobs=[job for group in groups for job in group['jobs']],
                  excluded=list(diagnostics.values()),
                  extension=[item for item in plan.get('extension',[]) if not is_excluded(item.get('dataset_id',''))],
                  missing=[item for item in plan.get('missing',[]) if not is_excluded(item.get('dataset_id',''))],
                  user_excluded_datasets=['FaceDetection','InsectWingBeat'])
    result.pop('plan_identity',None)
    result['plan_identity'] = fingerprint(result)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['plan','all','test-only','collect'],nargs='?',default='all')
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,default=V1/'runs/vq-vae-small-v1-epoch1-01/checkpoint_final.pt')
    p.add_argument('--small-config',type=Path,default=V1/'configs/model_small.json')
    p.add_argument('--output-name',default='downstream-01')
    p.add_argument('--device',default='cuda:0')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if (not re.fullmatch(r'downstream-[A-Za-z0-9_-]{1,80}',args.output_name)
            or args.output_name.endswith('-')):
        raise ValueError('output-name must be downstream- followed by letters/digits/underscore/hyphen')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    os.environ['PYTHONPATH'] = worker_pythonpath(os.environ.get('PYTHONPATH',''))
    from moment_base.data.cache import open_cache
    from moment_base.downstream.catalog import plan_jobs
    checkpoint = _no_links(args.checkpoint.resolve())
    output = _no_links(checkpoint.parent/args.output_name)
    with open_cache(args.cache.resolve()) as cache:
        context = prepare_context(V1,checkpoint,cache,output,args.device,small_config=args.small_config)
        cfg = json.loads((HERE/'vendor/moment_base/configs/downstream.json').read_text(encoding='utf-8'))
        cfg['model_d_model'] = context['model_config']['d_model']
        plan = exclude_user_datasets(plan_jobs(cache,cfg),cache.manifest['groups'])
    output.mkdir(parents=True,exist_ok=True)
    owner = output/'source-binding.json'
    owner_value = dict(schema='small-v1-downstream-output-v1',
                       checkpoint_sha256=context['vq_checkpoint_sha256'],
                       plan_identity=plan['plan_identity'],context=context)
    if owner.exists() and json.loads(owner.read_text(encoding='utf-8')) != owner_value:
        raise ValueError('Existing downstream output belongs to another checkpoint/config/plan')
    publish_json(owner,owner_value)
    publish_json(output/'plan.json',plan)
    publish_json(output/'context.json',context)
    print(json.dumps(dict(event='downstream_plan',operation=args.operation,
          checkpoint=str(checkpoint),output=str(output),jobs=len(plan['jobs']),groups=len(plan['groups']),
          excluded=plan['excluded'],missing_count=len(plan['missing']),
          protocol='frozen VQ/MoE backbone; forecast/reconstruction head linear-probe; classification TRAIN-only SVM CV'),
          ensure_ascii=False),flush=True)
    if args.operation == 'plan':return 0
    if not plan['jobs']:raise ValueError('No downstream jobs were found in this shared cache')
    if args.operation in {'all','test-only'}:
        from moment_base.downstream.run_parallel import coordinate
        from moment_base.scripts.run import pool_signals
        with pool_signals():
            coordinate(plan,context,output/'downstream-state',stage='test-only' if args.operation=='test-only' else 'all')
    from moment_base.downstream.collect import collect
    result = collect(output,plan,context)
    print(json.dumps(dict(event='downstream_collected',counts=result['counts'],
                          results=str(output/'results')),ensure_ascii=False),flush=True)
    if args.operation != 'collect' and any(row.get('job_id') and row.get('status') != 'complete'
                                         for row in result['coverage']):
        return 3
    return 0


if __name__=='__main__':raise SystemExit(main())
