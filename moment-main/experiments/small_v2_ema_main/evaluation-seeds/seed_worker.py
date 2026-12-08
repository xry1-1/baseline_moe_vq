"""One evaluation seed, the complete serial 21-job selected suite."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

sys.dont_write_bytecode=True
from eval_common import HERE,load_checkpoint
from moment_base.common import _no_links,fingerprint,publish_json,write_new_json,source_manifest
from moment_base.downstream.run_parallel import Lease,check_disk,worker_environment

def emit(event,**fields):print(json.dumps(dict(event=event,**fields),ensure_ascii=False,allow_nan=False),flush=True)

def run_serial(cache,plan,context,output):
    from model_adapter import job_route
    from moment_base.downstream.worker import prepare_execution,run_group,verify_group_result
    from moment_base.downstream.collect import collect
    from moment_base.scripts.run import pool_signals
    check_disk(output,sum(g['estimated_bytes'] for g in plan['groups']))
    execution=prepare_execution(plan,context)
    invocation=uuid4().hex
    folder=output/'downstream-state'/invocation;folder.mkdir(parents=True)
    write_new_json(folder/'plan.json',plan);write_new_json(folder/'execution.json',execution)
    live=dict(context,cache=cache)
    with pool_signals():
        for group in plan['groups']:
            key=fingerprint(dict(group_id=group['group_id']))
            result_path=folder/(key+'.result.json')
            request=dict(schema='moment-downstream-request-v1',invocation=invocation,stage='all',
                result=str(result_path),group=group,context=context,execution_mode='serial')
            write_new_json(folder/(key+'.request.json'),request)
            check_disk(output,group['estimated_bytes'])
            emit('downstream_group_start',dataset=group['dataset_id'],jobs=len(group['jobs']))
            with job_route(group['jobs'][0],context['model_config']):result=run_group(group,live)
            result['execution_profile']['outer_workers']=1
            verify_group_result(group,result,Path(context['jobs_root']),execution['expected_bindings'])
            result['request_identity']=fingerprint(request);write_new_json(result_path,result)
            emit('downstream_group_complete',dataset=group['dataset_id'],status=result['status'],counts=result['counts'],
                failures=[j for j in result['jobs'] if j['status']!='complete'])
            partial=collect(output,plan,context)
            emit('downstream_metrics_saved',counts=partial['counts'],results=str(output/'results'))

def main(argv=None):
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('plan','all','collect'))
    parser.add_argument('--seed',required=True,type=int)
    parser.add_argument('--cache',required=True,type=Path)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--suite-lease-fd',type=int)
    parser.add_argument('--suite-lease-path',type=Path)
    args=parser.parse_args(argv)
    if not 0<=args.seed<2**32:parser.error('Seed must be in [0, 2**32)')
    os.environ.update(worker_environment())
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1')
    lease_fd=None
    if args.suite_lease_fd is not None:
        from multiseed import inherit_suite_lease
        lease_fd=inherit_suite_lease(args.suite_lease_fd,args.suite_lease_path)
    try:
        import torch
        import sklearn
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        from checkpoint_adapter import prepare_context
        from seed_policy import evaluation_seed
        from selected_plan import build_plan
        from moment_base.data.cache import open_cache
        from moment_base.downstream.collect import collect
        output=_no_links(args.output)
        with evaluation_seed(args.seed),open_cache(_no_links(args.cache)) as cache:
            payload=load_checkpoint(cache,args.checkpoint)
            context=prepare_context(payload,args.checkpoint,cache,output,args.device,evaluation_seed=args.seed)
            plan=build_plan(cache,context['model_config'])
            with Lease(output/'operation.lock'):
                owner=dict(schema='ema-main-downstream-single-seed-output-v1',evaluation_seed=args.seed,
                    context=context,plan_identity=plan['plan_identity'],evaluation_source=source_manifest(HERE))
                path=output/'source-binding.json'
                if path.exists():
                    if json.loads(path.read_text(encoding='utf-8'))!=owner:raise ValueError('Seed output belongs to another binding')
                else:write_new_json(path,owner)
                publish_json(output/'plan.json',plan);publish_json(output/'context.json',context)
                emit('downstream_plan',operation=args.operation,output=str(output),jobs=len(plan['jobs']),groups=len(plan['groups']),
                    checkpoint=str(args.checkpoint),selected_epoch=payload['epoch'],checkpoint_sha256=payload['checkpoint_sha256'])
                if args.operation=='plan':
                    from model_adapter import build_native
                    from moment_base.model import strict_load
                    model=build_native(Path(context['repo']),context['model_config'],'reconstruction')
                    strict_load(model,payload['model'])
                    emit('preflight_passed',parameters=sum(p.numel() for p in model.parameters()),sklearn=sklearn.__version__,device=args.device)
                    return 0
                completion=dict(
                    evaluation_seed=args.seed,checkpoint_sha256=payload['checkpoint_sha256'],cache_identity=cache.identity,
                    selected_epoch=payload['epoch'],logical_jobs=21,operation=args.operation)
                # Invalidate an earlier success only after owning this seed's
                # lock and confirming its binding. A failed current attempt
                # must not leave an old complete snapshot authoritative.
                publish_json(output/'completion.json',dict(completion,status='running',counts={}))
                try:
                    if args.operation=='all':run_serial(cache,plan,context,output)
                    result=collect(output,plan,context)
                    emit('downstream_collected',counts=result['counts'],results=str(output/'results'))
                    success=result['counts']=={'complete':21} and len(result['coverage'])==21
                    publish_json(output/'completion.json',dict(completion,status='complete' if success else 'failed',
                        counts=result['counts']))
                    return 0 if success else 3
                except BaseException as exc:
                    publish_json(output/'completion.json',dict(completion,status='failed',counts={},
                        error=dict(type=type(exc).__name__,message=str(exc))))
                    raise
    finally:
        if lease_fd is not None:os.close(lease_fd)

if __name__=='__main__':raise SystemExit(main())
