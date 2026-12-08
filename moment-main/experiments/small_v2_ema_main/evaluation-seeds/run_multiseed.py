"""Five independent evaluation seeds, one complete 21-job suite per process."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode=True
from eval_common import HERE,load_checkpoint
from moment_base.common import _no_links,publish_json,write_new_json,source_manifest
from moment_base.downstream.run_parallel import Lease,worker_environment,check_disk

DEFAULT_SEEDS=(13,14,15,16,17)

def validate_seeds(seeds):
    seeds=tuple(seeds)
    if len(seeds)!=5 or len(set(seeds))!=5 or any(type(s) is not int or not 0<=s<2**32 for s in seeds):
        raise ValueError('Supply exactly five distinct integer seeds in [0, 2**32)')
    return seeds

def main(argv=None):
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('check','all','collect'))
    parser.add_argument('--seeds',nargs='+',type=int,default=DEFAULT_SEEDS)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args(argv)
    seeds=validate_seeds(args.seeds)
    os.environ.update(worker_environment())
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1')
    import torch
    import sklearn
    from checkpoint_adapter import prepare_context
    from moment_base.data.cache import open_cache
    from selected_plan import build_plan
    from seed_policy import evaluation_seed
    output=_no_links(args.output)
    with open_cache(_no_links(args.cache)) as cache:
        payload=load_checkpoint(cache,args.checkpoint)
        with evaluation_seed(seeds[0]):
            first=prepare_context(payload,args.checkpoint,cache,output/f'seed-{seeds[0]}',args.device,evaluation_seed=seeds[0])
            plan=build_plan(cache,first['model_config'])
        if len(plan['jobs'])!=21:raise ValueError('The complete selected suite must contain 21 main jobs')
        context=dict(cache_root=str(_no_links(args.cache)),checkpoint=str(_no_links(args.checkpoint)),device=args.device,
            checkpoint_sha256=payload['checkpoint_sha256'],cache_identity=cache.identity,repo=first['repo'],
            pretraining_seed=payload['binding'].get('seed',13),selected_epoch=payload['epoch'])
        binding=dict(schema='ema-main-downstream-five-seed-suite-v1',evaluation_seeds=list(seeds),context=context,
            jobs_per_seed=21,total_jobs=105,evaluation_source=source_manifest(HERE),
            seed_protocol='one frozen pretrained checkpoint; seed-dependent downstream head fit; fixed SVM CV and zero-shot')
        with Lease(output/'controller.lock') as lease:
            path=output/'source-binding.json'
            if path.exists():
                if json.loads(path.read_text(encoding='utf-8'))!=binding:raise ValueError('Suite output belongs to another checkpoint/seed/source binding')
            else:write_new_json(path,binding)
            publish_json(output/'suite-plan.json',dict(seeds=list(seeds),jobs_per_seed=21,total_jobs=105,
                dataset_workers_per_seed=1,concurrent_seed_workers=5,selected_plan=plan))
            if args.operation=='check':
                if args.device.startswith('cuda') and not torch.cuda.is_available():raise ValueError('CUDA is unavailable')
                from model_adapter import build_native
                from moment_base.model import strict_load
                model=build_native(Path(context['repo']),first['model_config'],'reconstruction')
                strict_load(model,payload['model'])
                check_disk(output,5*sum(g['estimated_bytes'] for g in plan['groups']))
                print(json.dumps(dict(event='preflight_passed',seeds=list(seeds),jobs_per_seed=21,total_jobs=105,
                    parameters=sum(p.numel() for p in model.parameters()),checkpoint_sha256=payload['checkpoint_sha256'],
                    selected_epoch=payload['epoch'],device=args.device,sklearn=sklearn.__version__)),flush=True)
                return 0
            completion=dict(seeds=list(seeds),operation=args.operation,
                checkpoint_sha256=payload['checkpoint_sha256'],cache_identity=cache.identity,total_jobs=105)
            publish_json(output/'completion.json',dict(completion,status='running'))
            try:
                from multiseed import run_seeds
                # Collect uses the same isolated workers and inherited lease,
                # but invokes only current FIT/TEST verification and export.
                pool=run_seeds(context,output,seeds=seeds,lease_fd=lease.fd,operation=args.operation)
                publish_json(output/'process-results.json',pool)
                from aggregate import aggregate_suite
                summary=aggregate_suite(output,seeds=seeds,strict=False)
                records=pool.get('records',[])
                processes_ok=(pool.get('counts')=={'process_succeeded':5} and len(records)==5
                    and {r.get('seed') for r in records}==set(seeds)
                    and all(r.get('status')=='process_succeeded' and r.get('exit_code')==0 for r in records))
                success=processes_ok and summary.get('status')=='complete'
                status='complete' if success else 'failed'
                publish_json(output/'completion.json',dict(completion,status=status,
                    summary_status=summary.get('status'),process_counts=pool.get('counts',{})))
                if success:
                    for seed in seeds:(output/f'seed-{seed}'/'eval.status').write_text('complete\n')
                print(json.dumps(dict(event='multiseed_collected',status=status,summary_status=summary.get('status'),
                    process_counts=pool.get('counts',{}),output=str(output/'results'))),flush=True)
                return 0 if success else 3
            except BaseException as exc:
                publish_json(output/'completion.json',dict(completion,status='failed',
                    error=dict(type=type(exc).__name__,message=str(exc))))
                raise

if __name__=='__main__':raise SystemExit(main())
