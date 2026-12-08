"""Manual offline prepare/pretrain/resume/downstream/collect commands."""
from contextlib import contextmanager
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import uuid

from moment_base import common


def read_json(path):
    value=json.loads(common._no_links(Path(path)).read_text(encoding='utf-8'))
    if not isinstance(value,dict): raise ValueError('Expected JSON object')
    return value


def run_path(name):
    if (not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}',name)
            or name.endswith('.') or name.split('.')[0].upper() in common._RESERVED):
        raise ValueError('Unsafe run name')
    return common._no_links(common.SOURCE_ROOT/'runs'/name)


def owner(run):
    expected=dict(schema='moment-base-paper-run-owner-v1',tool='moment_base',run_name=run.name)
    if read_json(run/'OWNER.json')!=expected: raise ValueError('Unknown run ownership')


def open_run(project,name,*,resume=False):
    run=run_path(name)
    if run.exists():
        if not resume: raise FileExistsError('Existing run requires explicit resume; choose a new name')
        owner(run)
    elif resume: raise FileNotFoundError('Resume requires an existing owned run')
    return common.RunPaths(Path(project),name).run


def format_event(event):
    if event.get('event')!='training':
        human=dict(event)
        if 'epoch' in human:
            human['epoch_index']=human.pop('epoch');human['epoch_number']=human['epoch_index']+1
        return json.dumps(human,sort_keys=True,ensure_ascii=True,allow_nan=False)
    def number(key):
        value=event.get(key)
        return 'unknown' if value is None else f'{value:.8g}'
    epoch=(f"epoch_index={event['epoch']} epoch_number={event['epoch']+1} " if 'epoch' in event else '')
    return (epoch+f"step={event['step']} current_step_loss={number('current_step_loss')} "
            f"window_loss={number('window_loss')} recent_window_count={event['window_count']} "
            f"mean_step_seconds={number('window_mean_seconds')} "
            f"estimated_total_update_seconds={number('estimated_total_update_seconds')} (updates-only) "
            f"estimated_total_seconds={number('estimated_total_seconds')} (active-pretraining-only) "
            f"unknown_overheads={','.join(event['unknown_overheads']) or 'none'} "
            'downstream_ETA=unknown downtime=excluded crash_tail=unknown')


@contextmanager
def run_logger(run):
    run=common._no_links(Path(run));owner(run)
    folder=common.safe_relative(run,'logs');folder.mkdir(exist_ok=True)
    token=uuid.uuid4().hex
    with (folder/(token+'.jsonl')).open('x',encoding='utf-8') as raw, (folder/(token+'.log')).open('x',encoding='utf-8') as human:
        def log(event):
            raw.write(json.dumps(event,sort_keys=True,ensure_ascii=True,allow_nan=False)+'\n');raw.flush()
            text=format_event(event);human.write(text+'\n');human.flush();print(text,flush=True)
        yield log


def preflight(args,*,gpu=False,pool=False):
    """Read-only capability/disk check; no allocations, downloads or dependency installs."""
    if pool and os.name!='posix': raise RuntimeError('Production five-worker pipeline requires POSIX; Windows fixtures only')
    if sys.version_info<(3,11): raise RuntimeError('Python >=3.11 required')
    root=common._no_links(args.project)
    if not root.is_dir(): raise FileNotFoundError(root)
    disk=shutil.disk_usage(root)
    if disk.free<1024**3: raise OSError('Less than 1 GiB free; reserve required')
    versions={name:importlib.metadata.version(name) for name in ('torch','transformers','numpy','scikit-learn','joblib')}
    info=dict(event='preflight',python=sys.version.split()[0],versions=versions,free_disk_bytes=disk.free,
              quota='filesystem free bytes only; user/project quota unverified',gpu_memory_fit='unverified',
              production_reference=dict(python='3.11',torch='2.0.1',transformers='4.33.3'))
    if gpu:
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('CUDA with BF16 support required; no CPU scientific fallback')
        info.update(cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),
                    device_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    return info


def requested_execution(args,run):
    """Rebuild plan/expected binding from owned RUN and explicit inputs, never execution.json."""
    from moment_base.data.cache import open_cache
    from moment_base.downstream.catalog import plan_jobs
    from moment_base.model import load_model_config
    from moment_base.pretraining.train import _source_identity
    owner(run);record=read_json(run/'RUN.json');settings=record['settings']
    cfg=load_model_config(args.model)
    if record.get('schema')!='moment-base-paper-run-v1': raise ValueError('Run schema mismatch')
    if record['run_identity']!=common.fingerprint(dict(schema='moment-base-paper-run-v1',settings=settings)):
        raise ValueError('Run identity mismatch')
    native_hash=common.fingerprint(common.source_manifest(args.repo/'momentfm'))
    expected_model=dict(source_sha256=native_hash,model_config_sha256=common.fingerprint(cfg),parameter_count=cfg['expected_parameter_count'])
    if settings['model']!=expected_model or settings['source_sha256']!=_source_identity():
        raise ValueError('Requested native/model/source identity mismatch')
    train_cfg=read_json(common.SOURCE_ROOT/'configs/pretrain.json');train_cfg.update(num_workers=5,prefetch_factor=2)
    if settings['config']!=train_cfg: raise ValueError('Requested training settings mismatch')
    with open_cache(args.cache) as cache:
        if cache.identity!=record['cache_identity'] or settings['cache_identity']!=cache.identity:
            raise ValueError('Requested cache identity mismatch')
        for split in ('train','val'):
            ds=cache.dataset('pretrain',split)
            if ds.identity!=settings[split+'_view_identity'] or len(ds)!=settings[split+'_samples']:
                raise ValueError('Requested view identity mismatch')
        plan=plan_jobs(cache,read_json(common.SOURCE_ROOT/'configs/downstream.json'))
    context=dict(cache_root=str(args.cache),repo=str(args.repo),research_repo=str(args.research_repo),
                 model_config=cfg,pretrain_run=str(run),jobs_root=str(run/'jobs'),device='cuda',
                 checkpoint_expected={k:record[k] for k in ('run_identity','settings','cache_identity')})
    return plan,context


def pipeline(prepare,train,verify,downstream,collect):
    """A returned training state never substitutes for an independently committed final."""
    prepare();state=train()
    if state['phase']!='finished' or state.get('interrupted'):
        return dict(phase=state['phase'],interrupted=True)
    verify();downstream();return collect()


def release_training_resources(context):
    """Release unused parent reservations before CUDA children, not live tensors.

    Called after the pretrain function and its model/optimizer scope returned.
    This does not guarantee capacity for the unchanged five-worker workload.
    """
    if str(context['device']).split(':',1)[0]!='cuda':return
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_initialized():torch.cuda.empty_cache()


@contextmanager
def pool_signals():
    """Make controller termination unwind owned-child cleanup, then restore handlers."""
    previous={sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
    def interrupted(signum,frame):
        if signum==signal.SIGINT:raise KeyboardInterrupt
        raise SystemExit(128+signum)
    try:
        for sig in previous:signal.signal(sig,interrupted)
        yield
    finally:
        for sig,handler in previous.items():signal.signal(sig,handler)


def status(name):
    """Read-only status of committed pretraining; collection is separately hash-checked."""
    run=run_path(name)
    if not run.exists(): return dict(status='missing',run=str(run)),2
    owner(run)
    if not (run/'RUN.json').is_file(): return dict(status='uninitialized',run=str(run)),2
    from moment_base.recovery.checkpoints import load_checkpoint
    record=read_json(run/'RUN.json')
    expected={k:record[k] for k in ('run_identity','settings','cache_identity')}
    if record['run_identity']!=common.fingerprint(dict(schema='moment-base-paper-run-v1',settings=record['settings'])):
        raise ValueError('Run identity mismatch')
    try:state=load_checkpoint(run,expected)
    except ValueError as exc:
        if str(exc)!='No verified committed checkpoint':raise
        return dict(status='uncommitted',run=str(run),reason=str(exc)),2
    result=dict(status='committed',run=str(run),phase=state['phase'],kind=state['kind'],
                epoch_index=state['epoch'],completed_epochs=state['epoch']+int(state['phase'] in {'epoch_complete','finished'}),
                step=state['global_step'],consumed_samples_in_epoch=state['consumed_samples_in_epoch'])
    summary=run/'results/summary.json'
    if summary.exists():
        value=read_json(summary)
        valid=(value.get('run_identity')==record['run_identity'] and
               value.get('checkpoint_sha256')==state['_recovery']['checkpoint_sha256'] and
               all(common.sha256_file(common.safe_relative(run/'results',k))==v['sha256'] for k,v in value['exports'].items()))
        result['collection']=dict(export_hashes_verified=valid,counts=value['counts'],
                                  scope='snapshot only; run collect to independently rescan current jobs')
    return result,0


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['prepare','pretrain','resume','downstream','test-only','collect','run-all','status'])
    p.add_argument('--project',type=Path,help='PROJECT root; shared cache is PROJECT/experiments/shared_data')
    p.add_argument('--source-root',type=Path,help='read-only raw corpus root')
    p.add_argument('--repo',type=Path,help='read-only native MOMENT repository')
    p.add_argument('--research-repo',type=Path,help='read-only pinned research metric repository')
    p.add_argument('--cache',type=Path,help='committed cache version directory')
    p.add_argument('--run-name')
    p.add_argument('--model',choices=['paper_base','paper_small'],default='paper_base')
    p.add_argument('--resume',action='store_true',help='run-all only: explicitly continue this owned run')
    return p


def main(argv=None):
    p=parser();args=p.parse_args(argv);op=args.operation
    if args.resume and op!='run-all': p.error('--resume is only for run-all; use resume command for training alone')
    required=['run_name'] if op=='status' else ['project']
    if op not in {'status','prepare'}: required+=['repo','run_name']
    if op in {'downstream','test-only','collect','run-all'}:required+=['research_repo']
    if op in {'pretrain','resume','downstream','test-only','collect'}:required+=['cache']
    if op=='prepare' or (op=='run-all' and args.cache is None):required+=['source_root']
    for field in required:
        if getattr(args,field) is None:p.error('--'+field.replace('_','-')+' is required')
    for field in ('project','source_root','repo','research_repo','cache'):
        if getattr(args,field) is not None:setattr(args,field,common._no_links(getattr(args,field).absolute()))
    if op=='status':
        result,code=status(args.run_name);print(json.dumps(result,sort_keys=True));return code
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    if op=='prepare':
        from moment_base.data.prepare import prepare_cache
        print(json.dumps(preflight(args),sort_keys=True))
        print(str(prepare_cache(args.source_root,args.project/'experiments/shared_data',{})));return 0
    run=run_path(args.run_name)
    resume=op=='resume' or (op=='run-all' and args.resume)
    # Check ownership/existence before expensive preflight or cache mutations.
    if op in {'pretrain','resume','run-all'}:
        if run.exists() and not resume:raise FileExistsError('Existing run requires explicit resume')
        if resume:owner(run)
    else:owner(run)
    info=preflight(args,gpu=op not in {'collect'},pool=op in {'run-all','downstream','test-only'})
    if op in {'pretrain','resume','run-all'}:run=open_run(args.project,args.run_name,resume=resume)
    with run_logger(run) as log:
        log(info)
        def prepare():
            if args.cache is None:
                from moment_base.data.prepare import prepare_cache
                args.cache=prepare_cache(args.source_root,args.project/'experiments/shared_data',{})
            else:
                from moment_base.data.cache import open_cache
                with open_cache(args.cache,full_verify=True):pass
            log(dict(event='cache',path=str(args.cache)))
        def train():
            from moment_base.pretraining.train import pretrain
            interrupted=False
            def observe(event):
                nonlocal interrupted
                if event.get('event')=='interrupted':interrupted=True
                log(event)
            result=pretrain(args.project,args.repo,args.cache,args.run_name,resume=resume,model_name=args.model,log=observe)
            return dict(phase=result['phase'],step=result['global_step'],interrupted=interrupted)
        requested={}
        def verify():
            from moment_base.downstream.worker import prepare_execution
            plan,context=requested_execution(args,run)
            execution=prepare_execution(plan,context)
            requested.update(plan=plan,context=context)
            log(dict(event='verified-final',checkpoint_sha256=execution['checkpoint_sha256'],jobs=len(plan['jobs'])))
        def downstream():
            from moment_base.downstream.run_parallel import coordinate
            if op=='run-all':release_training_resources(requested['context'])
            with pool_signals():
                return coordinate(requested['plan'],requested['context'],run/'downstream-state',stage='test-only' if op=='test-only' else 'all')
        def collect():
            from moment_base.downstream.collect import collect as export
            result=export(run,requested['plan'],requested['context'])
            log(dict(event='collection',counts=result['counts'],results=str(run/'results')))
            return result
        if op=='run-all':result=pipeline(prepare,train,verify,downstream,collect)
        elif op in {'pretrain','resume'}:prepare();result=train()
        else:
            verify()
            if op!='collect':downstream()
            result=collect()
        if result.get('interrupted') or result.get('phase') not in (None,'finished'):return 130
        if 'coverage' in result and op!='collect':
            if any(r['status']!='complete' for r in result['coverage'] if r.get('job_id')):return 3
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,OSError,RuntimeError,KeyError) as exc:
        print(f'{type(exc).__name__}: {exc}',file=sys.stderr);sys.exit(1)
