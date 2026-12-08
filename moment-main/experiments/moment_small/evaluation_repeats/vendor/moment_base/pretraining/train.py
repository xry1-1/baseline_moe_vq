"""Two-epoch pretraining, update-boundary SIGINT, and verified resume.

run_training supports CPU software fixtures. pretrain/main are the formal native
entry points with paper config, default five spawn workers and CUDA BF16.
"""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import threading

import numpy as np
import torch
from torch.utils.data import DataLoader

from moment_base.common import (SOURCE_ROOT, RunPaths, fingerprint, sha256_file,
                                write_new_json, _no_links)
from moment_base.data.cache import open_cache
from moment_base.data.sampler import EpochOrder
from moment_base.model import build_native, load_model_config
from moment_base.pretraining.engine import MASK_POLICY, make_visible_mask, perform_update
from moment_base.pretraining.timing import TrainingClock, should_log, timed_section
from moment_base.recovery.checkpoints import run_lock, save_checkpoint, load_checkpoint, fsync_directory
from moment_base.recovery.resume import capture_rng, restore_rng, parameter_schema, restore_states


def seed_main(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_optimizer(model, cfg):
    return torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'],
                            betas=tuple(cfg['betas']), eps=cfg['epsilon'],
                            weight_decay=cfg['weight_decay'], amsgrad=False)


def _collate(rows):
    return rows


def make_loader(dataset, indices, cfg, epoch, split):
    generator = torch.Generator().manual_seed(cfg['seed'] + epoch*2 + (split == 'val'))
    workers = cfg.get('num_workers', 5)
    kw = dict(batch_size=cfg['effective_batch'] if split == 'train' else cfg['micro_batch'],
              sampler=indices, collate_fn=_collate, num_workers=workers,
              generator=generator, drop_last=False, pin_memory=False)
    if workers:
        kw.update(multiprocessing_context='spawn', prefetch_factor=cfg.get('prefetch_factor', 2),
                  persistent_workers=False)
    return DataLoader(dataset, **kw)


def _close_iterator(iterator):
    # PyTorch iterators have no public close API; shutdown owned worker processes.
    shutdown = getattr(iterator, '_shutdown_workers', None)
    if shutdown is not None: shutdown()


@contextmanager
def _interrupt_request():
    request = {'stop': False}
    main = threading.current_thread() is threading.main_thread()
    previous = signal.getsignal(signal.SIGINT) if main else None
    def handler(signum, frame): request['stop'] = True
    if main: signal.signal(signal.SIGINT, handler)
    try: yield request
    finally:
        if main: signal.signal(signal.SIGINT, previous)


def _source_identity():
    # Explicit source-only allowlist: future results/artifacts never become code identity.
    files = {}
    allowed_dirs = {'configs','data','pretraining','recovery','downstream','scripts','tests'}
    excluded = {'runs','scratch','_scratch','results','__pycache__','.git','.pytest_cache'}
    for directory, dirs, names in os.walk(_no_links(SOURCE_ROOT),followlinks=False):
        relative=Path(directory).relative_to(SOURCE_ROOT)
        dirs[:]=sorted(name for name in dirs if name not in excluded
                       and (relative.parts or name in allowed_dirs))
        for name in dirs: _no_links(Path(directory)/name)
        for name in sorted(names):
            if ((not relative.parts and name in {'__init__.py','common.py','model.py'})
                    or (relative.parts and Path(name).suffix in {'.py','.json'})):
                path=Path(directory)/name
                files[path.relative_to(SOURCE_ROOT).as_posix()]=sha256_file(path)
    return fingerprint(files)


def settings_for(cache, model, cfg):
    cfg = deepcopy(cfg)
    cfg.setdefault('num_workers', 5); cfg.setdefault('prefetch_factor', 2)
    for key in ('epochs','effective_batch','micro_batch','accumulation_steps','checkpoint_every','seed','num_workers','prefetch_factor'):
        if type(cfg[key]) is not int or cfg[key] < (0 if key in {'seed','num_workers'} else 1):
            raise ValueError(f'Invalid training setting: {key}')
    if cfg['epochs'] != 2 or cfg['drop_last'] or cfg['effective_batch'] != cfg['micro_batch']*cfg['accumulation_steps']:
        raise ValueError('Training requires two epochs and exact logical batch geometry without drop_last')
    if cfg['optimizer'] != 'AdamW' or cfg['scheduler'] != 'cosine' or cfg['keep_recent_checkpoints'] != 2:
        raise ValueError('Unsupported optimizer/schedule/retention')
    if 'scheduler_state' in cfg or 'visible_mask' in cfg: raise ValueError('Runtime-only config cannot bind training')
    train, val = cache.dataset('pretrain','train'), cache.dataset('pretrain','val')
    if not len(train) or not len(val): raise ValueError('Full train and validation views must be nonempty')
    native = getattr(model, 'moment_base_provenance', None)
    model_binding = ({k:native[k] for k in ('source_sha256','model_config_sha256','parameter_count')}
                     if native else dict(fixture_model=f'{type(model).__module__}.{type(model).__qualname__}',
                                         parameters={k:[list(v.shape),str(v.dtype)] for k,v in model.state_dict().items()}))
    return dict(schema='moment-training-settings-v1', config=cfg, model=model_binding,
                source_sha256=_source_identity(), cache_identity=cache.identity,
                train_view_identity=train.identity, val_view_identity=val.identity,
                train_samples=len(train), val_samples=len(val), mask_policy=MASK_POLICY,
                torch_version=str(torch.__version__), numpy_version=str(np.__version__),
                execution=dict(device=str(next(model.parameters()).device),
                               loader_start_method='spawn' if cfg['num_workers'] else 'single-process',
                               worker_operations='CPU only', tail_policy='consume-short-logical-batch'),
                timing_policy=dict(checkpoint_capture_own_write_seconds=None,
                                   uncommitted_crash_tail_seconds=None,
                                   scope='active updates plus observed overhead; downtime excluded'))


def _metrics():
    return dict(squared_sum=0.0, hidden_count=0, consumed_samples=0, updates=0)


def _cpu_tree(value):
    if torch.is_tensor(value): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k:_cpu_tree(v) for k,v in value.items()}
    if isinstance(value, list): return [_cpu_tree(v) for v in value]
    if isinstance(value, tuple): return tuple(_cpu_tree(v) for v in value)
    return value


def _snapshot(state, model, optimizer, clock, kind):
    p = {k:deepcopy(v) for k,v in state.items() if k not in
         {'_recovery','model_state_dict','optimizer_state_dict','optimizer_parameter_schema','rng_state','timing_state'}}
    p.update(kind=kind, model_state_dict=_cpu_tree(model.state_dict()),
             optimizer_state_dict=_cpu_tree(optimizer.state_dict()),
             optimizer_parameter_schema=parameter_schema(model, optimizer), rng_state=capture_rng(),
             timing_state=clock.state_dict())
    return p


def validate_epoch(model, iterator, cfg):
    """Bounded native VAL batches; fixed per-sample masks, global FP32 SSE/count.

    Eligible rows are buffered across loader batches, at most micro_batch rows.
    Zero-target rows are counted but never forwarded. FP32 batch reductions may
    differ from rowwise reduction by rounding; masks/counts remain identical.
    """
    device = next(model.parameters()).device
    result = dict(squared_sum=0.0, hidden_count=0, samples=0)
    limit = cfg['micro_batch']
    if type(limit) is not int or limit < 1: raise ValueError('Invalid validation micro_batch')
    pending = []
    def flush():
        if not pending: return
        clean = torch.stack([r[0] for r in pending]).to(device)
        valid = torch.cat([r[1] for r in pending]).to(device)
        visible = torch.cat([r[2] for r in pending]).to(device)
        hidden = valid & ~visible
        autocast = torch.autocast('cuda',dtype=torch.bfloat16) if cfg['precision']=='bfloat16' else nullcontext()
        with autocast:
            output = model(x_enc=clean,input_mask=valid.long(),mask=visible.long())
        prediction = output.reconstruction.float()
        if prediction.shape != clean.shape: raise ValueError('Validation output shape')
        error = prediction[:,0,:][hidden]-clean[:,0,:][hidden]
        sse = error.square().sum(dtype=torch.float32)
        if not torch.isfinite(sse): raise ValueError('Nonfinite validation loss')
        result['squared_sum'] += float(sse); result['hidden_count'] += int(hidden.sum())
        pending.clear()
    model.eval()
    with torch.no_grad():
        for rows in iterator:
            result['samples'] += len(rows)
            for row in rows:
                x = torch.as_tensor(row['x'], dtype=torch.float32)
                valid = torch.as_tensor(row['x_valid'])
                if x.shape != (1,512) or valid.shape != x.shape or valid.dtype != torch.bool:
                    raise ValueError('Invalid validation sample')
                if not torch.isfinite(x[valid]).all(): raise ValueError('Nonfinite validation observation')
                seed = int.from_bytes(hashlib.sha256((str(cfg['seed'])+':'+row['sample_id']).encode()).digest()[:8], 'big') % (2**63)
                generator = torch.Generator(device='cpu').manual_seed(seed)
                visible = make_visible_mask(valid,cfg['mask_ratio'],generator=generator)
                hidden = valid & ~visible
                count = int(hidden.sum())
                if not count: continue
                if not visible.any(): raise ValueError('Validation hidden targets without visible context')
                pending.append((torch.where(valid,x,0),valid,visible))
                if len(pending)==limit: flush()
        flush()
    if not result['hidden_count']: raise ValueError('Full validation has zero hidden observed targets')
    result['loss'] = result['squared_sum']/result['hidden_count']
    return result


def remaining_events(state):
    """Schedule-derived future publications, excluding an in-flight capture."""
    cfg = state['settings']['config']; n = state['settings']['train_samples']
    per = math.ceil(n/cfg['effective_batch']); checkpoints = validations = 0
    for epoch in range(state['epoch'], cfg['epochs']):
        current = epoch == state['epoch']; phase = state['phase'] if current else 'training'
        if phase in {'epoch_complete','finished'}: continue
        validations += 1
        if phase == 'training':
            first = state['global_step']+1 if current else epoch*per+1
            last = (epoch+1)*per
            checkpoints += sum(step % cfg['checkpoint_every']==0 or step==last for step in range(first,last+1))
        checkpoints += 1  # validated epoch commit
    if state['phase'] != 'finished': checkpoints += 1  # final commit
    return dict(io=cfg['epochs']-state['epoch']-1, validation=validations,
                checkpoint=checkpoints, other=0)


def run_training(run, cache, model, cfg, *, resume=False, stop_requested=None, log=None):
    """Hold writer lock through validation, saving, rotation and final publication.

    stop_requested(state) is an optional boundary cancellation callback. Returned
    state is a committed snapshot; finished resumes perform no dataset reads.
    """
    run = _no_links(Path(run)); log = log or (lambda event: print(json.dumps(event, sort_keys=True), flush=True))
    with run_lock(run), _interrupt_request() as request:
        settings = settings_for(cache, model, cfg); cfg = settings['config']
        identity = fingerprint(dict(schema='moment-base-paper-run-v1', settings=settings))
        binding = dict(run_identity=identity, settings=settings, cache_identity=cache.identity)
        manifest = run/'RUN.json'
        record = dict(schema='moment-base-paper-run-v1', **binding,
                      provenance=dict(run=str(run), source=str(SOURCE_ROOT),
                                      native_repo=getattr(model,'moment_base_provenance',{}).get('repo')))
        if manifest.exists():
            old = json.loads(_no_links(manifest).read_text())
            if any(old.get(k)!=v for k,v in binding.items()): raise ValueError('Run binding mismatch')
            if not resume: raise FileExistsError('Existing run requires explicit resume')
        elif resume:
            raise ValueError('Resume requires committed run identity')
        else:
            write_new_json(manifest,record); fsync_directory(run)
        optimizer = make_optimizer(model,cfg); clock = TrainingClock()
        n = settings['train_samples']; total = 2*math.ceil(n/cfg['effective_batch'])
        if resume:
            state = load_checkpoint(run,binding)
            restore_states(model,optimizer,state); clock.load_state_dict(state['timing_state'])
            rng = state['rng_state']
        else:
            seed_main(cfg['seed']); rng = capture_rng()
            state = dict(kind='rolling', **binding, epoch=0,global_step=0,consumed_samples_in_epoch=0,
                         phase='training', order_identity='', epoch_metrics=_metrics(),
                         scheduler=dict(name='cosine',completed_updates=0,total_updates=total,
                                        initial=cfg['learning_rate'],minimum=cfg['minimum_learning_rate'],
                                        indexing='zero-based-inclusive-endpoints-v1'))
        def stopped(): return request['stop'] or (stop_requested is not None and stop_requested(state))
        def commit(kind):
            nonlocal state
            # Capture+write is measured only in the next state; its own duration is unknown here.
            with timed_section() as elapsed:
                state = _snapshot(state,model,optimizer,clock,kind)
                save_checkpoint(run,state)
            clock.record_overhead('checkpoint',elapsed['seconds'])
            return state
        def finished_result():
            # Runtime intent travels through the observer, not the canonical
            # returned checkpoint payload (which callers may republish).
            if stopped():log(dict(event='interrupted',phase=state['phase'],step=state['global_step']))
            return state
        if state['phase']=='finished':
            restore_rng(rng); return finished_result()
        train_ds, val_ds = cache.dataset('pretrain','train'), cache.dataset('pretrain','val')
        reinitializing = resume
        while True:
            if state['phase']=='epoch_complete':
                if state['epoch']==1:
                    restore_rng(rng)
                    state['phase']='finished';commit('final')
                    # A SIGINT during final publication still forbids downstream.
                    return finished_result()
                state.update(epoch=state['epoch']+1,consumed_samples_in_epoch=0,phase='training',epoch_metrics=_metrics())
                rng = state['rng_state'] if 'rng_state' in state else capture_rng()
                reinitializing = False  # next-epoch preparation is scheduled active I/O
            with timed_section() as io_elapsed:
                order=EpochOrder(cache,'pretrain',state['epoch'],run/'orders',cfg['seed'])
                try:
                    if state['consumed_samples_in_epoch'] and state['order_identity'] != order.identity:
                        raise ValueError('Epoch order binding mismatch')
                    state['order_identity']=order.identity
                    if state['phase']=='training':
                        loader=make_loader(train_ds,order.iter_from(state['consumed_samples_in_epoch']),cfg,state['epoch'],'train')
                        iterator=iter(loader)
                except BaseException:
                    order.close(); raise
            if not reinitializing: clock.record_overhead('io',io_elapsed['seconds'])
            reinitializing=False
            with order:
                if state['phase']=='training':
                    restore_rng(rng)  # construction and worker seed draws MUST precede this
                    try:
                        while state['consumed_samples_in_epoch'] < n:
                            with timed_section(next(model.parameters()).device) as elapsed:
                                rows=next(iterator)
                                update=perform_update(model,optimizer,rows,dict(cfg,scheduler_state=state['scheduler']))
                            state['global_step']+=1
                            state['consumed_samples_in_epoch']+=update['consumed_samples']
                            metrics=state['epoch_metrics']
                            metrics['consumed_samples']+=update['consumed_samples']; metrics['updates']+=1
                            metrics['squared_sum']+=update['squared_sum']; metrics['hidden_count']+=update['hidden_count']
                            clock.record_update(elapsed['seconds'],update['squared_sum'],update['hidden_count'])
                            if state['consumed_samples_in_epoch']==n: state['phase']='validation_pending'
                            stopping=stopped()
                            if state['phase']=='validation_pending' or state['global_step']%cfg['checkpoint_every']==0 or stopping:
                                commit('rolling')
                            if should_log(state['global_step']):
                                log(dict(event='training',epoch=state['epoch'],step=state['global_step'],
                                         current_step_loss=update['loss'],
                                         **clock.report(state['global_step'],total,remaining_overhead=remaining_events(state))))
                            if stopping: return state
                    finally: _close_iterator(iterator)
                    rng=capture_rng()
                if state['phase']=='validation_pending':
                    with timed_section(next(model.parameters()).device) as elapsed:
                        loader=make_loader(val_ds,range(len(val_ds)),cfg,state['epoch'],'val'); iterator=iter(loader)
                        restore_rng(rng)
                        before_val=capture_rng()
                        try:
                            val=validate_epoch(model,iterator,cfg)
                        finally:
                            _close_iterator(iterator); restore_rng(before_val)
                    if val['samples'] != len(val_ds): raise ValueError('Validation coverage incomplete')
                    clock.record_overhead('validation',elapsed['seconds'])
                    state['epoch_metrics']['validation']=val; state['phase']='epoch_complete'
                    commit('epoch'); log(dict(event='validation',epoch=state['epoch'],step=state['global_step'],**val))
                    if stopped(): return state
                    rng=capture_rng()


def pretrain(project, repo, cache_root, run_name, *, resume=False, model_name='paper_base', device='cuda', log=None):
    cfg=json.loads((SOURCE_ROOT/'configs/pretrain.json').read_text())
    cfg.update(num_workers=5,prefetch_factor=2)
    paths=RunPaths(Path(project),run_name)
    # Lock includes native construction, cache verification, complete trainer lifetime.
    with run_lock(paths.run):
        seed_main(cfg['seed'])
        model=build_native(Path(repo),load_model_config(model_name),'pretrain').to(device)
        cache=open_cache(Path(cache_root),full_verify=True)
        try: return run_training(paths.run,cache,model,cfg,resume=resume,log=log)
        finally: cache.close()


def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['pretrain','resume'])
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--run-name',required=True)
    parser.add_argument('--model',choices=['paper_base','paper_small'],default='paper_base')
    args=parser.parse_args(argv)
    pretrain(args.project,args.repo,args.cache,args.run_name,resume=args.operation=='resume',model_name=args.model)


if __name__=='__main__': main()
