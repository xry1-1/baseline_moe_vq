"""Shared frozen-backbone head fit with its own head-only Adam recovery schema.

Callers supply task-specific update/evaluate functions; neither target TEST data
nor the full pretrained Adam optimizer belongs in this state.
"""
from copy import deepcopy
import json
import math
import os
import time
from pathlib import Path
import uuid

import numpy as np
import torch

from moment_base.common import safe_relative, sha256_file, write_new_json
from moment_base.downstream.artifacts import commit_fit, verified_fit
from moment_base.model import configure_linear_probe, strict_load
from moment_base.pretraining.engine import cosine_rate
from moment_base.recovery.checkpoints import run_lock, fsync_directory
from moment_base.recovery.resume import capture_rng, restore_rng, validate_rng_target, primitive_tree

SCHEMA='moment-neural-state-v1'
STATE_FIELDS={'schema','binding','config','train_size','epoch','cursor','step','skipped_batches',
              'head','optimizer','parameter_schema','best_head','best_score','validation','rng','scheduler'}


def _cpu(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:_cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [_cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(_cpu(v) for v in value)
    return value


def save_tensor(root,value,prefix):
    """New immutable tensor file; caller publishes its commit only after fsync."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    name=f'{prefix}-{uuid.uuid4().hex}.pt';target=safe_relative(root,name)
    temporary=safe_relative(root,'.'+name+'.tmp')
    try:
        with temporary.open('xb') as f:torch.save(_cpu(value),f);f.flush();os.fsync(f.fileno())
        os.link(temporary,target);fsync_directory(root)
    finally:temporary.unlink(missing_ok=True)
    return name


def _validate(state):
    if set(state)!=STATE_FIELDS:raise ValueError('Head resume field schema')
    primitive_tree(state)
    if state['schema']!=SCHEMA:raise ValueError('Head resume schema')
    cfg=state['config'];n=state['train_size'];b=cfg['logical_batch'];e=state['epoch'];cursor=state['cursor']
    if (n<=0 or b<=0 or cfg['epochs']<=0 or not 0<=e<=cfg['epochs']
            or not 0<=cursor<=n or (cursor!=n and cursor%b)
            or (e==cfg['epochs'] and cursor!=0)):
        raise ValueError('Head epoch/cursor geometry')
    batches=e*math.ceil(n/b)+math.ceil(cursor/b)
    if (type(state['step']) is not int or type(state['skipped_batches']) is not int
            or min(state['step'],state['skipped_batches'])<0
            or state['step']+state['skipped_batches']!=batches):raise ValueError('Head Adam update counter')
    scheduler=state['scheduler'];total=cfg['epochs']*math.ceil(n/b)
    if (set(scheduler)!={'name','total_updates','next_update','last_rate_index'}
            or scheduler['name']!='cosine-inclusive-endpoints-v1'
            or scheduler['total_updates']!=total or scheduler['next_update']!=state['step']
            or scheduler['last_rate_index'] not in {max(0,state['step']-1),state['step']}):
        raise ValueError('Head scheduler state')
    expected_lr=cosine_rate(scheduler['last_rate_index'],total,cfg['learning_rate'],cfg['minimum_learning_rate'])
    optimizer=state['optimizer'];groups=optimizer['param_groups'];schema=state['parameter_schema']
    if len(groups)!=1 or groups[0]['params']!=[r['id'] for r in schema]:raise ValueError('Head optimizer membership')
    group=groups[0]
    if (group['weight_decay']!=cfg['weight_decay'] or group['betas']!=(.9,.999)
            or group['eps']!=1e-8 or group['amsgrad'] or group.get('maximize',False)
            or group.get('capturable',False) or group.get('differentiable',False)
            or group['lr']!=expected_lr):
        raise ValueError('Head optimizer hyperparameters differ from binding')
    if len({r['name'] for r in schema})!=len(schema):raise ValueError('Duplicate head parameter')
    for row in schema:
        tensor=state['head'][row['name']]
        if list(tensor.shape)!=row['shape'] or str(tensor.dtype)!=row['dtype']:raise ValueError('Head parameter shape')
        item=optimizer['state'].get(row['id'])
        if item is None:
            if state['step']:raise ValueError('Missing head Adam state')
            continue
        if set(item)!={'step','exp_avg','exp_avg_sq'} or float(item['step'])!=state['step']:
            raise ValueError('Head Adam step/schema')
        for k in ('exp_avg','exp_avg_sq'):
            if item[k].shape!=tensor.shape or item[k].dtype!=tensor.dtype:raise ValueError('Head Adam tensor shape')
        if (item['exp_avg_sq']<0).any():raise ValueError('Head Adam negative variance')
    if set(optimizer['state'])-set(groups[0]['params']):raise ValueError('Unknown head Adam parameter')
    if state['best_head'] is not None:
        if state['best_score'] is None or set(state['best_head'])!=set(state['head']):raise ValueError('Best VAL head')
        for k,v in state['head'].items():
            best=state['best_head'][k]
            if not torch.is_tensor(best) or best.shape!=v.shape or best.dtype!=v.dtype:
                raise ValueError('Best head tensor type/shape/dtype mismatch')
    validate_rng_target(state['rng'])


def _progress_commits(root):
    directory=safe_relative(Path(root),'progress');directory.mkdir(exist_ok=True)
    return directory,sorted(directory.glob('generation-*.json'),reverse=True)


def save_progress(root,state):
    _validate(state)
    with run_lock(root):
        directory,commits=_progress_commits(root)
        serial=max([int(p.stem.split('-')[1]) for p in commits],default=0)+1
        name=save_tensor(directory,state,'state')
        manifest=dict(schema=SCHEMA,payload=name,sha256=sha256_file(directory/name),
                      size=(directory/name).stat().st_size,binding=state['binding'],config=state['config'])
        write_new_json(directory/f'generation-{serial:012d}.json',manifest);fsync_directory(directory)
        # Delete only verified own-binding committed states, retaining the newest two.
        for old in commits[1:]:
            info=json.loads(old.read_text(encoding='utf-8'))
            payload=safe_relative(directory,info['payload'])
            if info['binding']==state['binding'] and sha256_file(payload)==info['sha256']:
                old.unlink();fsync_directory(directory);payload.unlink();fsync_directory(directory)


def load_progress(root,binding,config):
    directory,commits=_progress_commits(root)
    if not commits:return None
    # Invalid committed state is explicit, never silently restart a random head.
    path=commits[0];info=json.loads(safe_relative(directory,path.name).read_text(encoding='utf-8'))
    if info['schema']!=SCHEMA or info['binding']!=binding or info['config']!=config:
        raise ValueError('Head resume binding/config mismatch')
    payload=safe_relative(directory,info['payload'])
    if payload.stat().st_size!=info['size'] or sha256_file(payload)!=info['sha256']:raise ValueError('Head resume checksum')
    state=torch.load(payload,map_location='cpu',weights_only=True)
    if state['binding']!=binding or state['config']!=config:raise ValueError('Head payload binding mismatch')
    _validate(state);return state


def load_fitted_head(model,root,binding):
    fit=verified_fit(root,binding)
    if fit is None:raise ValueError('Missing or mismatched committed fit')
    value=torch.load(safe_relative(Path(root),fit['files']['head']['path']),map_location='cpu',weights_only=True)
    primitive_tree(value);strict_load(model.head,value);return fit


def fit_head(model,train,val,job_dir,binding,config,update_fn,evaluate_fn,*,stop_requested=None):
    """Callbacks: update(model, optimizer, rows) -> {updated,count,loss_sum};
    evaluate(model, dataset) -> metrics with finite config['metric'] selection.
    Stable seeded epoch permutation is ephemeral O(number of cases), never features.
    """
    root=Path(job_dir);cfg=deepcopy(config)
    with run_lock(root):
        configure_linear_probe(model)
        fit=verified_fit(root,binding)
        if fit is not None:load_fitted_head(model,root,binding);return fit
        if (root/'fit.json').exists():raise ValueError('Existing fit is corrupt or mismatched')
        if not len(train) or not len(val):raise ValueError('Head TRAIN/VAL must be nonempty')
        optimizer=torch.optim.Adam(model.head.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        schema=[dict(name=name,shape=list(p.shape),dtype=str(p.dtype),id=i)
                for i,(name,p) in zip(optimizer.state_dict()['param_groups'][0]['params'],model.head.named_parameters())]
        state=load_progress(root,binding,cfg)
        total=cfg['epochs']*math.ceil(len(train)/cfg['logical_batch'])
        if state is None:
            state=dict(schema=SCHEMA,binding=binding,config=cfg,train_size=len(train),epoch=0,cursor=0,step=0,skipped_batches=0,
                       head=_cpu(model.head.state_dict()),optimizer=_cpu(optimizer.state_dict()),parameter_schema=schema,
                       best_head=None,best_score=None,validation=[],rng=capture_rng(),
                       scheduler=dict(name='cosine-inclusive-endpoints-v1',total_updates=total,next_update=0,last_rate_index=0))
            save_progress(root,state)
        else:
            if state['train_size']!=len(train) or state['parameter_schema']!=schema:raise ValueError('Live head/schema mismatch')
            strict_load(model.head,state['head']);optimizer.load_state_dict(state['optimizer'])
        # Iterator/order uses its own RNG; restore main streams after setup.
        restore_rng(state['rng'])
        def capture():
            state.update(head=_cpu(model.head.state_dict()),optimizer=_cpu(optimizer.state_dict()),rng=capture_rng())
            save_progress(root,state)
        while state['epoch']<cfg['epochs']:
            order=np.random.Generator(np.random.PCG64(cfg['seed']+state['epoch'])).permutation(len(train))
            while state['cursor']<len(train):
                stop=min(state['cursor']+cfg['logical_batch'],len(train))
                batch=[train[int(i)] for i in order[state['cursor']:stop]]
                lr=cosine_rate(state['step'],total,cfg['learning_rate'],cfg['minimum_learning_rate'])
                state['scheduler']['last_rate_index']=state['step']
                for g in optimizer.param_groups:g['lr']=lr
                started=time.perf_counter()
                result=update_fn(model,optimizer,batch)
                if result['updated']:state['step']+=1
                else:state['skipped_batches']+=1
                state['scheduler']['next_update']=state['step']
                state['cursor']=stop
                if state['step']==1 or (result['updated'] and state['step']%1000==0) or stop==len(train):
                    print(json.dumps(dict(event='downstream_head_train',job_id=binding['job_id'],
                        epoch=state['epoch']+1,epochs=cfg['epochs'],step=state['step'],total_updates=total,
                        rows=stop,epoch_rows=len(train),learning_rate=lr,
                        loss=result['loss_sum']/result['count'] if result['count'] else None,
                        step_seconds=time.perf_counter()-started)),flush=True)
                interrupt=stop_requested is not None and stop_requested(state)
                if state['step']%cfg.get('checkpoint_every',100)==0 or stop==len(train) or interrupt:capture()
                if interrupt:return dict(status='interrupted',step=state['step'],cursor=state['cursor'])
            metrics=evaluate_fn(model,val);score=metrics[cfg['metric']]
            print(json.dumps(dict(event='downstream_head_val',job_id=binding['job_id'],
                epoch=state['epoch']+1,step=state['step'],metrics=metrics)),flush=True)
            if score is None or not math.isfinite(score):raise ValueError('No finite validation score')
            state['validation'].append(metrics)
            if state['best_score'] is None or score<state['best_score']:
                state['best_score']=score;state['best_head']=_cpu(model.head.state_dict())
            state['epoch']+=1;state['cursor']=0;capture()
        if state['best_head'] is None or state['step']==0:raise ValueError('No successfully fitted head')
        strict_load(model.head,state['best_head'])
        name=save_tensor(root,state['best_head'],'head')
        return commit_fit(root,binding,dict(files={'head':name},updates=state['step'],
                          skipped_batches=state['skipped_batches'],validation=state['validation'],
                          best_score=state['best_score'],config=cfg))
