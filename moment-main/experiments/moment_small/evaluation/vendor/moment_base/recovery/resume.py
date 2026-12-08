"""Primitive/tensor RNG encoding and strict pre-mutation training validation."""
import math
import random

import numpy as np
import torch

from moment_base.pretraining.engine import cosine_rate
from moment_base.pretraining.timing import TrainingClock

FIELDS = {'kind', 'run_identity', 'model_state_dict', 'optimizer_state_dict',
          'optimizer_parameter_schema', 'epoch', 'global_step',
          'consumed_samples_in_epoch', 'phase', 'scheduler', 'rng_state',
          'order_identity', 'settings', 'cache_identity', 'epoch_metrics', 'timing_state'}
UNUSED_PARAMETER = 'encoder.embed_tokens.weight'


def primitive_tree(value):
    if value is None or type(value) in (str, bool, int, float):
        if type(value) is float and not math.isfinite(value):
            raise ValueError('Nonfinite serialized scalar')
    elif torch.is_tensor(value):
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            raise ValueError('Nonfinite serialized tensor')
    elif type(value) in (dict, list, tuple):
        if isinstance(value, dict):
            for key in value:
                if type(key) not in (str, int): raise ValueError('Invalid serialized key')
            value = value.values()
        for child in value: primitive_tree(child)
    else:
        raise ValueError(f'Nonprimitive checkpoint object: {type(value)}')


def capture_rng():
    n = np.random.get_state()
    return dict(schema='moment-rng-v1', python=random.getstate(),
                numpy=(str(n[0]), torch.tensor(n[1].astype(np.int64)), int(n[2]), int(n[3]), float(n[4])),
                torch_cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                loader_policy='independent-seed-epoch-split-v1',
                validation_policy='per-sample-sha256-seed-v1')


def validate_rng(state):
    if state['schema'] != 'moment-rng-v1': raise ValueError('RNG schema')
    # Validate using isolated generators, without altering main-process streams.
    random.Random().setstate(state['python'])
    n = state['numpy']
    if n[0] != 'MT19937' or n[1].dtype != torch.int64 or n[1].shape != (624,):
        raise ValueError('NumPy RNG state')
    if ((n[1] < 0) | (n[1] > 2**32-1)).any(): raise ValueError('NumPy RNG words')
    np.random.RandomState().set_state((n[0], n[1].numpy().astype(np.uint32), *n[2:]))
    torch.Generator().set_state(state['torch_cpu'])
    if state['loader_policy'] != 'independent-seed-epoch-split-v1' or state['validation_policy'] != 'per-sample-sha256-seed-v1':
        raise ValueError('RNG policies')
    for value in state['cuda']:
        # Portable envelope checks also apply to CPU-only checkpoint readers.
        # Actual CUDA state encoding is checked by the target runtime below.
        if (not torch.is_tensor(value) or value.device.type != 'cpu'
                or value.layout != torch.strided or value.dtype != torch.uint8
                or value.ndim != 1 or not value.numel() or not value.is_contiguous()):
            raise ValueError('CUDA RNG state must be a nonempty contiguous CPU byte vector')


def validate_rng_target(state):
    """Validate loadability on isolated target generators, never main RNGs."""
    validate_rng(state)
    if len(state['cuda']) != (torch.cuda.device_count() if torch.cuda.is_available() else 0):
        raise ValueError('CUDA RNG device count changed')
    for index, value in enumerate(state['cuda']):
        device = torch.device('cuda', index)
        try:
            generator = torch.Generator(device=device)
            generator.set_state(value)
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ValueError(f'CUDA RNG state is not loadable on {device}') from exc


def restore_rng(state):
    validate_rng_target(state)
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], n[1].numpy().astype(np.uint32), *n[2:]))
    torch.set_rng_state(state['torch_cpu'])
    if state['cuda']: torch.cuda.set_rng_state_all(state['cuda'])


def parameter_schema(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    saved = optimizer.state_dict()
    return [[dict(name=names[id(p)], shape=list(p.shape), dtype=str(p.dtype),
                  requires_grad=p.requires_grad, optimizer_id=i)
             for p, i in zip(group['params'], serial['params'])]
            for group, serial in zip(optimizer.param_groups, saved['param_groups'])]


def _validate_adam(p):
    schema=p['optimizer_parameter_schema']; state=p['optimizer_state_dict']
    groups=state['param_groups']; names=set(); ids=set()
    if not schema or len(schema)!=len(groups): raise ValueError('Adam group schema mismatch')
    for descriptions, group in zip(schema,groups):
        if [item['optimizer_id'] for item in descriptions]!=group['params']:
            raise ValueError('Adam parameter membership mismatch')
        for item in descriptions:
            name,pid=item['name'],item['optimizer_id']
            if name in names or pid in ids or type(pid) is not int or type(item['requires_grad']) is not bool:
                raise ValueError('Invalid/duplicate Adam parameter schema')
            names.add(name); ids.add(pid)
            parameter=p['model_state_dict'].get(name)
            if (not torch.is_tensor(parameter) or list(parameter.shape)!=item['shape']
                    or str(parameter.dtype)!=item['dtype']):
                raise ValueError(f'Adam parameter shape/dtype schema mismatch: {name}')
            if pid not in state['state']:
                if p['global_step'] and item['requires_grad'] and name!=UNUSED_PARAMETER:
                    raise ValueError(f'Missing Adam state: {name}')
                continue
            adam=state['state'][pid]
            if set(adam)!={'step','exp_avg','exp_avg_sq'}: raise ValueError('Invalid Adam state keys')
            counter=adam['step']
            if (not torch.is_tensor(counter) or counter.numel()!=1 or not counter.is_floating_point()
                    or float(counter)!=p['global_step']): raise ValueError(f'Adam counter mismatch: {name}')
            for key in ('exp_avg','exp_avg_sq'):
                value=adam[key]
                if not torch.is_tensor(value) or value.shape!=parameter.shape or value.dtype!=parameter.dtype:
                    raise ValueError(f'Adam tensor mismatch: {name}/{key}')
            if (adam['exp_avg_sq']<0).any(): raise ValueError('Negative Adam second moment')
    if not set(state['state'])<=ids: raise ValueError('Unknown Adam parameter ID')


def validate_payload(p):
    if set(p) != FIELDS: raise ValueError('Checkpoint field schema mismatch')
    primitive_tree(p)
    s = p['settings']; n = s['train_samples']; b = s['config']['effective_batch']
    epochs = s['config']['epochs']; per_epoch = (n+b-1)//b
    epoch, step, cursor = p['epoch'], p['global_step'], p['consumed_samples_in_epoch']
    if any(type(x) is not int for x in (epoch, step, cursor, n, b, epochs)):
        raise ValueError('Noninteger phase/cursor/budget')
    if n <= 0 or b <= 0 or epochs != 2 or not 0 <= epoch < epochs or not 0 <= cursor <= n:
        raise ValueError('Invalid epoch/cursor/budget')
    phase = p['phase']
    if phase not in {'training', 'validation_pending', 'epoch_complete', 'finished'}:
        raise ValueError('Invalid phase')
    if phase == 'training':
        if cursor >= n or cursor % b: raise ValueError('Training cursor not an update boundary')
    elif cursor != n: raise ValueError('End phase before complete epoch cursor')
    if phase == 'finished' and epoch != epochs-1: raise ValueError('Finished before final epoch')
    if step != epoch*per_epoch + (cursor+b-1)//b: raise ValueError('Step/cursor mismatch')
    sched = p['scheduler']
    expected_sched = dict(name='cosine', completed_updates=step, total_updates=epochs*per_epoch,
                          initial=s['config']['learning_rate'], minimum=s['config']['minimum_learning_rate'],
                          indexing='zero-based-inclusive-endpoints-v1')
    if sched != expected_sched: raise ValueError('Scheduler/step/budget mismatch')
    if p['kind'] not in {'rolling', 'epoch', 'final'}: raise ValueError('Checkpoint kind')
    if p['kind'] == 'epoch' and phase != 'epoch_complete': raise ValueError('Epoch kind before validation')
    if p['kind'] == 'final' and phase != 'finished': raise ValueError('Final kind before validation')
    metrics = p['epoch_metrics']
    if metrics['consumed_samples'] != cursor or metrics['updates'] != (cursor+b-1)//b:
        raise ValueError('Partial epoch metrics/cursor mismatch')
    if metrics['squared_sum'] < 0 or metrics['hidden_count'] < 0:
        raise ValueError('Invalid epoch metric totals')
    if phase in {'epoch_complete', 'finished'}:
        val = metrics.get('validation')
        if not val or val['samples'] != s['val_samples'] or val['hidden_count'] <= 0 or val['squared_sum'] < 0:
            raise ValueError('Completed phase lacks full validation')
    elif 'validation' in metrics: raise ValueError('Unexpected completed validation metrics')
    if p['cache_identity'] != s['cache_identity']: raise ValueError('Cache binding mismatch')
    if not isinstance(p['order_identity'], str) or not p['order_identity']: raise ValueError('Missing order identity')
    clock = TrainingClock(); clock.load_state_dict(p['timing_state'])
    if clock.state_dict()['completed_updates'] != step: raise ValueError('Clock/step mismatch')
    validate_rng(p['rng_state'])
    lr = cosine_rate(max(0, step-1), epochs*per_epoch, sched['initial'], sched['minimum'])
    for group in p['optimizer_state_dict']['param_groups']:
        if group['lr'] != lr: raise ValueError('Optimizer last-used LR mismatch')
    _validate_adam(p)


def validate_restore(model, optimizer, payload):
    p = {k: v for k, v in payload.items() if k != '_recovery'}
    validate_payload(p)
    validate_rng_target(p['rng_state'])
    expected = model.state_dict(); supplied = p['model_state_dict']
    if set(expected) != set(supplied): raise ValueError('Model keys mismatch')
    for name, value in expected.items():
        other = supplied[name]
        if not torch.is_tensor(other) or value.shape != other.shape or value.dtype != other.dtype:
            raise ValueError(f'Model shape/dtype mismatch: {name}')
    schema = parameter_schema(model, optimizer)
    if schema != p['optimizer_parameter_schema']: raise ValueError('Optimizer parameter schema mismatch')
    state = p['optimizer_state_dict']; expected_opt = optimizer.state_dict()
    if len(state['param_groups']) != len(expected_opt['param_groups']): raise ValueError('Optimizer groups mismatch')
    for saved, current in zip(state['param_groups'], expected_opt['param_groups']):
        if {k:v for k,v in saved.items() if k != 'lr'} != {k:v for k,v in current.items() if k != 'lr'}:
            raise ValueError('Optimizer group hyperparameters mismatch')


def restore_states(model, optimizer, payload):
    validate_restore(model, optimizer, payload)
    model.load_state_dict(payload['model_state_dict'], strict=True)
    optimizer.load_state_dict(payload['optimizer_state_dict'])
    # Main RNG deliberately restored by orchestrator AFTER constructing iterator.
