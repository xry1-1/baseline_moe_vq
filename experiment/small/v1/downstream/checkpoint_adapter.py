"""Verify the completed Small/v1 checkpoint before adapting its public fields.

The Base downstream envelope remains unchanged. This boundary consumes the
actual VQ training format, never fabricates a legacy recovery checkpoint.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from moment_base.common import _no_links, fingerprint, sha256_file

FORMAT = 'shared-vq-small-one-epoch-v1'
_LOADED = {}


def source_identity(v1_root):
    """Exactly train.py:code_identity, without importing its training modules."""
    here = _no_links(Path(v1_root).resolve())
    model = here / 'source'
    reader = here / 'cache_reader/moment_base'
    paths = list((model/'moment').rglob('*.py')) + list(here.glob('*.py'))
    paths += [reader/'common.py'] + list((reader/'data').glob('*.py'))
    hashes = {}
    for path in paths:
        if path.is_relative_to(model):
            name = 'model/' + path.relative_to(model).as_posix()
        elif path.is_relative_to(reader):
            name = 'cache-reader/' + path.relative_to(reader).as_posix()
        else:
            name = 'runner/' + path.relative_to(here).as_posix()
        hashes[name] = sha256_file(path)
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def _runtime():
    import numpy as np
    import torch
    import transformers
    return dict(torch=str(torch.__version__), numpy=np.__version__, transformers=transformers.__version__)


def _mapped_checkpoint(path):
    import torch
    path = _no_links(Path(path).resolve())
    before = path.stat()
    key = (str(path), before.st_dev, before.st_ino, before.st_size,
           before.st_mtime_ns, before.st_ctime_ns)
    if key not in _LOADED:
        digest = sha256_file(path)
        # This must be the user's own completed run, whose RNG uses NumPy types.
        raw = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        if not isinstance(raw, dict) or raw.get('format') != FORMAT:
            raise ValueError('Not a Small/v1 VQ pretraining checkpoint')
        required = ('binding', 'settings', 'state', 'model')
        if any(not isinstance(raw.get(name), dict) for name in required):
            raise ValueError('Checkpoint is missing its binding/settings/state/model')
        payload = {name: raw[name] for name in required}
        after = path.stat()
        if ((before.st_size,before.st_mtime_ns,before.st_ctime_ns) !=
                (after.st_size,after.st_mtime_ns,after.st_ctime_ns)):
            raise ValueError('Checkpoint changed while being verified')
        # Retain only mmap-backed model tensors and small metadata; release Adam.
        _LOADED.clear()
        _LOADED[key] = (digest, payload)
    return _LOADED[key]


def _validated(v1_root, checkpoint_path, cache, small_config):
    import torch
    here = _no_links(Path(v1_root).resolve())
    checkpoint = _no_links(Path(checkpoint_path).resolve())
    if not checkpoint.is_relative_to(here/'runs') or checkpoint.name != 'checkpoint_final.pt':
        raise ValueError('Use checkpoint_final.pt from this version\'s runs directory')
    config_path = _no_links(Path(small_config).resolve())
    digest, payload = _mapped_checkpoint(checkpoint)
    binding, state, settings = payload['binding'], payload['state'], payload['settings']
    if (state.get('phase') != 'finished' or type(state.get('completed_epochs')) is not int
            or state['completed_epochs'] != 1
            or state.get('consumed_samples') != binding.get('train_samples')):
        raise ValueError('Downstream requires the fully finished one-epoch final checkpoint')
    if binding.get('cache') != cache.identity:
        raise ValueError('Pretraining checkpoint/shared-cache identity mismatch')
    for split in ('train','val'):
        ds = cache.dataset('pretrain', split)
        if (binding.get(split+'_view') != ds.identity or
                binding.get(split+'_samples') != len(ds)):
            raise ValueError('Pretraining/shared-cache '+split+' view identity or size mismatch')
    if binding.get('code_sha256') != source_identity(here):
        raise ValueError('Pretraining source identity differs from this version snapshot')
    if binding.get('small_config_sha256') != sha256_file(config_path):
        raise ValueError('Small config differs from the pretraining checkpoint')
    if binding.get('runtime') != _runtime():
        raise ValueError('Use the same torch/numpy/transformers runtime as pretraining')
    model_config = json.loads(config_path.read_text(encoding='utf-8'))
    trained = settings.get('model')
    if not isinstance(model_config, dict) or not isinstance(trained, dict) or not trained.get('use_vq'):
        raise ValueError('Small config and trained VQ architecture are required')
    t5 = trained.get('transformer_config', {})
    required = ('d_model','d_ff','d_kv','num_layers','num_heads','feed_forward_proj')
    if any(name not in t5 or model_config.get(name) != t5[name] for name in required):
        raise ValueError('Flat Small config and trained T5 architecture differ')
    for name,value in (('seq_len',512),('patch_len',8),('patch_stride_len',8)):
        if trained.get(name) != value or model_config.get(name, value) != value:
            raise ValueError('Unsupported trained input/patch geometry')
        model_config.setdefault(name,value)
    if not payload['model'] or any(not isinstance(value, torch.Tensor) for value in payload['model'].values()):
        raise ValueError('Checkpoint model state must contain tensors')
    model_config['vq_pretrain_settings'] = deepcopy(trained)
    from model_adapter import native_provenance
    provenance = native_provenance(here/'source', model_config)
    virtual_settings = dict(model={key:provenance[key] for key in ('source_sha256','model_config_sha256')},
                            vq_pretrain_settings=deepcopy(trained))
    run_identity = fingerprint(dict(schema='small-v1-downstream-source-v1', checkpoint_sha256=digest,
                                    cache_identity=cache.identity, model_config_sha256=provenance['model_config_sha256']))
    virtual = dict(run_identity=run_identity, settings=virtual_settings,
                   cache_identity=cache.identity, model_state_dict=payload['model'],
                   _recovery=dict(checkpoint_sha256=digest))
    return virtual, model_config


def prepare_context(v1_root, checkpoint_path, cache, output_root, device, small_config=None):
    here = _no_links(Path(v1_root).resolve())
    checkpoint = _no_links(Path(checkpoint_path).resolve())
    output = _no_links(Path(output_root).resolve())
    if (output.parent != checkpoint.parent or output == checkpoint.parent
            or not output.name.startswith('downstream-')):
        raise ValueError('Downstream output must be a downstream-* child of the pretraining run')
    config = _no_links(Path(small_config).resolve()) if small_config else here/'configs/model_small.json'
    payload, model_config = _validated(here,checkpoint,cache,config)
    expected = {key:payload[key] for key in ('run_identity','settings','cache_identity')}
    return dict(schema='small-v1-downstream-context-v1', v1_root=str(here),
                vq_checkpoint=str(checkpoint), vq_checkpoint_sha256=payload['_recovery']['checkpoint_sha256'],
                vq_small_config=str(config), checkpoint_expected=expected,
                model_config=model_config, cache_root=str(Path(cache.root).resolve()),
                repo=str(here/'source'), research_repo=str(here/'source'),
                pretrain_run=str(output), source_pretrain_run=str(checkpoint.parent),
                jobs_root=str(output/'jobs'), device=str(device))


def load_final(context, *, loader=None):
    """Compatibility boundary called by every original task adapter and worker.

    ``loader`` is the old Base callback argument; this adapter deliberately uses
    the VQ schema verifier above instead of asking Base recovery to reinterpret it.
    """
    payload, model_config = _validated(context['v1_root'], context['vq_checkpoint'],
                                       context['cache'], context['vq_small_config'])
    if payload['_recovery']['checkpoint_sha256'] != context['vq_checkpoint_sha256']:
        raise ValueError('Final checkpoint changed since downstream planning')
    expected = {key:payload[key] for key in ('run_identity','settings','cache_identity')}
    if context.get('checkpoint_expected') != expected or context.get('model_config') != model_config:
        raise ValueError('Downstream context differs from the verified VQ checkpoint')
    here = Path(context['v1_root']).resolve()
    if Path(context['repo']).resolve() != here/'source' or Path(context['research_repo']).resolve() != here/'source':
        raise ValueError('Downstream must use the version-local native and metric source')
    return payload
