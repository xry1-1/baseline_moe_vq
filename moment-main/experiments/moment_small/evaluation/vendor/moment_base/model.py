"""Verified native MOMENT factory. No Hub lookup or pretrained weight loading."""
from __future__ import annotations

from argparse import Namespace
from copy import deepcopy
import importlib
from importlib.machinery import PathFinder
import json
from pathlib import Path
import sys
from types import MethodType

import torch

from moment_base.common import _no_links, fingerprint, source_manifest

_T5_FIELDS = {
    'architectures', 'd_ff', 'd_kv', 'd_model', 'decoder_start_token_id',
    'dropout_rate', 'eos_token_id', 'feed_forward_proj', 'initializer_factor',
    'is_encoder_decoder', 'layer_norm_epsilon', 'model_type', 'n_positions',
    'num_decoder_layers', 'num_heads', 'num_layers', 'output_past', 'pad_token_id',
    'relative_attention_max_distance', 'relative_attention_num_buckets',
    'tie_word_embeddings', 'use_cache', 'vocab_size',
}


def load_model_config(name: str | Path) -> dict:
    if str(name) in {'paper_base', 'paper_small'}:
        path = Path(__file__).parent / 'configs' / f'model_{name}.json'
    else:
        path = Path(name)
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Model config must be a JSON object')
    return value


def analytic_parameter_count(config: dict) -> int:
    """Native encoder+patch/mask embedding+reconstruction head, gated T5 FFN."""
    c = config
    if c['feed_forward_proj'] != 'gated-gelu' or c.get('revin_affine', False):
        raise ValueError('Parameter formula requires paper gated-gelu/non-affine RevIN')
    d, p = c['d_model'], c['patch_len']
    attention = 4 * d * c['num_heads'] * c['d_kv']
    gated_ffn = 3 * d * c['d_ff']
    norms = 2 * d
    return (c['vocab_size'] * d + c['num_layers'] * (attention + gated_ffn + norms)
            + d + c['relative_attention_num_buckets'] * c['num_heads']
            + p * d + d + (d if c.get('value_embedding_bias', False) else 0)
            + d * p + p)


def _verified_native(repo: Path):
    repo = _no_links(Path(repo))
    package = _no_links(repo / 'momentfm')
    if not (package / '__init__.py').is_file():
        raise ImportError(f'Native momentfm package missing at {repo}')
    manifest = source_manifest(package)

    def check_loaded():
        for name, module in tuple(sys.modules.items()):
            if name == 'momentfm' or name.startswith('momentfm.'):
                location = getattr(module, '__file__', None)
                if location is None or not _no_links(Path(location)).is_relative_to(package):
                    raise ImportError(f'Refusing foreign native import: {name}: {location}')

    check_loaded()
    spec = PathFinder.find_spec('momentfm', [str(repo)])
    if spec is None or Path(spec.origin).resolve() != package / '__init__.py':
        raise ImportError('Native import resolution is not the specified repository')
    old_bytecode = sys.dont_write_bytecode
    sys.path.insert(0, str(repo))
    sys.dont_write_bytecode = True
    try:
        native = importlib.import_module('momentfm.models.moment')
        check_loaded()
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = old_bytecode
    return native, {'repo': str(repo), 'source_sha256': fingerprint(manifest),
                    'source_files': manifest}


def build_native(repo: Path, model_config: dict, mode: str,
                 horizon: int | None = None) -> torch.nn.Module:
    if mode not in {'pretrain', 'reconstruction', 'forecast', 'embedding'}:
        raise ValueError(f'Unsupported model mode: {mode}')
    if mode == 'forecast' and (not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1):
        raise ValueError('Forecast horizon must be a positive integer')
    c = deepcopy(model_config)
    if (c['seq_len'], c['patch_len'], c['patch_stride_len']) != (512, 8, 8):
        raise ValueError('Paper time geometry is seq512, patch8, stride8')
    native, provenance = _verified_native(repo)
    kwargs = {key: value for key, value in c.items() if key not in _T5_FIELDS}
    kwargs.update(t5_config={key: c[key] for key in _T5_FIELDS if key in c},
                  d_model=c['d_model'], task_name={'pretrain': 'reconstruction',
                  'forecast': 'forecasting'}.get(mode, mode),
                  transformer_type='encoder_only', randomly_initialize_backbone=False,
                  freeze_embedder=False, freeze_encoder=False, freeze_head=False)
    if mode == 'forecast':
        kwargs['forecast_horizon'] = horizon
    # Native False selects T5EncoderModel(T5Config.from_dict(...)); it still
    # initializes random weights, without creating/discarding a full T5 decoder.
    result = native.MOMENT(Namespace(**kwargs))
    count = sum(parameter.numel() for parameter in result.parameters())
    recon_count = analytic_parameter_count(c)
    if mode in {'pretrain', 'reconstruction'} and count != recon_count:
        raise ValueError(f'Native parameter count {count} differs from analytic {recon_count}')
    expected = c.get('expected_parameter_count')
    if expected is not None and expected != recon_count:
        raise ValueError(f'Expected reconstruction parameter count {expected}, actual {recon_count}')
    if mode == 'forecast':
        head_count = sum(p.numel() for p in result.head.parameters())
        if head_count != (64 * c['d_model'] + 1) * horizon:
            raise ValueError('Native forecast head geometry differs from paper contract')
    provenance.update(model_config_sha256=fingerprint(c), parameter_count=count,
                      reconstruction_parameter_count=recon_count, mode=mode,
                      initialization='random T5EncoderModel(config); no pretrained weights')
    result.moment_base_provenance = provenance
    configure_trainable(result)
    return result


def strict_load(model: torch.nn.Module, state: dict) -> None:
    """Validate all keys/shapes before touching model storage, then strict load."""
    expected = model.state_dict()
    if set(expected) != set(state):
        raise RuntimeError(f'State keys differ; missing={sorted(set(expected)-set(state))}; '
                           f'unexpected={sorted(set(state)-set(expected))}')
    for key, value in expected.items():
        if not isinstance(state[key], torch.Tensor) or value.shape != state[key].shape:
            raise RuntimeError(f'State shape differs: {key}')
    model.load_state_dict(state, strict=True)


def transfer_backbone(model: torch.nn.Module, reconstruction_state: dict) -> None:
    """Explicit non-head transfer; every non-head key must match exactly."""
    expected = model.state_dict()
    wanted = {k for k in expected if not k.startswith('head.')}
    supplied = {k for k in reconstruction_state if not k.startswith('head.')}
    if wanted != supplied:
        raise RuntimeError('Backbone state keys do not match exactly')
    merged = dict(expected)
    merged.update({k: reconstruction_state[k] for k in wanted})
    strict_load(model, merged)


def _probe_train(self, mode=True):
    if not isinstance(mode, bool):
        raise ValueError('training mode must be boolean')
    torch.nn.Module.train(self, False)
    self.head.train(mode)
    return self


def configure_linear_probe(model: torch.nn.Module) -> None:
    """Freeze/eval backbone permanently during LP; only head uses train dropout."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith('head.'))
    model.train = MethodType(_probe_train, model)
    model._moment_base_linear_probe = True
    model.moment_base_training_policy = 'LP: backbone eval; head train; head dropout retained'
    model.train(True)


def configure_trainable(model: torch.nn.Module) -> None:
    if getattr(model, '_moment_base_linear_probe', False):
        del model.__dict__['train']
        model._moment_base_linear_probe = False
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    model.moment_base_training_policy = 'all native parameters trainable'


# This extension uses the trained enhanced research MOMENT, retaining the
# audited downstream state transfer and frozen-backbone fitting helpers above.
from model_adapter import build_native
