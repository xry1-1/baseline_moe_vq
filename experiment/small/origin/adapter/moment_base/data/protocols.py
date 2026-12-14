"""Frozen source ownership, observation-preserving transforms and TRAIN scalers.

split_source consumes metadata only, never dense data or expanded channels.
All time intervals are zero-based half-open raw source intervals. The returned
view/scaler selectors are serializable and must be persisted in cache manifests.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np

from moment_base.common import fingerprint, safe_relative

PROTOCOL_VERSION = 'moment-data-protocol-v1'
TRANSFORM_VERSION = 'moment-observed-transform-v1'
_SPLITS = ('train', 'val', 'test')


def load_catalog() -> dict:
    return json.loads((Path(__file__).parent.parent / 'configs' / 'catalog.json').read_text(encoding='utf-8'))


def catalog_status(dataset_id: str, catalog=None) -> str:
    """Return downstream classification catalog status, not source eligibility."""
    catalog = load_catalog() if catalog is None else catalog
    classification = catalog['classification']
    if dataset_id in classification['excluded_by_user']:
        return 'excluded_by_user'
    if dataset_id in classification['ucr'] or dataset_id in classification['uea']:
        return 'included'
    return 'extension_requires_explicit_selection'


def audit_required(root: Path, required: list[str]) -> dict:
    """Exact paths only; another collection is never a missing-source substitute."""
    present, missing = [], []
    for relative in required:
        path = safe_relative(root, relative)
        found = path.is_file() and path.stat().st_size > 0
        if path.is_dir():
            found = False
            for descendant in path.rglob('*'):
                # Validate every descendant before inspecting bytes or suffix;
                # keep scanning after a valid file so later links cannot hide.
                candidate = safe_relative(root, descendant.relative_to(root).as_posix())
                if ('.cache' not in candidate.parts and candidate.is_file() and
                        candidate.stat().st_size > 0 and
                        candidate.suffix.lower() in {'.csv', '.ts', '.tsf', '.out', '.npy'}):
                    found = True
        if found:
            present.append(relative)
        else:
            missing.append({'source_id': relative, 'status': 'missing',
                            'reason': 'Required actual source absent or empty; no substitution allowed'})
    return {'complete': not missing, 'present': present, 'missing': missing}


def require_complete(audit: dict) -> None:
    if not audit.get('complete') or audit.get('missing'):
        raise FileNotFoundError(f'Required sources missing: {audit.get("missing")}')


def _ids(values):
    values = list(values)
    if any(not isinstance(v, str) or not v for v in values) or len(set(values)) != len(values):
        raise ValueError('Case IDs must be unique nonempty strings')
    return values


def _length(value):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError('Source lengths must be positive integers')
    return value


def _segment(case, start, stop):
    return {'case_id': case, 'start': start, 'stop': stop}


def _time_views(result, boundaries, cases, history=False):
    selectors = {split: {'segments': [_segment(cases[split], *boundaries[split])]}
                 for split in _SPLITS}
    result['splits'] = boundaries
    result['views']['pretrain'] = selectors
    task = 'forecast' if history else 'reconstruction'
    result['views'][task] = {s: dict(v) for s, v in selectors.items()}
    if history:
        for split in _SPLITS:
            start = boundaries[split][0]
            result['views'][task][split]['history_start'] = max(0, start - 512)
    result['scaler_fit'] = {'pretrain': selectors['train'], task: selectors['train']}


def split_source(source_meta: dict, protocol: dict) -> dict:
    """Freeze raw ownership before channel expansion.

    Metadata kinds:
    long_forecast: dataset_id,length[,case_id='series']; classification:
    train_case_ids,test_case_ids; monash: case_ids[,lengths for five long cases];
    anomaly: NASA train_length/test_length and train_case_id/test_case_id, or
    KDD21 length/filename. Generic anomaly: length (temporal60/10/30), or an
    explicitly supplied creator_train_length to preserve a creator boundary.
    protocol may contain only version=PROTOCOL_VERSION, seed=13, seq_len=512;
    changing agreed fractions is refused instead of silently ignoring settings.
    """
    defaults = {'version': PROTOCOL_VERSION, 'seed': 13, 'seq_len': 512}
    if not isinstance(protocol, dict) or any(k not in defaults or v != defaults[k]
                                            for k, v in protocol.items()):
        raise ValueError('Unsupported protocol override')
    meta = source_meta
    if not isinstance(meta.get('source_id'), str) or not meta['source_id']:
        raise ValueError('source_id is required')
    dataset = meta['dataset_id']
    result = dict(schema=PROTOCOL_VERSION, source_id=meta['source_id'], dataset_id=dataset,
                  kind=meta['kind'], protocol=defaults, splits={}, views={}, scaler_fit={},
                  channel_rule='all_channels; flatten_after_split_for_pretrain',
                  excluded=[], pretrain_eligible=True,
                  missing=[], source_conflicts=[], unused_ranges=[],
                  dropped_tails=[], disclosures=[],
                  scaler_policy={'mode': 'channel', 'fit_observed_only': True,
                                 'fit_scope': 'selected_train_raw_values', 'ddof': 0})
    kind = meta['kind']
    if kind == 'long_forecast':
        length = _length(meta['length'])
        case = meta.get('case_id', 'series')
        if dataset in {'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'}:
            unit = 4 if dataset.startswith('ETTm') else 1
            a, b, c = 8640 * unit, 11520 * unit, 14400 * unit
            if length < c:
                raise ValueError('ETT shorter than fixed official boundary')
            if length > c:
                result['unused_ranges'] = [[c, length]]
        else:
            a, c = length * 7 // 10, length
            b = length - length * 2 // 10
        _time_views(result, {'train': [0, a], 'val': [a, b], 'test': [b, c]},
                    dict.fromkeys(_SPLITS, case), history=True)
        result['disclosures'].append('All forecast channels are a user-approved extension of paper F1.1; no cross-channel attention.')
    elif kind == 'classification':
        train, test = _ids(meta['train_case_ids']), _ids(meta['test_case_ids'])
        if set(train) & set(test) or not train or not test:
            raise ValueError('Official TRAIN/TEST need disjoint nonempty case IDs')
        border = len(train) * 6 // 7
        pre = {'train': {'case_ids': train[:border]}, 'val': {'case_ids': train[border:]},
               'test': {'case_ids': test}}
        result['views'] = {'pretrain': pre, 'classification': {
            'train': {'case_ids': train}, 'test': {'case_ids': test}}}
        result['splits'] = {s: v['case_ids'] for s, v in pre.items()}
        result['scaler_fit'] = {'pretrain': pre['train'], 'classification': {'case_ids': train}}
        catalog = load_catalog()
        result['scaler_policy'] = {
            'mode': 'identity' if dataset in catalog['classification']['without_normalization'] else 'position',
            'fit_observed_only': True, 'resize_first': 512, 'ddof': 0,
            'fit_scope': 'selected_train_cases_channels_pooled_per_position',
            'status': 'implementation_choice',
            'reason': 'Official time-position features retained after fixed512 alignment; variable lengths and TEST fitting corrected'}
        status = catalog_status(dataset, catalog)
        if status == 'excluded_by_user':
            result['excluded'].append({'dataset_id': dataset, 'status': status,
                                       'scope': 'downstream', 'views': ['classification']})
        elif status != 'included':
            result['disclosures'].append('Classification dataset is an extension outside audited official catalogs')
    elif kind == 'monash':
        cases = _ids(meta['case_ids'])
        if not cases:
            raise ValueError('Monash requires original case IDs')
        special = dataset in load_catalog()['monash']['long_single_series']
        selectors = {}
        if special:
            lengths = meta['lengths']
            if len(cases) != 1 or len(lengths) != 1:
                raise ValueError('Long single-series exception must contain exactly one original case')
            length = _length(lengths[0])
            count = length // 512
            if not count:
                raise ValueError('Long exception shorter than one512 block')
            items = [_segment(cases[0], i * 512, (i + 1) * 512) for i in range(count)]
            if count * 512 != length:
                result['dropped_tails'] = [_segment(cases[0], count * 512, length)]
            key = 'segments'
            result['disclosures'].append('512 blocks retain one original case identity; disjoint raw times, not independent original cases')
        else:
            items, key = cases, 'case_ids'
        order = np.random.Generator(np.random.PCG64(13)).permutation(len(items))
        a, b = len(items) * 6 // 10, len(items) * 7 // 10
        for split, indices in zip(_SPLITS, (order[:a], order[a:b], order[b:])):
            # Sort within split to preserve stable source traversal after seeded membership.
            selectors[split] = {key: [items[int(i)] for i in sorted(indices)]}
        result['splits'] = {s: v[key] for s, v in selectors.items()}
        result['views'] = {'pretrain': selectors, 'short_forecast': selectors}
        result['scaler_fit'] = {'pretrain': selectors['train'], 'short_forecast': selectors['train']}
        result['disclosures'].append('Membership RNG: numpy Generator PCG64 seed13; 60/10/30 floor boundaries')
    elif kind == 'anomaly':
        if dataset in {'NASA-MSL', 'NASA-SMAP'}:
            train, test = _length(meta['train_length']), _length(meta['test_length'])
            a = train * 6 // 7
            cases = {'train': meta['train_case_id'], 'val': meta['train_case_id'],
                     'test': meta['test_case_id']}
            if cases['train'] == cases['test']:
                raise ValueError('NASA creator files require distinct identities')
            boundaries = {'train': [0, a], 'val': [a, train], 'test': [0, test]}
        else:
            length = _length(meta['length'])
            if dataset == 'KDD21':
                match = re.fullmatch(r'(\d{3})_UCR_Anomaly_.+_(\d+)_(\d+)_(\d+)\.out',
                                     Path(meta['filename']).name)
                if not match:
                    raise ValueError('Invalid KDD21 filename')
                number, train = int(match[1]), int(match[2])
                if not 1 <= number <= 250:
                    raise ValueError('KDD21 ID outside audited1..250')
                if number in {32, 140}:
                    result['excluded'].append({'id': number, 'status': 'excluded_by_official_subset',
                                               'scope': 'downstream', 'views': ['reconstruction'],
                                               'reason': 'Original official source does not explain why'})
                if number in {140, 176, 180, 193}:
                    result['source_conflicts'].append({'id': number, 'status': 'source_conflict',
                        'official_lp': [0.4, 0.3, 0.3], 'chosen': 'creator_TRAIN_6:1_then_creator_TEST',
                        'reason': 'User-confirmed protocol overrides official LP special fractions'})
            elif 'creator_train_length' in meta:
                train = _length(meta['creator_train_length'])
            else:
                a, b = length * 6 // 10, length - length * 3 // 10
                _time_views(result, {'train': [0, a], 'val': [a, b], 'test': [b, length]},
                            dict.fromkeys(_SPLITS, meta.get('case_id', 'series')))
                result['disclosures'].append('Generic anomaly temporal60/10/30, floor TRAIN/TEST and VAL remainder; entire last row retained')
                result['identity'] = fingerprint(result)
                return result
            if not 0 < train < length:
                raise ValueError('Creator TRAIN boundary outside source')
            a = train * 6 // 7
            boundaries = {'train': [0, a], 'val': [a, train], 'test': [train, length]}
            cases = dict.fromkeys(_SPLITS, meta.get('case_id', 'series'))
        _time_views(result, boundaries, cases)
    else:
        raise ValueError(f'Unsupported source kind: {kind}')
    result['identity'] = fingerprint(result)
    return result


def forecast_windows(plan: dict, split: str, horizon: int, stride=1):
    """Yield history/target intervals; every target lies wholly in its split.

    The first train target waits for512 raw history observations. Validation and
    TEST may use earlier history, which never changes target ownership.
    """
    if split not in _SPLITS or horizon <= 0 or stride <= 0:
        raise ValueError('Invalid split/horizon/stride')
    start, stop = plan['splits'][split]
    for target in range(max(start, 512), stop - horizon + 1, stride):
        yield dict(context_start=target - 512, context_stop=target,
                   target_start=target, target_stop=target + horizon)


def slice_record(record: dict, start: int, stop: int) -> dict:
    """Slice by absolute raw time before resampling, forbidding cross-split fit."""
    if 'transform_version' in record:
        raise ValueError('Cannot slice transformed positions as raw time')
    origin = record['time_start']
    if not origin <= start < stop <= record['time_stop']:
        raise ValueError('Slice outside raw record interval')
    a, b = start - origin, stop - origin
    result = dict(record, values=record['values'][:, a:b].copy(),
                  observed=record['observed'][:, a:b].copy(), time_start=start,
                  time_stop=stop, raw_range=[start, stop],
                  channel_lengths=[max(0, min(v, b) - a) for v in record['channel_lengths']])
    for key in ('timestamps', 'anomaly_labels'):
        if key in record:
            result[key] = record[key][a:b].copy()
    return result


def resize_record(record: dict, length=512, mode='interpolate') -> dict:
    """Long case channels interpolate; history crops last512; short left-pad.

    A resampled point is observed only when both adjacent raw endpoints are
    observed (or the exact raw point is observed). No interpolation bridges a
    missing endpoint. This function receives an already-owned slice; it cannot
    see later splits. channel_raw_positions maps each channel to original time;
    -1 denotes padding. raw_positions is the longest-channel convenience map.
    """
    if 'transform_version' in record:
        raise ValueError('Record is already transformed; use its original raw record')
    if mode not in {'interpolate', 'history'} or length <= 0:
        raise ValueError('Invalid transform mode/length')
    values = np.zeros((len(record['channel_ids']), length), dtype=np.float32)
    observed = np.zeros(values.shape, dtype=np.bool_)
    positions = np.full(values.shape, -1.0, dtype=np.float64)
    for c, n in enumerate(record['channel_lengths']):
        if n == 0:
            continue
        if n <= length:
            loc = np.arange(n, dtype=np.float64)
            dest = slice(length - n, length)
        else:
            loc = np.linspace(0, n - 1, length) if mode == 'interpolate' else np.arange(n - length, n, dtype=np.float64)
            dest = slice(None)
        lo, hi = np.floor(loc).astype(np.int64), np.ceil(loc).astype(np.int64)
        valid = record['observed'][c, lo] & record['observed'][c, hi]
        weight = loc - lo
        v = record['values'][c, lo] * (1 - weight) + record['values'][c, hi] * weight
        values[c, dest] = np.where(valid, v, 0)
        observed[c, dest] = valid
        positions[c, dest] = loc + record['time_start']
    longest = int(np.argmax(record['channel_lengths']))
    result = dict(record, values=values, observed=observed,
                  channel_raw_positions=positions, raw_positions=positions[longest].copy(),
                  transform_version=TRANSFORM_VERSION, transform_mode=mode,
                  transformed_length=length)
    # Per-time ancillary arrays still describe RAW time and are not resampled labels.
    # In particular no interpolated anomaly labels become evaluation ground truth.
    return result


def label_mapping(train_records) -> dict:
    mapping = {}
    for record in train_records:
        if record.get('official_split') != 'TRAIN' or record.get('label') is None:
            raise ValueError('Label map must come from labelled official TRAIN cases')
        label = record['label']
        if label not in mapping:
            mapping[label] = len(mapping)
    if not mapping:
        raise ValueError('Empty TRAIN labels')
    return mapping


def encode_label(label: str, mapping: dict) -> int:
    if label not in mapping:
        raise ValueError(f'TEST label absent from TRAIN mapping: {label!r}')
    return mapping[label]


def fit_scaler(records, mode='channel') -> dict:
    """Observed-only population mean/std; caller passes scaler_fit selectors.

    channel pools over raw time per named channel; position pools resized512
    records and channels per position (classification official orientation).
    Uses parallel Welford merges in float64, not unstable E[x²]-E[x]².
    TEST records are refused as an additional misuse guard. Identity mode is
    recorded for the34 official normalization exceptions.
    """
    if mode not in {'channel', 'position', 'identity'}:
        raise ValueError('Unknown scaler mode')
    count = mean = m2 = channel_ids = None
    members = []
    for record in records:
        if record.get('official_split') == 'TEST':
            raise ValueError('Cannot fit a scaler to TEST')
        v, mask = record['values'].astype(np.float64), record['observed']
        if mode == 'position' and v.shape[1] != 512:
            raise ValueError('Position scalers require resize512 first')
        axis = 0 if mode == 'position' else 1
        if count is None:
            channel_ids = list(record['channel_ids'])
            size = v.shape[1] if mode == 'position' else v.shape[0]
            count, mean, m2 = np.zeros(size, dtype=np.int64), np.zeros(size), np.zeros(size)
        if mode != 'position' and channel_ids != record['channel_ids']:
            raise ValueError('Scaler channel order mismatch')
        n = mask.sum(axis=axis, dtype=np.int64)
        if len(n) != len(count):
            raise ValueError('Scaler feature shape mismatch')
        local_mean = np.divide(np.where(mask, v, 0).sum(axis=axis), n,
                               out=np.zeros(len(n)), where=n > 0)
        centered = v - (local_mean[None, :] if axis == 0 else local_mean[:, None])
        local_m2 = np.where(mask, centered * centered, 0).sum(axis=axis)
        total = count + n
        delta = local_mean - mean
        mean += np.divide(delta * n, total, out=np.zeros(len(n)), where=total > 0)
        m2 += local_m2 + np.divide(delta * delta * count * n, total,
                                   out=np.zeros(len(n)), where=total > 0)
        count = total
        members.append({'source_id': record['source_id'], 'case_id': record['case_id'],
                        'raw_range': record['raw_range'],
                        'channel_ids': list(record['channel_ids']),
                        'observed_count': int(mask.sum())})
    if count is None:
        raise ValueError('Cannot fit empty TRAIN membership')
    variance = np.divide(m2, count, out=np.zeros(len(count)), where=count > 0)
    scale = np.sqrt(np.maximum(variance, 0))
    scale[scale == 0] = 1
    if mode == 'identity':
        mean[:], scale[:] = 0, 1
    result = dict(schema='moment-scaler-v1', mode=mode, count=count.tolist(),
                  mean=mean.tolist(), scale=scale.tolist(), channel_ids=channel_ids,
                  feature_ids=([f'position:{i:03d}' for i in range(len(count))]
                               if mode == 'position' else list(channel_ids)),
                  fit_members=members, transform_version=TRANSFORM_VERSION)
    result['identity'] = fingerprint(result)
    return result


def apply_scaler(record: dict, scaler: dict) -> dict:
    v = record['values']
    mean, scale = np.asarray(scaler['mean']), np.asarray(scaler['scale'])
    if scaler['mode'] == 'position':
        if len(mean) != v.shape[1]:
            raise ValueError('Position scaler length mismatch')
    else:
        if scaler['channel_ids'] != record['channel_ids']:
            raise ValueError('Scaler channel order mismatch')
        mean, scale = mean[:, None], scale[:, None]
    values = np.where(record['observed'], (v - mean) / scale, 0).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite scaled value')
    return dict(record, values=values, observed=record['observed'].copy(), scaler_identity=scaler['identity'])
