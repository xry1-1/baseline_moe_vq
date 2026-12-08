"""Streaming TS/TSF readers and bounded numeric row chunks.

No legacy reader is imported. Canonical records retain raw identities and an
explicit observation mask; absent values are zero storage, never observations.
Numeric chunks keep one case_id='series' with absolute time_start/time_stop.
The caller must hash every consumed file separately before publishing a cache.
"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from moment_base.common import safe_relative

PARSER_VERSION = 'moment-source-parser-v2'


def _number(token):
    if token is None or (isinstance(token, str) and token.strip().lower() in {'?', '', 'nan'}):
        return np.nan
    value = float(token)
    if np.isinf(value):
        raise ValueError('Infinite source value')
    return value


def _anomaly_label(token):
    """Accept textual booleans only in OUT labels; otherwise require finite 0/1."""
    boolean = token.strip().lower()
    if boolean in {'false', 'true'}:
        return int(boolean == 'true')
    value = float(token)
    if not np.isfinite(value) or value not in (0.0, 1.0):
        raise ValueError('Anomaly labels must be observed 0 or 1')
    return int(value)


def make_record(source_id, case_id, channels, channel_ids, *, case_index=0,
                official_split=None, time_start=0, **metadata):
    """Create one [C,T] float32/observed-bool record from unequal channels.

    Missing entries and right rectangular padding are zero with observed=False.
    channel_lengths distinguishes source missing entries from rectangular pad.
    All raw indices are zero-based and all intervals are half-open.
    """
    if not source_id or not case_id or not channels or len(channels) != len(channel_ids):
        raise ValueError('A record needs source, case, and named channels')
    if len(set(channel_ids)) != len(channel_ids):
        raise ValueError('Duplicate channel IDs')
    lengths = [len(channel) for channel in channels]
    if not min(lengths):
        raise ValueError('Empty source channel')
    values = np.zeros((len(channels), max(lengths)), dtype=np.float32)
    observed = np.zeros(values.shape, dtype=np.bool_)
    for c, channel in enumerate(channels):
        raw = np.asarray([_number(token) for token in channel], dtype=np.float64)
        valid = np.isfinite(raw)
        converted = raw[valid].astype(np.float32)
        if not np.isfinite(converted).all():
            raise ValueError('Source value exceeds float32 range')
        values[c, :len(raw)][valid] = converted
        observed[c, :len(raw)] = valid
    result = dict(schema='moment-source-record-v1', parser_version=PARSER_VERSION,
                  source_id=source_id, case_id=case_id, case_index=case_index,
                  official_split=official_split, channel_ids=list(channel_ids),
                  channel_lengths=lengths, values=values, observed=observed,
                  time_start=time_start, time_stop=time_start + max(lengths),
                  raw_range=[time_start, time_start + max(lengths)], label=None,
                  attributes={})
    result.update(metadata)
    return result


def _header(handle, fmt):
    metadata, attributes = {}, []
    for raw in handle:
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if not line.startswith('@'):
            raise ValueError('Source data before @data')
        key, *tail = line[1:].split(None, 1)
        key = key.lower()
        value = tail[0] if tail else ''
        if key == 'data':
            if fmt == 'tsf' and not attributes:
                raise ValueError('TSF has no attributes')
            metadata['attributes'] = attributes
            return metadata
        if key == 'attribute':
            parts = value.split()
            if len(parts) != 2 or parts[1].lower() not in {'string', 'numeric', 'date'}:
                raise ValueError('Invalid TSF attribute declaration')
            if any(a['name'] == parts[0] for a in attributes):
                raise ValueError('Duplicate TSF attribute')
            attributes.append({'name': parts[0], 'type': parts[1].lower()})
        else:
            if key in metadata:
                raise ValueError(f'Duplicate @{key}')
            metadata[key] = value
    raise ValueError('Missing @data marker')


def source_header(root: Path, relative: str, fmt: str) -> dict:
    """Read metadata only; never infer dataset completion from a header."""
    path = safe_relative(root, relative)
    if fmt not in {'ts', 'tsf'}:
        raise ValueError('source_header supports ts/tsf')
    with path.open(encoding='cp1252' if fmt == 'tsf' else 'utf-8-sig') as handle:
        return _header(handle, fmt)


def _iter_ts(path, source_id, official_split):
    with path.open(encoding='utf-8-sig') as handle:
        meta = _header(handle, 'ts')
        if meta.get('timestamps', '').lower() == 'true':
            raise NotImplementedError('TS timestamp tuples are unsupported and unverified')
        if meta.get('timestamps', '').lower() != 'false':
            raise ValueError('TS must declare @timestamps false')
        declaration = meta.get('classlabel', '').split()
        if not declaration or declaration[0].lower() not in {'true', 'false'}:
            raise ValueError('TS needs @classLabel true/false')
        labelled = declaration[0].lower() == 'true'
        labels = set(declaration[1:])
        expected_channels = int(meta['dimensions']) if 'dimensions' in meta else None
        expected_length = int(meta['serieslength']) if 'serieslength' in meta else None
        ordinal = 0
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            fields = line.split(':')
            label = fields.pop().strip() if labelled else None
            if labelled and (not label or (labels and label not in labels)):
                raise ValueError('Undeclared/empty TS class label')
            channels = [field.split(',') for field in fields]
            if expected_channels is None:
                expected_channels = len(channels)
            if len(channels) != expected_channels:
                raise ValueError('TS channel count changes')
            if expected_length is not None and any(len(c) != expected_length for c in channels):
                raise ValueError('TS declared seriesLength mismatch')
            split = official_split or 'UNSPECIFIED'
            yield make_record(source_id, f'{split}:{ordinal:08d}', channels,
                              [str(c) for c in range(len(channels))],
                              case_index=ordinal, official_split=official_split,
                              label=label, header=meta)
            ordinal += 1
        if not ordinal:
            raise ValueError('TS contains no cases')


def _horizon(value):
    if value is None:
        return None
    number = float(value)
    if not np.isfinite(number) or number <= 0 or not number.is_integer():
        raise ValueError('Forecast horizon must be a positive integer')
    return int(number)


def _iter_tsf(path, source_id):
    with path.open(encoding='cp1252') as handle:
        meta = _header(handle, 'tsf')
        attributes = meta['attributes']
        ordinal = 0
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            fields = line.split(':')
            if len(fields) != len(attributes) + 1:
                raise ValueError('TSF attribute/value count mismatch')
            attrs = {}
            for attr, value in zip(attributes, fields[:-1]):
                if attr['type'] == 'numeric':
                    value = float(value)
                    if not np.isfinite(value):
                        raise ValueError('Nonfinite numeric TSF attribute')
                elif attr['type'] == 'date':
                    value = datetime.strptime(value, '%Y-%m-%d %H-%M-%S').isoformat()
                attrs[attr['name']] = value
            horizon = _horizon(attrs.get('horizon', meta.get('horizon')))
            yield make_record(source_id, f'case:{ordinal:08d}', [fields[-1].split(',')],
                              ['0'], case_index=ordinal, attributes=attrs,
                              frequency=meta.get('frequency'), horizon=horizon,
                              header=meta)
            ordinal += 1
        if not ordinal:
            raise ValueError('TSF contains no cases')


def _iter_numeric(path, source_id, fmt, chunk_size, official_split, case_id):
    with path.open(encoding='utf-8-sig', errors='replace', newline='') as handle:
        reader = csv.reader(handle)
        try:
            first = next(reader)
        except StopIteration:
            raise ValueError('Empty numeric source') from None
        first = [field.strip() for field in first]
        if fmt == 'csv':
            if len(first) < 2 or first[0].lower() != 'date':
                raise ValueError('Long CSV must have date and named numeric header')
            channel_ids = first[1:]
            pending = None
        else:
            if len(first) != 2:
                raise ValueError('Anomaly OUT needs measurement,label columns')
            channel_ids = ['value']
            try:
                _number(first[0])
            except ValueError:
                if (first[0].lower() not in {'value', 'values', 'measurement', 'signal', 'x'}
                        or first[1].lower() not in {'label', 'labels', 'anomaly', 'is_anomaly', 'target', 'y'}):
                    raise ValueError('Unrecognized nonnumeric OUT first row') from None
                pending = None
            else:
                # A numeric measurement (signed/scientific included) is data;
                # an invalid label must raise, never trigger header skipping.
                _anomaly_label(first[1])
                pending = first
        if len(set(channel_ids)) != len(channel_ids) or any(not c for c in channel_ids):
            raise ValueError('Missing/duplicate channel names')
        rows, dates, labels = [], [], []
        offset = 0

        def record():
            extra = {'timestamps': list(dates)} if fmt == 'csv' else {'anomaly_labels': np.asarray(labels, dtype=np.int8)}
            return make_record(source_id, case_id, list(map(list, zip(*rows))), channel_ids,
                               time_start=offset, official_split=official_split, **extra)

        def source_rows():
            if pending is not None:
                yield pending
            yield from reader

        for fields in source_rows():
            if not fields or (len(fields) == 1 and not fields[0].strip()):
                continue
            if len(fields) != (len(channel_ids) + 1 if fmt == 'csv' else 2):
                raise ValueError('Numeric column count mismatch')
            if fmt == 'csv':
                dates.append(fields[0])
                rows.append([_number(v) for v in fields[1:]])
            else:
                labels.append(_anomaly_label(fields[1]))
                rows.append([_number(fields[0])])
            if len(rows) == chunk_size:
                yield record()
                offset += len(rows)
                rows, dates, labels = [], [], []
        if rows:
            yield record()
        elif not offset:
            raise ValueError('Numeric source contains no data')


def iter_source(root: Path, relative: str, fmt: str, *, official_split=None,
                chunk_size=65536, case_id=None):
    """Yield canonical cases, or bounded consecutive pieces of one numeric case.

    TS/TSF only hold the current case in RAM; CSV/OUT hold at most chunk_size
    rows. A caller must not treat numeric chunks as distinct original cases.
    relative is the POSIX source_id, validated against links/path traversal.
    Numeric case_id defaults to series. For NASA creator files pass distinct
    case_id (e.g. C-1.train and C-1.test) matching split_source metadata; all
    chunks of each creator file retain that identity. TS/TSF derive case IDs
    from the original ordinal and refuse custom case_id overrides.
    """
    path = safe_relative(root, relative)
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError('chunk_size must be positive')
    if official_split not in {None, 'TRAIN', 'TEST'}:
        raise ValueError('official_split must be TRAIN/TEST/None')
    if case_id is not None and (fmt not in {'csv', 'out'} or
                               not isinstance(case_id, str) or not case_id):
        raise ValueError('Custom case_id is only for numeric original series')
    if fmt == 'ts':
        yield from _iter_ts(path, relative, official_split)
    elif fmt == 'tsf':
        yield from _iter_tsf(path, relative)
    elif fmt in {'csv', 'out'}:
        yield from _iter_numeric(path, relative, fmt, chunk_size, official_split, case_id or 'series')
    else:
        raise ValueError(f'Unsupported source format: {fmt}')
