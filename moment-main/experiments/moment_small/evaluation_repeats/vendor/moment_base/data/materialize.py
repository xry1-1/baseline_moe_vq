"""Prepare deterministic transforms once, retaining compact raw/span storage."""
import os

import numpy as np

from moment_base.common import fingerprint, safe_relative, write_new_json
from moment_base.data import protocols
from moment_base.data.storage import artifact, read_json, validate_artifact


def segment_key(ref, start=None, stop=None):
    return fingerprint(dict(ref=ref, start=start, stop=stop))


def _store(root, name, records, tables):
    """Write one streaming, flat derived shard set; resume verified commit only."""
    relative = 'prepared/'+name
    folder = safe_relative(root, relative); folder.mkdir(parents=True, exist_ok=True)
    commit_path = relative+'/SOURCE.json'
    if safe_relative(root, commit_path).exists():
        source = tables.decode(read_json(root, commit_path))
        check = tables.pack(source); digest = check.pop('commit_identity')
        if fingerprint(check) != digest:
            raise ValueError('Derived source commit mismatch')
        for desc in source['artifacts'].values():
            validate_artifact(root, desc, full_verify=True)
        tables.verify_tree(source['records'])
        return source
    handles, dtypes, counts, metas = {}, {}, {}, tables.writer()
    pending=None
    try:
        for record in records:
            arrays = {'values': np.asarray(record['values'].T, dtype='<f4', order='C'),
                      'observed': np.asarray(record['observed'].T, dtype='|b1', order='C')}
            for key, dtype in [('raw_values', '<f4'), ('positions', '<f8'), ('labels', '|i1')]:
                if key in record:
                    values = record[key].T if key != 'labels' else record[key]
                    arrays[key] = np.asarray(values, dtype=dtype, order='C')
            if not np.isfinite(arrays['values']).all():
                raise ValueError('Nonfinite prepared source')
            if not handles:
                for key, values in arrays.items():
                    handles[key] = safe_relative(root, relative+'/'+key+'.bin').open('wb')
                    dtypes[key], counts[key] = values.dtype, 0
            if set(arrays) != set(handles):
                raise ValueError('Derived shard array contract changed')
            if pending is not None and pending['case_id'] == record['case_id']:
                meta = pending
                if meta['time_stop'] != record['time_start']:
                    raise ValueError('Derived chunks are not contiguous')
                meta['time_stop'] = record['time_stop']; meta['raw_range'][1] = record['time_stop']
                meta['channel_lengths'] = [n+record['values'].shape[1] for n in meta['channel_lengths']]
            else:
                if pending is not None:
                    metas.append(pending,key=pending['case_id'])
                meta = {k: v for k, v in record.items() if k not in
                        {'values', 'observed', 'raw_values', 'positions', 'labels', 'anomaly_labels',
                         'channel_raw_positions', 'raw_positions', 'label_offset'}}
                meta.update(source_id=name, offset=counts['values'],
                            channel_lengths=[record['values'].shape[1]]*record['values'].shape[0])
                if 'labels' in arrays:
                    meta['label_offset'] = counts['labels']
                pending=meta
            for key, values in arrays.items():
                values.tofile(handles[key]); counts[key] += values.size
        if pending is None:
            raise ValueError('Cannot materialize empty source')
        metas.append(pending,key=pending['case_id'])
        for handle in handles.values():
            handle.flush(); os.fsync(handle.fileno())
    finally:
        for handle in handles.values():
            handle.close()
    source = dict(source_id=name, records=metas.finish(),
                  artifacts={key: artifact(root, relative+'/'+key+'.bin', dtypes[key], [counts[key]]) for key in handles})
    source['commit_identity'] = fingerprint(tables.pack(source))
    write_new_json(safe_relative(root, commit_path), tables.pack(source))
    return source


def _normalized(cache, ref, scaler):
    record = cache.record(ref)
    width = max(1, 1048576//len(record['channel_ids']))
    for start in range(record['time_start'], record['time_stop'], width):
        yield protocols.apply_scaler(cache.raw(ref, start, min(record['time_stop'], start+width)), scaler)


def _discrete(cache, segments, scaler):
    for ref, start, stop in segments:
        record = cache.resized(ref, start, stop)
        out = protocols.apply_scaler(record, scaler)
        out.update(case_id=segment_key(ref, start, stop), time_start=0, time_stop=512,
                   raw_range=[0, 512], positions=record['channel_raw_positions'])
        yield out


def _pooled(cache, ref, start, stop, factor, scaler):
    key = segment_key(ref, start, stop)
    for a in range(start, stop, 512*factor):
        raw = cache.raw(ref, a, min(stop, a+512*factor))
        width = raw['values'].shape[1]; n = (width+factor-1)//factor
        # Bounded vectorized split-local pool; padding never becomes observed.
        c = len(raw['channel_ids'])
        valid = np.zeros((c, n*factor), bool); values = np.full((c, n*factor), -np.inf, np.float32)
        valid[:, :width] = raw['observed']
        values[:, :width] = np.where(raw['observed'], raw['values'], -np.inf)
        observed = valid.reshape(c, n, factor).any(axis=2)
        pooled = np.where(observed, values.reshape(c, n, factor).max(axis=2), 0)
        labels = np.zeros(n*factor, np.int8); labels[:width] = raw['anomaly_labels']
        pos = (a-start)//factor
        out = dict(raw, values=pooled, observed=observed, case_id=key,
                   time_start=pos, time_stop=pos+n, raw_range=[pos, pos+n], raw_values=pooled.copy(),
                   labels=labels.reshape(n, factor).max(axis=1))
        yield protocols.apply_scaler(out, scaler)


def materialize_views(cache):
    manifest = cache.manifest
    tables=cache.tables
    derived = manifest.setdefault('prepared_sources', {})
    for group in manifest['groups']:
        group['prepared'] = {}
        refs = group['records']
        for view, selectors in group['views'].items():
            scaler = group['scalers'][view]
            if view == 'short_forecast':
                group['prepared'][view] = {'kind': 'raw', 'items': {}}
                continue
            discrete = group['kind'] in {'classification', 'monash'}
            kind = 'pooled' if view == 'reconstruction' else 'discrete' if discrete else 'continuous'
            result = {'kind': kind, 'items': {}}
            group['prepared'][view] = result
            if kind == 'continuous':
                for ref in group['records']:
                    name = fingerprint(dict(raw=ref, source_sha=manifest['sources'][ref['source_id']]['sha256'],
                                            scaler=scaler['identity'], kind=kind))
                    if name not in derived:
                        derived[name] = _store(cache.root, name, _normalized(cache, ref, scaler),tables)
                    result['items'][segment_key(ref)] = {'source_id': name, 'case_id': ref['case_id']}
                continue
            def selected_segments():
                for selector in selectors.values():
                    if 'segments' in selector:
                        for s in selector['segments']:
                            yield [refs.by_key(s['case_id']),s['start'],s['stop']]
                    else:
                        for case in selector['case_ids']:
                            ref=refs.by_key(case); record=cache.record(ref)
                            yield [ref,record['time_start'],record['time_stop']]
            unique=tables.sequence(selected_segments(),key=lambda s:segment_key(*s))
            if kind == 'discrete':
                name = fingerprint(dict(group=group['group_id'], scaler=scaler['identity'], kind=kind,
                                        segments=unique.descriptor))
                if name not in derived:
                    derived[name] = _store(cache.root, name, _discrete(cache, unique, scaler),tables)
                writer=tables.writer('map')
                for row in unique:
                    key=segment_key(*row)
                    writer.append({'source_id':name,'case_id':key},key=key)
                result['items']=writer.finish()
            else:
                for ref,a,b in unique:
                    key=segment_key(ref,a,b)
                    raw = cache.record(ref)
                    factor = 10 if raw['time_stop']-raw['time_start'] > 2560 else 1
                    name = fingerprint(dict(key=key, scaler=scaler['identity'], kind=kind, factor=factor))
                    if name not in derived:
                        derived[name] = _store(cache.root, name, _pooled(cache, ref, a, b, factor, scaler),tables)
                    result['items'][key] = {'source_id': name, 'case_id': key}
