"""One-time configured public-corpus ingestion with source-level restart commits.

Preparation never reads model checkpoints. A completed source shard is reused
only after full hash verification. Incomplete source writes are discarded and
that source is reparsed; completed sources survive an interrupted preparation.
"""
import copy
import os
from pathlib import Path
import re

import numpy as np

from moment_base.common import fingerprint, safe_relative, sha256_file, write_new_json, publish_json
from moment_base.data import parsers, protocols
from moment_base.data.cache import Cache, SCHEMA, open_cache
from moment_base.data.storage import artifact, exclusive_lock, read_json, validate_artifact
from moment_base.data.tables import TableStore, ReferencedRecords, fit_streaming_scaler,case_plan

PREPARE_VERSION = 'moment-prepare-v2-indexed'
IMPUTATION = {'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'electricity', 'weather'}
_RUNTIME = {'model', 'model_config', 'batch_size', 'micro_batch', 'run_name', 'num_workers'}


def _settings(config):
    accepted = {'version', 'seed', 'seq_len', 'sources', 'required_sources', 'source_scope',
                'require_full_paper_corpus', 'chunk_size', 'full_verify'} | _RUNTIME
    if not isinstance(config, dict) or set(config)-accepted:
        raise ValueError('Unknown preparation configuration')
    protocol = {k: config.get(k, v) for k, v in
                {'version': protocols.PROTOCOL_VERSION, 'seed': 13, 'seq_len': 512}.items()}
    if protocol != {'version': protocols.PROTOCOL_VERSION, 'seed': 13, 'seq_len': 512}:
        raise ValueError('Unsupported protocol override')
    if config.get('source_scope', 'available_public_pile') != 'available_public_pile':
        raise ValueError('Unsupported source scope')
    chunk = config.get('chunk_size', 8192)
    if type(chunk) is not int or chunk <= 0:
        raise ValueError('chunk_size must be positive')
    return protocol, chunk


def _discover(root, selected=None):
    paths = []
    if selected is not None:
        if not isinstance(selected, list) or any(not isinstance(p, str) for p in selected):
            raise ValueError('sources must be explicit relative file IDs')
        paths = [safe_relative(root, p) for p in selected]
    else:
        # os.walk validates directories before descending, including junctions.
        for directory, dirs, names in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in {'.cache', '.git', '__pycache__'})
            for name in dirs:
                safe_relative(root, (Path(directory)/name).relative_to(root).as_posix())
            for name in sorted(names):
                path = safe_relative(root, (Path(directory)/name).relative_to(root).as_posix())
                if path.suffix.lower() in {'.ts', '.tsf', '.csv', '.out'}:
                    paths.append(path)
    result = []
    for path in sorted(paths):
        relative = path.relative_to(root).as_posix()
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f'Required selected source absent or empty: {relative}')
        fmt, stem = path.suffix.lower()[1:], path.stem
        spec = dict(source_id=relative, fmt=fmt, official_split=None, case_id=None)
        if fmt == 'ts':
            match = re.fullmatch(r'(.+)_(TRAIN|TEST)', stem, re.IGNORECASE)
            if not match:
                raise ValueError(f'TS requires official TRAIN/TEST filename: {relative}')
            spec.update(kind='classification', dataset_id=match[1], official_split=match[2].upper(),
                        group_id=(path.parent / match[1]).relative_to(root).as_posix())
        elif fmt == 'tsf':
            spec.update(kind='monash', dataset_id=stem, group_id=relative)
        elif fmt == 'csv' and ('autoformer' in path.parts or selected is not None):
            spec.update(kind='long_forecast', dataset_id=stem, group_id=relative)
        elif fmt == 'out':
            family = path.parent.name
            if family in {'NASA-MSL', 'NASA-SMAP'}:
                match = re.fullmatch(r'(.+)\.(train|test)', stem, re.IGNORECASE)
                if not match:
                    raise ValueError(f'NASA creator pair filename required: {relative}')
                spec.update(kind='anomaly', dataset_id=family, public_id=match[1],
                            official_split=match[2].upper(), case_id=stem,
                            group_id=(path.parent / match[1]).relative_to(root).as_posix())
            else:
                spec.update(kind='anomaly', dataset_id=family, public_id=stem, group_id=relative)
        else:
            raise ValueError(f'Unsupported source layout (not silently skipped): {relative}')
        result.append(spec)
    if not result or len({s['source_id'] for s in result}) != len(result):
        raise ValueError('Empty or duplicate selected sources')
    return result


def _write_source(source_root, stage, spec, source_sha, chunk_size, tables):
    relative = 'sources/' + fingerprint({'source_id': spec['source_id']})
    folder = safe_relative(stage, relative)
    folder.mkdir(parents=True, exist_ok=True)
    commit = relative+'/SOURCE.json'
    if safe_relative(stage, commit).exists():
        source = tables.decode(read_json(stage, commit))
        check = tables.pack(source); digest = check.pop('commit_identity')
        if fingerprint(check) != digest or source['sha256'] != source_sha:
            raise ValueError('Invalid resumed source commit')
        for desc in source['artifacts'].values():
            validate_artifact(stage, desc, full_verify=True)
        tables.verify_tree(source['records'])
        return source
    kinds = {'values': '<f4', 'observed': '|b1'}
    if spec['fmt'] == 'out':
        kinds['labels'] = '|i1'
    handles = {}
    records, count, label_count, pending = tables.writer(), 0, 0, None
    try:
        for kind in kinds:
            # Only uncommitted files under this writer-owned source folder.
            path = safe_relative(stage, relative+'/'+kind+'.bin')
            handles[kind] = path.open('wb')
        for rec in parsers.iter_source(source_root, spec['source_id'], spec['fmt'],
                                       official_split=spec['official_split'], case_id=spec['case_id'],
                                       chunk_size=chunk_size):
            v, mask = rec['values'], rec['observed']
            if v.shape != mask.shape or not np.isfinite(v).all() or v.size == 0:
                raise ValueError('Invalid numeric source record')
            if pending is not None and pending['case_id'] == rec['case_id']:
                old = pending
                if old['time_stop'] != rec['time_start'] or old['channel_ids'] != rec['channel_ids']:
                    raise ValueError('Noncontiguous original-series chunks')
                old['time_stop'] = rec['time_stop']; old['raw_range'][1] = rec['time_stop']
                old['channel_lengths'] = [a+b for a, b in zip(old['channel_lengths'], rec['channel_lengths'])]
                old['observed_count'] += int(mask.sum())
            else:
                if rec['time_start'] != 0:
                    raise ValueError('Duplicate or nonzero-start original case')
                if pending is not None:
                    records.append(pending,key=pending['case_id'])
                meta = {k: copy.deepcopy(val) for k, val in rec.items()
                        if k not in {'values', 'observed', 'timestamps', 'anomaly_labels'}}
                meta.update(offset=count, observed_count=int(mask.sum()))
                if 'labels' in kinds:
                    meta['label_offset'] = label_count
                pending=meta
            np.asarray(v.T, dtype='<f4', order='C').tofile(handles['values'])
            np.asarray(mask.T, dtype='|b1', order='C').tofile(handles['observed'])
            count += v.size
            if 'labels' in kinds:
                np.asarray(rec['anomaly_labels'], dtype='|i1').tofile(handles['labels'])
                label_count += v.shape[1]
        if pending is None:
            raise ValueError('Source contains no records')
        records.append(pending,key=pending['case_id'])
        for handle in handles.values():
            handle.flush(); os.fsync(handle.fileno())
    finally:
        for handle in handles.values():
            handle.close()
    if sha256_file(safe_relative(source_root, spec['source_id'])) != source_sha:
        raise ValueError('Source changed during parsing')
    source = dict(source_id=spec['source_id'], sha256=source_sha, records=records.finish(),
                  artifacts={kind: artifact(stage, relative+'/'+kind+'.bin', dtype,
                                            [label_count if kind == 'labels' else count])
                             for kind, dtype in kinds.items()})
    source['commit_identity'] = fingerprint(tables.pack(source))
    write_new_json(safe_relative(stage, commit), tables.pack(source))
    return source


def _groups(specs, sources, protocol, tables):
    grouped = {}
    for spec in specs:
        grouped.setdefault(spec['group_id'], []).append(spec)
    groups = []
    for group_id, items in grouped.items():
        first = items[0]
        refs = tables.sequence((dict(source_id=s['source_id'], case_id=r['case_id']) for s in items
                for r in sources[s['source_id']]['records']), key=lambda r:r['case_id'])
        records = ReferencedRecords(sources,refs)
        meta = dict(source_id=group_id, dataset_id=first['dataset_id'], kind=first['kind'])
        if first['kind'] == 'classification':
            roles = [s['official_split'] for s in items]
            if sorted(roles) != ['TEST', 'TRAIN']:
                raise ValueError('Classification requires exactly one official TRAIN and TEST file')
            # Official order within each split is preserved, independent of file sorting.
        elif first['kind'] == 'monash':
            pass
        elif first['dataset_id'] in {'NASA-MSL', 'NASA-SMAP'}:
            if len(records) != 2 or {r['official_split'] for r in records} != {'TRAIN', 'TEST'}:
                raise ValueError('NASA requires complete creator TRAIN/TEST pair')
            for r in records:
                role = r['official_split'].lower()
                meta[role+'_length'], meta[role+'_case_id'] = r['time_stop'], r['case_id']
        else:
            if len(records) != 1:
                raise ValueError('Numeric file must remain one original series')
            meta.update(length=records[0]['time_stop'], filename=Path(first['source_id']).name)
        plan = (case_plan(tables,meta,records,protocol) if first['kind'] in {'classification','monash'}
                else protocols.split_source(meta,protocol))
        group = dict(group_id=group_id, dataset_id=first.get('public_id', first['dataset_id']),
                     family=first['dataset_id'], kind=first['kind'], records=refs, plan=plan,
                     views=copy.deepcopy(plan['views']), scaler_fit=copy.deepcopy(plan['scaler_fit']),
                     scalers={}, labels={}, derived_protocol={})
        if first['kind'] == 'classification':
            group['labels'] = protocols.label_mapping(r for r in records if r['official_split'] == 'TRAIN')
            for r in records:
                protocols.encode_label(r['label'], group['labels'])
        if first['kind'] == 'long_forecast' and first['dataset_id'] in IMPUTATION:
            group['views']['imputation'] = copy.deepcopy(plan['views']['pretrain'])
            group['scaler_fit']['imputation'] = copy.deepcopy(plan['scaler_fit']['pretrain'])
            group['derived_protocol']['imputation'] = 'Owned split-local512 windows: TRAIN/VAL stride1 (one left-padded sample if short); TEST stride512 with retained left-padded tail; no forecast history overlap'
        if first['kind'] == 'anomaly':
            group['derived_protocol']['reconstruction'] = {
                'pool': 'observed_max', 'labels': 'max_OR', 'factor': 10,
                'threshold_original_length_strictly_greater': 2560,
                'pool_within_owned_split': True, 'partial_bin': 'retain',
                'windows': 'owned_split_local512', 'stride': {'train':1,'val':1,'test':512},
                'short_split': 'one_left_padded_sample', 'test_tail': 'retain_left_pad', 'pad_raw_index': -1,
                'pretrain': 'unpooled_stride1'}
        if first['kind'] == 'monash':
            pre = plan['views']['pretrain']
            if first['dataset_id'].startswith(('m3_', 'm4_')):
                ids = pre['train']['case_ids']
                train, val = [], []
                order = []
                if first['dataset_id'].startswith('m4_'):
                    order = np.random.Generator(np.random.PCG64(13)).permutation(len(ids))
                    boundary = len(ids)*9//10
                    train = tables.sequence(ids[int(i)] for i in np.sort(order[:boundary]))
                    val = tables.sequence(ids[int(i)] for i in np.sort(order[boundary:]))
                    order = tables.sequence(int(i) for i in order)
                def unseen_cases():
                    for record in records:
                        try:ids.by_key(record['case_id'])
                        except KeyError:yield record['case_id']
                test = tables.sequence(unseen_cases())
                group['views']['short_forecast'] = {s: {'case_ids': cases} for s, cases in
                                                     [('train', train), ('val', val), ('test', test)]}
                group['scaler_fit']['short_forecast'] = {'case_ids': []}
                group['derived_protocol']['short_forecast'] = dict(
                    source='M4' if first['dataset_id'].startswith('m4_') else 'M3_target_only',
                    seed=13, rng='numpy.Generator.PCG64', numpy_version=np.__version__,
                    source60_order=order, train=train, val=val, test=test,
                    target='lastH raw points; context last512 strictly before target',
                    output='Raw X and raw Y; external identity scaler; native RevIN uses observed visible history only')
            else:
                # Other TSF collections remain pretraining sources; no invented short task.
                group['views'].pop('short_forecast', None)
                group['scaler_fit'].pop('short_forecast', None)
        groups.append(tables.decode(tables.pack(group)))
    return groups


def prepare_cache(source_root: Path, shared_root: Path, protocol: dict) -> Path:
    source_root, shared_root = Path(source_root).absolute(), Path(shared_root).absolute()
    config = protocol; protocol, chunk_size = _settings(config)
    safe_relative(source_root, 'root-check'); safe_relative(shared_root, 'root-check')
    if shared_root.is_relative_to(source_root) or source_root.is_relative_to(shared_root):
        raise ValueError('Raw source and cache roots must be separate')
    required = config.get('required_sources', [])
    protocols.require_complete(protocols.audit_required(source_root, required))
    catalog = protocols.load_catalog()
    additional = protocols.audit_required(source_root, catalog['required_additional_collections'])
    if config.get('require_full_paper_corpus'):
        protocols.require_complete(additional)
        raise NotImplementedError('Full paper-corpus scope requires separately verified FRED/epidemic formats and unresolved catalog entries')
    specs = _discover(source_root, config.get('sources'))
    consumed = {s['source_id'] for s in specs}
    for required_id in required:
        path = safe_relative(source_root, required_id)
        needed = {required_id} if path.is_file() else {s['source_id'] for s in _discover(path)}
        if path.is_dir():
            needed = {required_id.rstrip('/')+'/'+p for p in needed}
        if not needed <= consumed:
            raise ValueError('Required sources are absent from consumed selection')
    stats = {s['source_id']: {'size': safe_relative(source_root, s['source_id']).stat().st_size,
                             'mtime_ns': safe_relative(source_root, s['source_id']).stat().st_mtime_ns}
             for s in specs}
    versions = dict(prepare=PREPARE_VERSION, parser=parsers.PARSER_VERSION,
                    transform=protocols.TRANSFORM_VERSION, numpy=np.__version__,
                    source_code={name: sha256_file(Path(__file__).parent/name) for name in
                                 ('parsers.py', 'protocols.py', 'prepare.py', 'cache.py', 'storage.py', 'materialize.py', 'tables.py')},
                    catalog=fingerprint(catalog))
    settings = dict(protocol=protocol, versions=versions, required_sources=sorted(required), specs=specs)
    stat_key = fingerprint(dict(settings=settings, stats=stats))
    shared_root.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(shared_root/'prepare.lock'):
        index = 'indices/'+stat_key+'.json'
        if safe_relative(shared_root, index).is_file() and not config.get('full_verify', False):
            pointer = read_json(shared_root, index)
            root = safe_relative(shared_root, pointer['version'])
            with open_cache(root) as cache:
                if cache.identity != pointer['identity']:
                    raise ValueError('Cache index identity mismatch')
            return root
        hashes = {s['source_id']: sha256_file(safe_relative(source_root, s['source_id'])) for s in specs}
        identity = fingerprint(dict(settings=settings, sources=hashes))
        destination = safe_relative(shared_root, identity)
        if destination.exists():
            with open_cache(destination, full_verify=config.get('full_verify', False)):
                pass
            publish_json(safe_relative(shared_root, index), dict(identity=identity, version=identity))
            return destination
        stage = safe_relative(shared_root, '.building-'+identity)
        owner = dict(schema=SCHEMA, identity=identity)
        if stage.exists():
            if read_json(stage, 'OWNER.json') != owner:
                raise ValueError('Unknown preparation staging directory')
        else:
            stage.mkdir(); write_new_json(stage/'OWNER.json', owner)
        if (stage/'COMPLETE.json').exists():
            with open_cache(stage,full_verify=True):pass
            os.rename(stage,destination)
            publish_json(safe_relative(shared_root,index),dict(identity=identity,version=identity))
            return destination
        with TableStore(stage,writable=True) as tables:
            sources = {s['source_id']: _write_source(source_root, stage, s, hashes[s['source_id']], chunk_size,tables) for s in specs}
            groups = _groups(specs, sources, protocol,tables)
            manifest = dict(schema=SCHEMA, identity=identity, metadata_layout='moment-indexed-json-sqlite-v1',source_scope='available_public_pile',
                        paper_corpus_complete=False, settings=settings, source_stats=stats,
                        sources=sources, groups=groups,
                        coverage=dict(selected_sources=list(hashes), selected_complete=True,
                                      missing_branches=additional['missing'],
                                      paper_catalog_discrepancy=catalog['classification']['paper_discrepancy'],
                                      extra_tsf_sources=[s['source_id'] for s in specs if s['fmt']=='tsf' and Path(s['source_id']).name not in catalog['monash']['files']]),
                        invalid_sample_policy='Retain masked samples; has_valid_target=false explicitly marks no observed target. Consumers must not count invalid entries as truth.',
                        fast_verification='Source size+mtime and immutable artifact size+mtime; full_verify hashes every selected raw source and shard',
                        storage='Raw time-major flat shards; original-case offsets; no stored overlapping windows')
            with Cache(stage, manifest, tables=tables) as cache:
                for group in groups:
                    for view, selector in group['scaler_fit'].items():
                        mode = group['plan']['scaler_policy']['mode']
                        if view == 'short_forecast':
                            rec = cache.record(group['records'][0]); c = len(rec['channel_ids'])
                            scaler = dict(schema='moment-scaler-v1', mode='identity', count=[0]*c,
                                          mean=[0.]*c, scale=[1.]*c, channel_ids=rec['channel_ids'],
                                          feature_ids=rec['channel_ids'], fit_members=[],
                                          transform_version=protocols.TRANSFORM_VERSION)
                            scaler['identity'] = fingerprint(tables.pack(scaler))
                        else:
                            scaler = fit_streaming_scaler(tables,cache.selected(group, selector, resize=group['kind']=='classification'),mode)
                        group['scalers'][view] = scaler
                from moment_base.data.materialize import materialize_views
                materialize_views(cache)
            with Cache(stage, manifest, tables=tables) as cache:
                manifest['count_horizons'] = {'forecast': 96, 'short_forecast': 'per-record TSF horizon'}
                cache.prepare_indexes()
            packed=tables.pack(manifest)
            packed['sources']=tables.pack(manifest['sources'],force=True)
            packed['prepared_sources']=tables.pack(manifest['prepared_sources'],force=True)
            packed['groups']=tables.sequence(manifest['groups'],key=lambda g:g['group_id']).descriptor
            packed['metadata_database']=tables.descriptor()
            manifest=packed
        # Completed metadata can exist after an interrupted final publication.
        if (stage/'manifest.json').exists():
            old=read_json(stage,'manifest.json')
            if old.get('identity')!=identity or old.get('schema')!=SCHEMA:
                raise ValueError('Unknown interrupted manifest')
            # No COMPLETE exists here. Physical SQLite page layout may differ
            # after retry; logical row commitments and data identity remain fixed.
            (stage/'manifest.json').unlink()
            write_new_json(stage/'manifest.json',manifest)
        else:
            write_new_json(stage/'manifest.json', manifest)
        commit = dict(schema=SCHEMA, identity=identity, manifest_sha256=sha256_file(stage/'manifest.json'))
        if (stage/'COMPLETE.json').exists():
            if read_json(stage, 'COMPLETE.json') != commit:
                raise ValueError('Invalid interrupted complete marker')
        else:
            write_new_json(stage/'COMPLETE.json', commit)
        with open_cache(stage, full_verify=True):
            pass
        os.rename(stage, destination)
        publish_json(safe_relative(shared_root, index), dict(identity=identity, version=identity))
        return destination
