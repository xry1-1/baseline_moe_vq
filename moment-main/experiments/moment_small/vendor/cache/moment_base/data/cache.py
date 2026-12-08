"""Read-only raw mmap cache and compact span-index datasets.

Each mmap access copies only requested values before an LRU eviction can close
the mapping. Dataset workers rebuild their own bounded LRU after pickle/spawn.
"""
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Sequence
import math
from pathlib import Path

import numpy as np

from moment_base.common import fingerprint, sha256_file, safe_relative
from moment_base.data import protocols
from moment_base.data.storage import read_json, validate_artifact
from moment_base.data.tables import TableStore,TableSequence,validate_database

SCHEMA = 'moment-shared-data-v1'
VIEWS = {'pretrain', 'forecast', 'classification', 'short_forecast', 'imputation', 'reconstruction'}


def open_cache(root: Path, *, full_verify=False, max_open_files=16):
    root = Path(root)
    if not safe_relative(root, 'COMPLETE.json').is_file():
        raise ValueError('Cache is not committed')
    complete = read_json(root, 'COMPLETE.json')
    if complete.get('schema') != SCHEMA or sha256_file(safe_relative(root, 'manifest.json')) != complete['manifest_sha256']:
        raise ValueError('Invalid cache manifest commit')
    packed = read_json(root, 'manifest.json')
    if packed.get('metadata_layout')!='moment-indexed-json-sqlite-v1':
        raise ValueError('Unsupported cache metadata layout')
    validate_database(root,packed['metadata_database'],full_verify)
    tables=TableStore(root)
    try:
        manifest = tables.decode(packed)
        if manifest.get('schema') != SCHEMA or manifest.get('identity') != complete.get('identity'):
            raise ValueError('Cache identity mismatch')
        for collection in ('sources','prepared_sources'):
            for source in manifest.get(collection,{}).values():
                for desc in source['artifacts'].values():
                    validate_artifact(root, desc, full_verify)
        return Cache(root, manifest, max_open_files=max_open_files,tables=tables,owns_tables=True)
    except BaseException:
        tables.close()
        raise


class Cache:
    def __init__(self, root, manifest, *, max_open_files=16,tables=None,owns_tables=False):
        if type(max_open_files) is not int or max_open_files < 1:
            raise ValueError('max_open_files must be positive')
        self.root, self.manifest = Path(root), manifest
        self.identity = manifest['identity']
        self.max_open_files, self._maps = max_open_files, OrderedDict()
        self.tables=tables
        self._owns_tables=owns_tables

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_maps'] = OrderedDict()
        return state

    @property
    def open_file_count(self):
        return len(self._maps)

    @property
    def metadata_stats(self):
        return self.tables.stats

    def source(self,source_id):
        try: return self.manifest['sources'][source_id]
        except KeyError: return self.manifest.get('prepared_sources',{})[source_id]

    def group(self,group_id):
        groups=self.manifest['groups']
        if isinstance(groups,TableSequence): return groups.by_key(group_id)
        return next(g for g in groups if g['group_id']==group_id)

    def _take(self, source_id, kind, indices):
        desc = self.source(source_id)['artifacts'][kind]
        key = desc['path']
        if key not in self._maps:
            while len(self._maps) >= self.max_open_files:
                _, old = self._maps.popitem(last=False)
                old._mmap.close()
            self._maps[key] = np.memmap(safe_relative(self.root, key), dtype=desc['dtype'], mode='r', shape=tuple(desc['shape']))
        self._maps.move_to_end(key)
        return np.array(self._maps[key][indices], copy=True)

    def record(self, ref):
        return self.source(ref['source_id'])['records'].by_key(ref['case_id'])

    def raw(self, ref, start=None, stop=None, channel=None):
        rec = self.record(ref)
        start = rec['time_start'] if start is None else start
        stop = rec['time_stop'] if stop is None else stop
        if not rec['time_start'] <= start < stop <= rec['time_stop']:
            raise ValueError('Raw slice outside case')
        c = len(rec['channel_ids'])
        a, b = start-rec['time_start'], stop-rec['time_start']
        take = slice(rec['offset']+a*c, rec['offset']+b*c)
        channels = list(range(c)) if channel is None else [channel]
        if channel is not None:
            take = rec['offset']+np.arange(a, b)*c+channel
        result = dict(rec, values=self._take(ref['source_id'], 'values', take).reshape(-1, len(channels)).T,
                      observed=self._take(ref['source_id'], 'observed', take).reshape(-1, len(channels)).T,
                      time_start=start, time_stop=stop, raw_range=[start, stop],
                      channel_ids=[rec['channel_ids'][i] for i in channels],
                      channel_lengths=[max(0, min(rec['channel_lengths'][i], b)-a) for i in channels])
        for kind in ('raw_values', 'positions'):
            if kind in self.source(ref['source_id'])['artifacts']:
                result[kind] = self._take(ref['source_id'], kind, take).reshape(-1, len(channels)).T
        if 'label_offset' in rec:
            result['anomaly_labels'] = self._take(ref['source_id'], 'labels', slice(rec['label_offset']+a, rec['label_offset']+b))
        return result

    def resized(self, ref, start, stop, mode='interpolate'):
        """Gather at most 1024 source points per channel even for huge TS cases."""
        rec = self.record(ref)
        c = len(rec['channel_ids'])
        v, valid = np.zeros((c, 512), np.float32), np.zeros((c, 512), bool)
        positions = np.full((c, 512), -1., np.float64)
        for ch, n in enumerate(rec['channel_lengths']):
            n = max(0, min(n + rec['time_start'], stop)-start)
            if not n:
                continue
            if n <= 512:
                loc, dest = np.arange(n), slice(512-n, 512)
            else:
                loc = np.arange(n-512, n) if mode == 'history' else np.linspace(0, n-1, 512)
                dest = slice(None)
            lo, hi = np.floor(loc).astype(np.int64), np.ceil(loc).astype(np.int64)
            offsets = rec['offset'] + (start-rec['time_start']+np.concatenate((lo, hi)))*c + ch
            points = self._take(ref['source_id'], 'values', offsets)
            masks = self._take(ref['source_id'], 'observed', offsets)
            k = len(loc); good = masks[:k] & masks[k:]
            v[ch, dest] = np.where(good, points[:k]*(1-(loc-lo))+points[k:]*(loc-lo), 0)
            valid[ch, dest] = good
            positions[ch, dest] = start+loc
        return dict(rec, values=v, observed=valid, time_start=start, time_stop=stop,
                    raw_range=[start, stop], channel_raw_positions=positions,
                    channel_ids=list(rec['channel_ids']),
                    transform_version=protocols.TRANSFORM_VERSION, transform_mode=mode)

    def selected(self, group, selector, *, resize=False):
        refs = group['records']
        segments = selector.get('segments')
        if segments is None:
            segments = (dict(case_id=case, start=self.record(refs.by_key(case))['time_start'],
                             stop=self.record(refs.by_key(case))['time_stop']) for case in selector.get('case_ids', []))
        for seg in segments:
            ref = refs.by_key(seg['case_id'])
            if resize:
                yield self.resized(ref, seg['start'], seg['stop'])
            else:
                # Bounded Welford input; chunks do not change source/case IDs.
                width = max(1, 1048576 // len(self.record(ref)['channel_ids']))
                for start in range(seg['start'], seg['stop'], width):
                    yield self.raw(ref, start, min(seg['stop'], start+width))

    def dataset(self, view, split, dataset_id=None, horizon=0):
        return CachedDataset(self, view, split, dataset_id, horizon)

    def prepare_indexes(self):
        indexes={}; counts={}
        for view in sorted(VIEWS):
            indexes[view]={};counts[view]={}
            for split in ('train','val','test'):
                ds=CachedDataset(self,view,split,horizon=96 if view=='forecast' else 0)
                indexes[view][split]=dict(spans=ds.spans,groups=ds._group_ranges,
                                         count=len(ds),identity=ds.identity)
                counts[view][split]=len(ds)
        self.manifest['dataset_indexes']=indexes
        self.manifest['counts']=counts

    def close(self):
        for mapping in self._maps.values():
            mapping._mmap.close()
        self._maps.clear()
        if self._owns_tables and self.tables is not None:
            self.tables.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class CachedDataset:
    def __init__(self, cache, view, split, dataset_id=None, horizon=0):
        if view not in VIEWS or split not in {'train', 'val', 'test'}:
            raise ValueError('Unknown view/split')
        if type(horizon) is not int or horizon < 0 or (view == 'forecast' and horizon == 0):
            raise ValueError('Invalid horizon')
        self.cache, self.view, self.split = cache, view, split
        self.dataset_id, self.horizon = dataset_id, horizon
        if 'dataset_indexes' in cache.manifest:
            base=cache.manifest['dataset_indexes'][view][split]
            ranges=[]
            if dataset_id is not None:
                groups=base['groups']
                try: ranges=[groups.by_key(dataset_id)]
                except KeyError:
                    tab=groups.descriptor['$table']
                    for row in cache.tables.connection.execute('SELECT ordinal,payload FROM rows WHERE tab=? AND alias=? ORDER BY ordinal',(tab,dataset_id)):
                        ranges.append(cache.tables._decode_row(tab,row))
            self.spans=SpanSelection(base['spans'],ranges if dataset_id is not None else None,base['count'])
            if view=='forecast' and horizon!=96:
                self.spans=ForecastSelection(self.spans,horizon)
            self._length=self.spans.sample_count
            self.identity=fingerprint(dict(base=base['identity'],dataset_id=dataset_id,horizon=horizon))
            return
        writer=cache.tables.writer();group_writer=cache.tables.writer()
        self._length=0
        self.skipped = []
        bindings = []
        for group in cache.manifest['groups']:
            group_sample_start=self._length; group_span_start=writer.count
            if dataset_id is not None and dataset_id not in {group['dataset_id'], group['group_id']}:
                continue
            if any(view in exclusion.get('views', []) for exclusion in group['plan']['excluded']):
                continue
            selector = group['views'].get(view, {}).get(split)
            if selector is None:
                continue
            bindings.append({'group_id': group['group_id'], 'selector': selector,
                             'scaler': group['scalers'][view]['identity']})
            refs = group['records']
            segments = selector.get('segments')
            if segments is None:
                segments = (dict(case_id=case, start=cache.record(refs.by_key(case))['time_start'],
                                 stop=cache.record(refs.by_key(case))['time_stop']) for case in selector.get('case_ids', []))
            for seg in segments:
                ref = refs.by_key(seg['case_id']); rec = cache.record(ref)
                start, stop = seg['start'], seg['stop']; length = stop-start
                if length <= 0:
                    continue
                mode, stride, count, factor, h = 'resize', 0, 1, 1, horizon
                if view == 'forecast':
                    mode, stride, start = 'forecast', 1, max(start, 512)
                    count = max(0, stop-start-h+1)
                elif view == 'short_forecast':
                    h = horizon or rec.get('horizon') or 0
                    if h <= 0 or length <= h:
                        raise ValueError('Short forecast needs a positive horizon and nonempty history')
                    mode, start = 'forecast', stop-h
                elif view in {'imputation', 'reconstruction'}:
                    mode, stride = 'blocks', 512 if split=='test' else 1
                    factor = 10 if view == 'reconstruction' and rec['time_stop']-rec['time_start'] > 2560 else 1
                    points=math.ceil(length/factor)
                    count = math.ceil(points/512) if split=='test' else max(1,points-511)
                elif view == 'pretrain' and group['kind'] in {'long_forecast', 'anomaly'}:
                    mode, stride, count = 'windows', 1, max(1, length-511)
                channels = len(rec['channel_ids']) if view == 'pretrain' else 1
                # Keep owned forecast intervals even when H96 has no targets:
                # a smaller requested H can make them eligible after reopening.
                if count or view=='forecast':
                    from moment_base.data.materialize import segment_key
                    materialized = group['prepared'][view]
                    if materialized['kind'] == 'raw':
                        prepared_ref = ref
                    else:
                        key = segment_key(ref) if materialized['kind']=='continuous' else segment_key(ref, seg['start'], seg['stop'])
                        prepared_ref = materialized['items'][key]
                    writer.append(dict(group_id=group['group_id'], ref=ref, start=start, stop=stop,
                                           mode=mode, stride=stride, count=count, channels=channels,
                                           factor=factor, horizon=h, prepared_ref=prepared_ref,sample_lo=self._length),
                                  lo=self._length,hi=self._length+count*channels)
                    self._length+=count*channels
            if writer.count>group_span_start:
                group_writer.append(dict(group_id=group['group_id'],sample_start=group_sample_start,
                                         sample_stop=self._length,span_start=group_span_start,span_stop=writer.count),
                                    key=group['group_id'],alias=group['dataset_id'])
        self.spans=writer.finish(); self._group_ranges=group_writer.finish()
        self.identity = fingerprint(dict(cache=cache.identity, view=view, split=split,
                                         dataset_id=dataset_id, horizon=horizon, bindings=cache.tables.pack(bindings)))

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        if not isinstance(index, (int, np.integer)):
            raise TypeError('Dataset indices are integers')
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        span=self.spans.locate(int(index)); offset=index-span['sample_lo']
        ch, pos = divmod(offset, span['count'])
        group, ref = self.cache.group(span['group_id']), span['ref']
        scaler = group['scalers'][self.view]
        a, b, mode = span['start'], span['stop'], span['mode']
        if self.view=='short_forecast' and self.horizon:
            span=dict(span,horizon=self.horizon);a=b-self.horizon
            if a<=self.cache.record(ref)['time_start']:
                raise ValueError('Short forecast has no visible history for horizon')
        target, y, y_valid, y_raw, labels, raw_ranges = None, None, None, None, None, None
        prepared_ref = span['prepared_ref']
        selected_channel = ch if self.view=='pretrain' else None
        if mode == 'forecast':
            target = a+pos*span['stride']; end = target+span['horizon']
            raw = self.cache.raw(ref, target, end)
            y_raw, y_valid = raw['values'].copy(), raw['observed'].copy()
            y = self.cache.raw(prepared_ref, target, end)['values']
            history_start = max(self.cache.record(ref)['time_start'], target-512)
            x = self.cache.raw(prepared_ref, history_start, target)
            a, b = history_start, target
        elif mode == 'blocks':
            factor = span['factor']; point=pos*span['stride']
            a += point*factor; b = min(b, a+512*factor)
            n = math.ceil((b-a)/factor)
            if self.view == 'reconstruction':
                x = self.cache.raw(prepared_ref, point, point+n)
                y_raw = x['raw_values']
                labels = np.pad(x['anomaly_labels'], (512-n, 0))
            else:
                x = self.cache.raw(prepared_ref, a, b)
                y_raw = self.cache.raw(ref, a, b)['values']
            raw_ranges = np.full((512, 2), -1, np.int64)
            raw_ranges[-n:, 0] = a+np.arange(n)*factor
            raw_ranges[-n:, 1] = np.minimum(raw_ranges[-n:, 0]+factor, b)
            x['positions'] = np.tile(raw_ranges[-n:, 0], (x['values'].shape[0], 1))
            y_raw = np.pad(y_raw, ((0, 0), (512-n, 0)))
        else:
            if mode == 'windows':
                a += pos; b = min(b, a+512)
                x = self.cache.raw(prepared_ref, a, b, channel=selected_channel)
            else:
                x = self.cache.raw(prepared_ref, 0, 512, channel=selected_channel)
        values, valid, channels = x['values'], x['observed'], list(x['channel_ids'])
        positions = x.get('positions')
        if positions is None:
            positions = np.tile(np.arange(a, b, dtype=np.float64), (len(channels), 1))
        pad = 512-values.shape[1]
        if pad:
            values = np.pad(values, ((0, 0), (pad, 0)))
            valid = np.pad(valid, ((0, 0), (pad, 0)))
            positions = np.pad(positions, ((0, 0), (pad, 0)), constant_values=-1)
        if mode == 'blocks':
            y, y_valid = values.copy(), valid.copy()
        label = self.cache.record(ref).get('label')
        label = group['labels'][label] if label is not None else None
        return dict(x=values, x_valid=valid, y=y, y_valid=y_valid, label=label,
                    sample_id=f'{self.identity}:{int(index)}', source_id=ref['source_id'], case_id=ref['case_id'],
                    channel_ids=channels, target_start=target, raw_range=[a, b],
                    raw_positions=positions, raw_index_ranges=raw_ranges, anomaly_labels=labels,
                    y_raw=y_raw, scaler_identity=scaler['identity'], view_identity=self.identity,
                    observed_count=int(valid.sum()), has_valid_target=bool((y_valid if y_valid is not None else valid).any()))


class SpanSelection(Sequence):
    def __init__(self,source,ranges,total):
        self.source,self.ranges=source,ranges
        self.sample_count=total if ranges is None else sum(r['sample_stop']-r['sample_start'] for r in ranges)
    def __len__(self):
        return len(self.source) if self.ranges is None else sum(r['span_stop']-r['span_start'] for r in self.ranges)
    def __getitem__(self,index):
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        if self.ranges is None:return self.source[index]
        for r in self.ranges:
            count=r['span_stop']-r['span_start']
            if index<count:return self.source[r['span_start']+index]
            index-=count
        raise IndexError(index)
    def locate(self,index):
        if self.ranges is None:return self.source.locate(index)
        previous=0
        for r in self.ranges:
            count=r['sample_stop']-r['sample_start']
            if index<previous+count:
                span=self.source.locate(r['sample_start']+index-previous)
                return dict(span,sample_lo=span['sample_lo']-r['sample_start']+previous)
            previous+=count
        raise IndexError(index)


class ForecastSelection(Sequence):
    """H-dependent long-CSV ranges; one entry per source, never per case/window."""
    def __init__(self,source,horizon):
        self.rows=[];self.prefix=[];self.sample_count=0
        for span in source:
            count=max(0,span['stop']-span['start']-horizon+1)
            if count:
                self.rows.append(dict(span,horizon=horizon,count=count,sample_lo=self.sample_count))
                self.prefix.append(self.sample_count);self.sample_count+=count*span['channels']
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):return self.rows[index]
    def locate(self,index):return self.rows[bisect_right(self.prefix,index)-1]
