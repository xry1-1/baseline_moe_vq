"""Indexed, streaming JSON metadata tables; bounded read-only consumer state.

JSON descriptors bind ordered row content independently of the growing SQLite
file. The finalized file gets its own SHA in the cache completion manifest.
"""
from collections import OrderedDict
from collections.abc import Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import uuid

from moment_base.common import safe_relative, sha256_file


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(',', ':'))


class TableStore:
    def __init__(self, root, writable=False):
        self.root, self.writable = Path(root), writable
        self.path = safe_relative(self.root, 'metadata.sqlite')
        self._conn = None
        self._rows = OrderedDict()
        self._packed = OrderedDict()
        self.decoded_rows = 0
        if writable:
            self.connection.executescript('''
                CREATE TABLE IF NOT EXISTS rows (
                  tab TEXT NOT NULL, ordinal INTEGER NOT NULL, key TEXT,
                  lo INTEGER, hi INTEGER, scope TEXT, alias TEXT, payload TEXT NOT NULL,
                  PRIMARY KEY(tab, ordinal));
                CREATE UNIQUE INDEX IF NOT EXISTS row_keys ON rows(tab,key);
                CREATE INDEX IF NOT EXISTS intervals ON rows(tab,lo);
                CREATE INDEX IF NOT EXISTS scopes ON rows(tab,scope);
                CREATE INDEX IF NOT EXISTS aliases ON rows(tab,alias);
            ''')
            self.connection.commit()
            self.connection.execute("DELETE FROM rows WHERE tab LIKE 'pending-%'")
            self.connection.commit()

    @property
    def connection(self):
        if self._conn is None:
            if self.writable:
                self._conn = sqlite3.connect(self.path)
                self._conn.execute('PRAGMA journal_mode=DELETE')
                self._conn.execute('PRAGMA synchronous=FULL')
            else:
                self._conn = sqlite3.connect(self.path.as_uri()+'?mode=ro&immutable=1', uri=True)
                self._conn.execute('PRAGMA query_only=ON')
            self._conn.execute('PRAGMA cache_size=-2048')
            self._conn.execute('PRAGMA temp_store=FILE')
        return self._conn

    def __getstate__(self):
        if self.writable:
            raise TypeError('Preparation metadata connection cannot be spawned')
        return dict(root=self.root, writable=False, path=self.path, _conn=None,
                    _rows=OrderedDict(), _packed=OrderedDict(), decoded_rows=0)

    def close(self):
        if self._conn is not None:
            self._conn.close(); self._conn = None
        self._rows.clear()
        self._packed.clear()

    def __enter__(self): return self
    def __exit__(self,*_): self.close()

    @property
    def stats(self):
        return dict(cached_rows=len(self._rows), decoded_rows=self.decoded_rows,
                    max_cached_rows=64, sqlite_page_cache_kib=2048)

    def decode(self, value):
        if isinstance(value, dict):
            if '$table' in value:
                return TableMap(self, value) if value['kind']=='map' else TableSequence(self, value)
            return {k: self.decode(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.decode(v) for v in value]
        return value

    def pack(self, value, force=False):
        if isinstance(value, (TableSequence, TableMap)):
            return value.descriptor
        if isinstance(value, dict):
            if force or len(value)>32:
                try:cache_key=hashlib.sha256(_json(value).encode()).hexdigest()
                except TypeError:cache_key=None
                if cache_key in self._packed:
                    self._packed.move_to_end(cache_key)
                    return self._packed[cache_key]
                writer = self.writer('map')
                for key, item in value.items():
                    writer.append(item, key=key)
                descriptor=writer.finish().descriptor
                if cache_key is not None:
                    self._packed[cache_key]=descriptor
                    while len(self._packed)>64:self._packed.popitem(last=False)
                return descriptor
            return {key: self.pack(item, force=key in {'records', 'fit_members', 'header', 'items'})
                    for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            if force or len(value)>16:
                # Literal JSON arrays need not have unique values; only explicit
                # membership sequences use string values as their lookup keys.
                return self.sequence(value,key=lambda _:None).descriptor
            return [self.pack(item) for item in value]
        return value

    def writer(self, kind='list'):
        if not self.writable:
            raise ValueError('Published metadata is read-only')
        return RowWriter(self, kind)

    def sequence(self, iterable, key=None):
        writer = self.writer()
        for value in iterable:
            writer.append(value, key=key(value) if key else value if isinstance(value,str) else None)
        return writer.finish()

    def _decode_row(self, tab, row):
        if row is None:
            raise KeyError('Metadata row absent')
        ordinal, payload = row
        key = (tab, ordinal)
        if key not in self._rows:
            self.decoded_rows += 1
            self._rows[key] = self.decode(json.loads(payload))
            while len(self._rows)>64:
                self._rows.popitem(last=False)
        self._rows.move_to_end(key)
        return self._rows[key]

    def row(self, descriptor, *, ordinal=None, key=None, sample=None):
        tab = descriptor['$table']
        if ordinal is not None:
            row = self.connection.execute('SELECT ordinal,payload FROM rows WHERE tab=? AND ordinal=?', (tab,ordinal)).fetchone()
        elif key is not None:
            row = self.connection.execute('SELECT ordinal,payload FROM rows WHERE tab=? AND key=?', (tab,str(key))).fetchone()
        else:
            row = self.connection.execute('SELECT ordinal,payload FROM rows WHERE tab=? AND lo<=? AND hi>? ORDER BY lo DESC LIMIT 1', (tab,sample,sample)).fetchone()
        return self._decode_row(tab, row)

    def verify(self, descriptor):
        digest = hashlib.sha256(); count=0
        for ordinal,key,lo,hi,scope,alias,payload in self.connection.execute(
                'SELECT ordinal,key,lo,hi,scope,alias,payload FROM rows WHERE tab=? ORDER BY ordinal', (descriptor['$table'],)):
            digest.update((_json([ordinal,key,lo,hi,scope,alias,payload])+'\n').encode())
            count += 1
        if count != descriptor['count'] or digest.hexdigest()!=descriptor['sha256']:
            raise ValueError('Metadata table row commitment mismatch')

    def verify_tree(self, value):
        if isinstance(value, (TableSequence, TableMap)):
            self.verify(value.descriptor)
            for item in value.values() if isinstance(value, TableMap) else value:
                self.verify_tree(item)
        elif isinstance(value, dict):
            for item in value.values():
                self.verify_tree(item)
        elif isinstance(value, list):
            for item in value:
                self.verify_tree(item)

    def descriptor(self):
        self.connection.commit()
        if self.connection.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('Invalid metadata database')
        self.close()
        with self.path.open('r+b') as handle:
            os.fsync(handle.fileno())
        stat=self.path.stat()
        return dict(path='metadata.sqlite', format='moment-indexed-json-sqlite-v1',
                    size=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=sha256_file(self.path))


class RowWriter:
    def __init__(self, store, kind):
        self.store,self.kind,self.name = store,kind,'pending-'+uuid.uuid4().hex
        self.count=0; self.digest=hashlib.sha256()

    def append(self, value, *, key=None, lo=None, hi=None, scope=None, alias=None):
        payload = _json(self.store.pack(value))
        key = str(key) if key is not None else None
        row = (self.count,key,lo,hi,scope,alias,payload)
        self.store.connection.execute('INSERT INTO rows VALUES (?,?,?,?,?,?,?,?)', (self.name,*row))
        self.digest.update((_json(list(row))+'\n').encode())
        self.count+=1

    def finish(self):
        digest=self.digest.hexdigest(); name='t-'+digest
        if self.store.connection.execute('SELECT 1 FROM rows WHERE tab=? LIMIT 1', (name,)).fetchone():
            self.store.verify({'$table':name,'count':self.count,'sha256':digest})
            self.store.connection.execute('DELETE FROM rows WHERE tab=?', (self.name,))
        else:
            self.store.connection.execute('UPDATE rows SET tab=? WHERE tab=?', (name,self.name))
        self.store.connection.commit()
        desc={'$table':name,'kind':self.kind,'count':self.count,'sha256':digest}
        return self.store.decode(desc)


class TableSequence(Sequence):
    def __init__(self, store, descriptor):
        self.store,self.descriptor=store,descriptor
    def __len__(self):
        return self.descriptor['count']
    def __getitem__(self, index):
        if isinstance(index,slice):
            return TableSlice(self,*index.indices(len(self)))
        if index<0: index+=len(self)
        if not 0<=index<len(self): raise IndexError(index)
        return self.store.row(self.descriptor,ordinal=int(index))
    def by_key(self,key):
        return self.store.row(self.descriptor,key=key)
    def locate(self,sample):
        return self.store.row(self.descriptor,sample=sample)
    def __deepcopy__(self,memo):
        return self


class TableSlice(Sequence):
    def __init__(self, source,start,stop,step):
        self.source,self.indices=source,range(start,stop,step)
    def __len__(self): return len(self.indices)
    def __getitem__(self,index): return self.source[self.indices[index]]


class TableMap(Mapping):
    def __init__(self,store,descriptor):
        self.store,self.descriptor=store,descriptor
    def __len__(self): return self.descriptor['count']
    def __getitem__(self,key): return self.store.row(self.descriptor,key=key)
    def __iter__(self):
        for row in self.store.connection.execute('SELECT key FROM rows WHERE tab=? ORDER BY ordinal',(self.descriptor['$table'],)):
            yield row[0]
    def __deepcopy__(self,memo): return self


class ReferencedRecords(Sequence):
    def __init__(self,sources,refs): self.sources,self.refs=sources,refs
    def __len__(self): return len(self.refs)
    def __getitem__(self,index):
        ref=self.refs[index]
        return self.sources[ref['source_id']]['records'].by_key(ref['case_id'])


def fit_streaming_scaler(store, records, mode):
    """Task2 per-record observed statistics, bounded Welford merge + disk provenance."""
    import numpy as np
    from moment_base.data import protocols
    from moment_base.common import fingerprint
    writer=store.writer(); result=None
    for record in records:
        local=protocols.fit_scaler([record],mode=mode)
        n=np.asarray(local['count'],np.int64); mu=np.asarray(local['mean']); sigma=np.asarray(local['scale'])
        if result is None:
            result={k:v for k,v in local.items() if k not in {'fit_members','identity'}}
            count=np.zeros_like(n); mean=np.zeros_like(mu); m2=np.zeros_like(mu)
        elif local['feature_ids']!=result['feature_ids']:
            raise ValueError('Scaler feature binding changed')
        # Constants have scale1 in Task2; compute local M2 directly to distinguish
        # true unit variance from the constant-feature fallback.
        values=record['values'].astype(np.float64); observed=record['observed']
        axis=0 if mode=='position' else 1
        loc_mu=np.divide(np.where(observed,values,0).sum(axis=axis),n,out=np.zeros_like(mu),where=n>0)
        centered=values-(loc_mu[None,:] if axis==0 else loc_mu[:,None])
        loc_m2=np.where(observed,centered*centered,0).sum(axis=axis)
        total=count+n; delta=loc_mu-mean
        mean+=np.divide(delta*n,total,out=np.zeros_like(mean),where=total>0)
        m2+=loc_m2+np.divide(delta*delta*count*n,total,out=np.zeros_like(mean),where=total>0)
        count=total
        writer.append(local['fit_members'][0])
    if result is None: raise ValueError('Cannot fit empty TRAIN membership')
    scale=np.sqrt(np.maximum(0,np.divide(m2,count,out=np.zeros_like(mean),where=count>0)))
    scale[scale==0]=1
    if mode=='identity': mean[:],scale[:]=0,1
    result.update(count=count.tolist(),mean=mean.tolist(),scale=scale.tolist(),fit_members=writer.finish())
    result['identity']=fingerprint(store.pack(result))
    return result


def case_plan(store, meta, records, protocol):
    """Task2 case/block rules using indexed membership tables and NumPy indices.

Only classification and Monash use this table adapter; temporal numeric sources
continue to call split_source directly. No original record lists are expanded.
"""
    import numpy as np
    from moment_base.data import protocols
    from moment_base.common import fingerprint
    dataset,kind=meta['dataset_id'],meta['kind']
    plan=dict(schema=protocols.PROTOCOL_VERSION,source_id=meta['source_id'],dataset_id=dataset,
              kind=kind,protocol=protocol,splits={},views={},scaler_fit={},
              channel_rule='all_channels; flatten_after_split_for_pretrain',excluded=[],pretrain_eligible=True,
              missing=[],source_conflicts=[],unused_ranges=[],dropped_tails=[],disclosures=[],
              scaler_policy={'mode':'channel','fit_observed_only':True,'fit_scope':'selected_train_raw_values','ddof':0})
    catalog=protocols.load_catalog()
    if kind=='classification':
        train=store.sequence(r['case_id'] for r in records if r['official_split']=='TRAIN')
        test=store.sequence(r['case_id'] for r in records if r['official_split']=='TEST')
        if not train or not test:raise ValueError('Official TRAIN/TEST required')
        border=len(train)*6//7
        selectors={'train':{'case_ids':store.sequence(train[:border])},
                   'val':{'case_ids':store.sequence(train[border:])},'test':{'case_ids':test}}
        plan['views']={'pretrain':selectors,'classification':{'train':{'case_ids':train},'test':{'case_ids':test}}}
        plan['splits']={s:v['case_ids'] for s,v in selectors.items()}
        plan['scaler_fit']={'pretrain':selectors['train'],'classification':{'case_ids':train}}
        plan['scaler_policy']=dict(mode='identity' if dataset in catalog['classification']['without_normalization'] else 'position',
            fit_observed_only=True,resize_first=512,ddof=0,fit_scope='selected_train_cases_channels_pooled_per_position',
            status='implementation_choice',reason='Official time-position features retained after fixed512 alignment; variable lengths and TEST fitting corrected')
        status=protocols.catalog_status(dataset,catalog)
        if status=='excluded_by_user':plan['excluded']=[dict(dataset_id=dataset,status=status,scope='downstream',views=['classification'])]
        elif status!='included':plan['disclosures'].append('Classification dataset is an extension outside audited official catalogs')
    elif kind=='monash':
        if not records:raise ValueError('Monash requires original cases')
        special=dataset in catalog['monash']['long_single_series']
        if special:
            if len(records)!=1:raise ValueError('Long exception requires one original case')
            rec=records[0];n=rec['time_stop']//512;key='segments'
            if n==0:raise ValueError('Long exception shorter than512')
            items=store.sequence(dict(case_id=rec['case_id'],start=i*512,stop=(i+1)*512) for i in range(n))
            if n*512!=rec['time_stop']:plan['dropped_tails']=[dict(case_id=rec['case_id'],start=n*512,stop=rec['time_stop'])]
            plan['disclosures'].append('512 blocks retain one original case identity; disjoint raw times, not independent original cases')
        else:
            items=store.sequence(r['case_id'] for r in records);n=len(items);key='case_ids'
        order=np.random.Generator(np.random.PCG64(13)).permutation(n)
        assignment=np.empty(n,dtype=np.int8)
        a,b=n*6//10,n*7//10
        assignment[order[:a]]=0;assignment[order[a:b]]=1;assignment[order[b:]]=2
        selectors={split:{key:store.sequence(items[i] for i in range(n) if assignment[i]==code)}
                   for code,split in enumerate(('train','val','test'))}
        plan['splits']={s:v[key] for s,v in selectors.items()}
        plan['views']={'pretrain':selectors,'short_forecast':selectors}
        plan['scaler_fit']={'pretrain':selectors['train'],'short_forecast':selectors['train']}
        plan['disclosures'].append('Membership RNG: numpy Generator PCG64 seed13; 60/10/30 floor boundaries')
    else:raise ValueError('Not a case-based protocol')
    plan['identity']=fingerprint(store.pack(plan))
    return plan


def validate_database(root, desc, full_verify=False):
    if desc.get('format')!='moment-indexed-json-sqlite-v1' or desc.get('path')!='metadata.sqlite':
        raise ValueError('Invalid metadata database descriptor')
    path=safe_relative(root,desc['path']); stat=path.stat()
    if stat.st_size!=desc['size'] or (not full_verify and stat.st_mtime_ns!=desc['mtime_ns']):
        raise ValueError('Metadata database stat mismatch')
    if full_verify and sha256_file(path)!=desc['sha256']:
        raise ValueError('Metadata database SHA mismatch')
    return path
