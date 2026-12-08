"""Run-owned immutable uint32/64 mmap epoch orders; no consumption mutation."""
import os
from pathlib import Path

import numpy as np

from moment_base.common import fingerprint, safe_relative, sha256_file, write_new_json
from moment_base.data.storage import artifact, exclusive_lock, read_json, validate_artifact


def _identity(binding, desc, numpy_version):
    # Filesystem mtimes differ between runs; content geometry and path do not.
    relevant = {key: desc[key] for key in ('path', 'dtype', 'shape', 'size', 'sha256')}
    return fingerprint(dict(binding=binding, artifact=relevant, numpy_version=numpy_version))


class EpochOrder:
    def __init__(self, cache, view, epoch, order_root: Path, seed=13):
        if type(epoch) is not int or epoch < 0 or type(seed) is not int or seed < 0:
            raise ValueError('Epoch and seed must be nonnegative integers')
        root = Path(order_root).absolute()
        if root.is_relative_to(cache.root.absolute()) or cache.root.absolute().is_relative_to(root):
            raise ValueError('Order directory must be run-owned, separate from shared cache')
        ds = cache.dataset(view, 'train')
        n = len(ds)
        if not n:
            raise ValueError('Cannot order an empty training view')
        binding = dict(schema='moment-epoch-order-v1', cache_identity=cache.identity,
                       view_identity=ds.identity, view=view, epoch=epoch, seed=seed,
                       count=n, algorithm='numpy.Generator.PCG64.shuffle-mmap-v1',
                       dtype='<u4' if n <= np.iinfo(np.uint32).max else '<u8')
        name = fingerprint(binding)
        root.mkdir(parents=True, exist_ok=True)
        path = safe_relative(root, name+'.bin'); commit_path = safe_relative(root, name+'.json')
        with exclusive_lock(safe_relative(root, name+'.lock')):
            if commit_path.exists():
                commit = read_json(root, commit_path.name)
                desc = commit['artifact']
                if any(desc.get(key) != value for key, value in
                       {'path': path.name, 'dtype': binding['dtype'], 'shape': [n],
                        'size': n*np.dtype(binding['dtype']).itemsize}.items()):
                    raise ValueError('Order artifact descriptor differs from expected order')
                if commit['binding'] != binding or _identity(binding, desc, commit['numpy_version']) != commit['identity']:
                    raise ValueError('Order binding mismatch')
                verified_path = validate_artifact(root, desc, full_verify=True)
            else:
                # Incomplete arrays are never consumed. Rebuild only this uncommitted order.
                mapping = np.memmap(path, dtype=binding['dtype'], mode='w+', shape=(n,))
                try:
                    for start in range(0, n, 1048576):
                        mapping[start:min(n, start+1048576)] = np.arange(start, min(n, start+1048576), dtype=binding['dtype'])
                    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, epoch])))
                    rng.shuffle(mapping)
                    mapping.flush()
                finally:
                    mapping._mmap.close()
                with path.open('r+b') as handle:
                    os.fsync(handle.fileno())
                desc = artifact(root, path.name, binding['dtype'], [n])
                commit = dict(binding=binding, artifact=desc, numpy_version=np.__version__,
                              identity=_identity(binding, desc, np.__version__))
                write_new_json(commit_path, commit)
                verified_path = validate_artifact(root, desc, full_verify=True)
        self.identity, self.metadata = commit['identity'], commit
        self.indices = np.memmap(verified_path, dtype=desc['dtype'], mode='r', shape=tuple(desc['shape']))

    def iter_from(self, consumed):
        if type(consumed) is not int or not 0 <= consumed <= len(self.indices):
            raise ValueError('Consumed cursor outside epoch')
        for i in range(consumed, len(self.indices)):
            yield int(self.indices[i])

    def close(self):
        if not self.indices._mmap.closed:
            self.indices._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
