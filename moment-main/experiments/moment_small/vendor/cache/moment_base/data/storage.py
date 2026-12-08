"""Shared cache/order filesystem primitives; no pickle or writable mmap readers."""
from contextlib import contextmanager
import json
import os
from pathlib import Path

import numpy as np

from moment_base.common import safe_relative, sha256_file


@contextmanager
def exclusive_lock(path):
    """Nonblocking OS lock, released by the OS after process death (no stale PID)."""
    path = safe_relative(Path(path).parent, Path(path).name)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a+b')
    handle.seek(0, 2)
    if handle.tell() == 0:
        handle.write(b'0'); handle.flush()
    handle.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError(f'Another writer holds {path}') from None
    try:
        yield
    finally:
        handle.seek(0)
        if os.name == 'nt':
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def read_json(root, relative):
    with safe_relative(root, relative).open(encoding='utf-8') as handle:
        return json.load(handle)


def artifact(root, relative, dtype, shape):
    path = safe_relative(root, relative)
    stat = path.stat()
    result = dict(path=relative, dtype=np.dtype(dtype).str, shape=list(shape),
                  size=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=sha256_file(path))
    validate_artifact(root, result)
    return result


def validate_artifact(root, desc, full_verify=False):
    path = safe_relative(root, desc['path'])
    dtype = np.dtype(desc['dtype'])
    if dtype.str not in {'<f4', '<f8', '|b1', '|i1', '<u4', '<u8'}:
        raise ValueError('Unsafe or unsupported shard dtype')
    shape = desc['shape']
    if not shape or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError('Invalid shard shape')
    expected = int(np.prod(shape, dtype=object)) * dtype.itemsize
    stat = path.stat()
    if stat.st_size != expected or stat.st_size != desc['size']:
        raise ValueError('Shard size/shape mismatch')
    if full_verify:
        if sha256_file(path) != desc['sha256']:
            raise ValueError('Shard SHA mismatch')
    elif stat.st_mtime_ns != desc['mtime_ns']:
        raise ValueError('Shard stat changed; explicit full verification required')
    return path
