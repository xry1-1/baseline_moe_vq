"""Crash-consistent per-case inference log, policy and metric commits.

Only pointer.json makes a transaction visible. Orphan next-case chunks/states
are ignored after a crash. All committed chunks are checksum-verified on resume.
No existing downstream artifacts are written by this module.
"""
from __future__ import annotations
import hashlib
import io
import json
import os
from pathlib import Path
import uuid
import numpy as np
import torch


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def fsync_dir(path):
    if os.name != 'nt':
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_bytes(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '-' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('xb') as file:
            writer(file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
        fsync_dir(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      indent=2).encode('utf-8')
    atomic_bytes(path, lambda stream: stream.write(data))


class Recorder:
    def __init__(self, root, binding):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.binding = binding
        bound = self.root / 'binding.json'
        if bound.exists():
            if json.loads(bound.read_text(encoding='utf-8')) != binding:
                raise ValueError('Inference output binding differs; use another output name')
        else:
            write_json(bound, binding)
        self.state = {'cursor': 0}
        self.pointer = None
        pointer = self.root / 'pointer.json'
        if pointer.exists():
            for attempt in range(8):
                self.pointer = json.loads(pointer.read_text(encoding='utf-8'))
                state_path = self.root / self.pointer['path']
                try:
                    snapshot = state_path.read_bytes()
                except FileNotFoundError:
                    if json.loads(pointer.read_text(encoding='utf-8')) == self.pointer:
                        raise ValueError('Committed inference state is missing')
                    continue  # A live writer committed and reclaimed the prior state.
                if hashlib.sha256(snapshot).hexdigest() != self.pointer['sha256']:
                    raise ValueError('Inference state checksum mismatch')
                # The byte snapshot survives a concurrent writer reclaiming its file.
                self.state = torch.load(io.BytesIO(snapshot), map_location='cpu', weights_only=False)
                break
            else:
                raise RuntimeError('Writer advanced during collection; retry collect')
            if self.state['cursor'] != self.pointer['cursor']:
                raise ValueError('Inference cursor differs from committed state')
            for _ in self.chunks():
                pass

    def chunks(self):
        for index in range(self.state['cursor']):
            name = f'chunks/case-{index:08d}'
            meta = json.loads((self.root / (name + '.json')).read_text(encoding='utf-8'))
            path = self.root / (name + '.npz')
            if meta['cursor'] != index + 1 or digest(path) != meta['sha256']:
                raise ValueError(f'Committed inference chunk checksum/cursor mismatch: {path}')
            yield path, meta

    def commit(self, index, arrays, metadata, state):
        if index != self.state['cursor'] or state['cursor'] != index + 1:
            raise ValueError('Nonsequential inference transaction')
        values = {key: np.asarray(value) for key, value in arrays.items()}
        if any(value.dtype.hasobject for value in values.values()):
            raise ValueError('Object arrays are not allowed in inference logs')
        name = f'chunks/case-{index:08d}'
        path = self.root / (name + '.npz')
        atomic_bytes(path, lambda file: np.savez_compressed(file, **values))
        info = dict(metadata, cursor=index+1, sha256=digest(path),
                    arrays={k: {'shape': list(v.shape), 'dtype': str(v.dtype)}
                            for k,v in values.items()})
        write_json(self.root / (name + '.json'), info)
        state_name = 'states/' + uuid.uuid4().hex + '.pt'
        state_path = self.root / state_name
        atomic_bytes(state_path, lambda file: torch.save(state, file))
        pointer = dict(cursor=index+1, path=state_name, sha256=digest(state_path))
        write_json(self.root / 'pointer.json', pointer)
        previous = self.pointer
        self.state, self.pointer = state, pointer
        # Only unreferenced state snapshots are reclaimed, after pointer commit.
        if previous:
            self._reclaim(self.root / previous['path'])
        for orphan in (self.root / 'states').glob('*.pt'):
            if orphan.name != state_path.name:
                self._reclaim(orphan)

    @staticmethod
    def _reclaim(path):
        try:
            path.unlink(missing_ok=True)
        except PermissionError:
            # Windows may briefly hold a reader's open file; retry next commit.
            pass


def model_digest(model):
    """Hash all parameters AND persistent buffers in exact stored dtype."""
    value = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        value.update(key.encode('utf-8'))
        value.update(str((str(tensor.dtype), tuple(tensor.shape))).encode('ascii'))
        value.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return value.hexdigest()
