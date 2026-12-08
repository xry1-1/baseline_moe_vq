"""Immutable checksummed generations, advisory latest, and lifetime OS lock.

Unowned pointers are preserved verbatim. Verified generations remain readable
and writable; warnings make degraded pointer state explicit. Windows does not
provide this module's POSIX directory-fsync guarantee.
"""
from contextlib import contextmanager
import json
import os
import pickle
from pathlib import Path
import re
import threading
import uuid
import warnings

import torch

from moment_base.common import _no_links, safe_relative, sha256_file, write_new_json, publish_json
from moment_base.recovery.resume import validate_payload

SCHEMA = 'moment-checkpoint-commit-v1'
_LOCKS = {}
_GUARD = threading.RLock()
_CORRUPT_ERRORS = (OSError, ValueError, RuntimeError, EOFError, KeyError,
                   TypeError, IndexError, AttributeError, pickle.UnpicklingError)


def fsync_directory(path):
    if os.name == 'posix':
        fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)


def _after_fork():
    # Close, NEVER LOCK_UN: flock refers to the shared open-file description.
    for handle, _, _ in _LOCKS.values(): handle.close()
    _LOCKS.clear()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork)


@contextmanager
def run_lock(run):
    run = _no_links(Path(run)); run.mkdir(parents=True, exist_ok=True)
    key = str(run); owner = (os.getpid(), threading.get_ident())
    with _GUARD:
        if key in _LOCKS:
            handle, identity, depth = _LOCKS[key]
            if identity != owner: raise RuntimeError('Run writer already locked')
            _LOCKS[key] = (handle, owner, depth+1)
        else:
            path = _no_links(run/'writer.lock')
            handle = path.open('a+b')
            try:
                if os.name == 'nt':
                    import msvcrt
                    if path.stat().st_size == 0:
                        handle.write(b'0'); handle.flush()
                    handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                handle.close(); raise RuntimeError('Run writer already locked') from exc
            _LOCKS[key] = (handle, owner, 1)
    try: yield
    finally:
        with _GUARD:
            handle, identity, depth = _LOCKS[key]
            if depth > 1: _LOCKS[key] = (handle, identity, depth-1)
            else:
                # Closing owns the release. Never unlink the stable lock inode.
                handle.close(); del _LOCKS[key]


def _directory(run):
    return safe_relative(Path(run), 'checkpoints')


def _commits(directory):
    found = []
    if directory.exists():
        for path in directory.iterdir():
            match = re.fullmatch(r'generation-(\d{12})\.json', path.name)
            if match: found.append((int(match.group(1)), path))
    return sorted(found, reverse=True)


def _read(path):
    return json.loads(_no_links(path).read_text(encoding='utf-8'))


def _verified(directory, generation, path):
    c = _read(path)
    if (not isinstance(c, dict) or c.get('schema') != SCHEMA or c.get('generation') != generation
            or c.get('payload_schema') != 'moment-training-state-v1'):
        raise ValueError('Commit schema/generation')
    expected_name = f'generation-{generation:012d}.pt'
    if c['payload'] != expected_name: raise ValueError('Commit payload namespace')
    payload_path = safe_relative(directory, c['payload'])
    if payload_path.stat().st_size != c['size'] or sha256_file(payload_path) != c['sha256']:
        raise ValueError('Checkpoint checksum mismatch')
    p = torch.load(payload_path, map_location='cpu', weights_only=True)
    validate_payload(p)
    for key in ('kind','run_identity','global_step','epoch','phase'):
        if c[key] != p[key]: raise ValueError('Commit/payload claims differ')
    return c, p


def _pointer_owned(directory):
    latest = safe_relative(directory, 'latest.json')
    owner = safe_relative(directory, '.latest.json.owner.json')
    if not latest.exists() and not owner.exists(): return True
    try:
        return latest.exists() and _read(owner) == {'schema':'moment-base-json-owner-v1','target':'latest.json'}
    except (OSError, ValueError): return False


def save_checkpoint(run: Path, payload: dict) -> Path:
    p = {k:v for k,v in payload.items() if k != '_recovery'}
    validate_payload(p)
    with run_lock(run):
        directory = _directory(run); directory.mkdir(exist_ok=True)
        fsync_directory(directory.parent)
        commits = _commits(directory)
        # Include uncommitted payload names to avoid colliding after interrupted publication.
        numbers = [g for g, _ in commits]
        for path in directory.iterdir():
            match = re.fullmatch(r'generation-(\d{12})\.pt', path.name)
            if match: numbers.append(int(match.group(1)))
        generation = max(numbers, default=0)+1
        for g, path in commits:
            try: old, _ = _verified(directory, g, path)
            except _CORRUPT_ERRORS: continue
            if old['run_identity'] != p['run_identity']: raise ValueError('Checkpoint run binding mismatch')
        target = safe_relative(directory, f'generation-{generation:012d}.pt')
        temp = safe_relative(directory, f'.capture-{uuid.uuid4().hex}.tmp')
        try:
            with temp.open('xb') as handle:
                torch.save(p, handle); handle.flush(); os.fsync(handle.fileno())
            os.link(temp, target)
            fsync_directory(directory)
        finally:
            temp.unlink(missing_ok=True)
        commit = dict(schema=SCHEMA, payload_schema='moment-training-state-v1',
                      generation=generation, payload=target.name, size=target.stat().st_size,
                      sha256=sha256_file(target), **{k:p[k] for k in ('kind','run_identity','global_step','epoch','phase')})
        manifest = safe_relative(directory, f'generation-{generation:012d}.json')
        write_new_json(manifest, commit); fsync_directory(directory)
        pointer = dict(schema=SCHEMA, generation=generation, commit=manifest.name,
                       commit_sha256=sha256_file(manifest), run_identity=p['run_identity'])
        if _pointer_owned(directory):
            publish_json(directory/'latest.json', pointer); fsync_directory(directory)
        else:
            warnings.warn('Preserving unowned latest pointer; immutable generation committed', RuntimeWarning)
        _rotate(directory, p['run_identity'])
        return target


def _rotate(directory, identity):
    # Only payloads in fully verified own-run immutable manifests are eligible.
    rolling = []
    for generation, path in _commits(directory):
        try: c, _ = _verified(directory, generation, path)
        except _CORRUPT_ERRORS: continue
        if c['run_identity'] == identity and c['kind'] == 'rolling': rolling.append((path,c))
    for path, c in rolling[2:]:
        # Remove commit first: a crash leaves an ignored uncommitted payload.
        path.unlink(); fsync_directory(directory)
        safe_relative(directory, c['payload']).unlink(); fsync_directory(directory)


def load_checkpoint(run: Path, expected: dict) -> dict:
    directory = _directory(run); rejected = []; selected = None
    for generation, path in _commits(directory):
        try: commit, payload = _verified(directory, generation, path)
        except _CORRUPT_ERRORS as exc:
            rejected.append(dict(generation=generation, reason=str(exc))); continue
        # A valid different binding is NOT corruption eligible for fallback.
        for key, value in expected.items():
            if payload.get(key) != value: raise ValueError(f'Checkpoint binding mismatch: {key}')
        selected = (generation, path, commit, payload); break
    if selected is None: raise ValueError('No verified committed checkpoint')
    generation, path, commit, payload = selected
    issue = None
    try:
        if not _pointer_owned(directory): raise ValueError('unowned latest pointer')
        pointer = _read(directory/'latest.json')
        if pointer != dict(schema=SCHEMA, generation=generation, commit=path.name,
                           commit_sha256=sha256_file(path), run_identity=payload['run_identity']):
            raise ValueError('missing, stale or corrupt latest pointer')
    except (OSError, ValueError) as exc: issue = str(exc)
    if rejected or issue:
        warnings.warn(f'Checkpoint fallback/recovery: generation={generation}, step={payload["global_step"]}; '
                      f'rejected={rejected}; pointer={issue}; uncommitted update loss unknown '
                      '(normally at most checkpoint interval, excluding incomplete update)', RuntimeWarning)
    payload['_recovery'] = dict(generation=generation, checkpoint_sha256=commit['sha256'],
                               payload_path=str(directory/commit['payload']), fallback=bool(rejected or issue),
                               rejected=rejected, pointer_issue=issue, selected_step=payload['global_step'],
                               uncommitted_updates_lost=None, unmeasured_tail_seconds=None)
    return payload
