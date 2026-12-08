"""Canonical identities and fail-closed local artifact publication.

Atomic namespace publication is distinct from power-loss durability. A write is
fsynced before publication; Windows does not expose portable directory fsync.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import uuid

SOURCE_ROOT = Path(__file__).resolve().parent
_EXCLUDE = {'runs', '_scratch', '__pycache__', '.git', '.pytest_cache'}
_RESERVED = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)),
             *(f'LPT{i}' for i in range(1, 10))}


def _json_bytes(value: dict) -> bytes:
    if not isinstance(value, dict):
        raise TypeError('JSON contracts require a dictionary')
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def fingerprint(value: dict) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _no_links(path: Path) -> Path:
    path = Path(os.path.abspath(path))
    for item in (path, *path.parents):
        if item.is_symlink() or (hasattr(item, 'is_junction') and item.is_junction()):
            raise ValueError(f'Linked artifact path is forbidden: {item}')
    return path


def safe_relative(root: Path, relative: str) -> Path:
    """Resolve a cache/run artifact ID, forbidding absolute/drive/link escapes."""
    if not isinstance(relative, str) or not relative or '\\' in relative or ':' in relative:
        raise ValueError('Artifact IDs must be relative POSIX paths')
    rel = PurePosixPath(relative)
    if rel.is_absolute() or '..' in rel.parts or relative in {'.', ''}:
        raise ValueError('Unsafe artifact ID')
    base = _no_links(Path(root))
    path = _no_links(base.joinpath(*rel.parts))
    if not path.is_relative_to(base):
        raise ValueError('Artifact escapes its root')
    return path


def sha256_file(path: Path) -> str:
    path = _no_links(Path(path))
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def _stage(path: Path, value: dict) -> Path:
    data = _json_bytes(value)
    path = _no_links(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        with temp.open('xb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return temp


def write_new_json(path: Path, value: dict) -> None:
    """Publish immutable JSON exclusively; an existing target is never replaced."""
    path = _no_links(Path(path))
    temp = _stage(path, value)
    try:
        # Atomic exclusive creation on POSIX and NTFS; no check-then-replace race.
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def publish_json(path: Path, value: dict) -> None:
    """Publish a mutable tool-owned pointer/progress file.

    First publication records a hidden ownership sidecar. Existing files without
    this sidecar are refused, including an interrupted first publication.
    """
    path = _no_links(Path(path))
    owner = path.with_name(f'.{path.name}.owner.json')
    expected = {'schema': 'moment-base-json-owner-v1', 'target': path.name}
    if not path.exists():
        if owner.exists():
            raise FileExistsError(f'Orphan ownership marker: {owner}')
        write_new_json(path, value)
        write_new_json(owner, expected)
        return
    _no_links(owner)
    try:
        owned = json.loads(owner.read_text(encoding='utf-8')) == expected
    except (OSError, ValueError):
        owned = False
    if not owned:
        raise FileExistsError(f'Refusing to replace an unowned file: {path}')
    temp = _stage(path, value)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def source_manifest(root: Path) -> dict:
    """Hash source-relative files without run state, scratch, or bytecode."""
    root = _no_links(Path(root))
    files = {}
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(name for name in dirs if name not in _EXCLUDE)
        for name in dirs:
            _no_links(Path(directory) / name)
        for name in sorted(names):
            if name.endswith(('.pyc', '.pyo')):
                continue
            path = Path(directory) / name
            files[path.relative_to(root).as_posix()] = sha256_file(path)
    return files


def source_fingerprint(root: Path) -> str:
    return fingerprint(source_manifest(root))


class RunPaths:
    """Run storage is always relative to this tool's source, never cwd/project."""
    def __init__(self, project: Path, run_name: str):
        if (not isinstance(run_name, str) or
                not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', run_name) or
                run_name.endswith('.') or run_name.split('.')[0].upper() in _RESERVED):
            raise ValueError('Unsafe run name')
        self.project = _no_links(Path(project))
        self.source = _no_links(SOURCE_ROOT)
        # Shared historical workspace names (awei_moment_small_20261012) do not
        # own this experiment. Refuse Small roots themselves and descendants of
        # the protected moment_small / moment_paper_small experiment families.
        roots = (self.project, self.source)
        if (any('small' in root.name.lower() for root in roots) or
                any(re.fullmatch(r'moment_(?:paper_)?small(?:_.*)?', part, re.IGNORECASE)
                    for root in roots for part in root.parts)):
            raise ValueError('Old Small paths cannot own a Base-paper run')
        self.shared = self.project / 'experiments' / 'shared_data'
        self.run = _no_links(self.source / 'runs' / run_name)
        self.run_name = run_name
        marker = self.run / 'OWNER.json'
        expected = {'schema': 'moment-base-paper-run-owner-v1',
                    'tool': 'moment_base', 'run_name': run_name}
        try:
            self.run.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            try:
                _no_links(marker)
                valid = json.loads(marker.read_text(encoding='utf-8')) == expected
            except (OSError, ValueError):
                valid = False
            if not valid:
                raise FileExistsError(f'Unknown/incomplete run directory: {self.run}') from None
        else:
            write_new_json(marker, expected)
