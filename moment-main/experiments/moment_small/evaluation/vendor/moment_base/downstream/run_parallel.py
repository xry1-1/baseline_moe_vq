"""Five dataset processes, dependencies, private state and inherited POSIX lease.

No model/numerical library import at module scope. Scheduler callbacks are
Popen-like seams for software fixtures; coordinate() is the production path.
"""
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

from moment_base.common import _no_links, fingerprint, safe_relative, write_new_json, publish_json

THREAD_VARIABLES = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS',
                    'OMP_THREAD_LIMIT')
_LEASE_HANDLES = set()


def _close_fork_leases():
    for handle in _LEASE_HANDLES:
        handle.close()  # close copied descriptors, never LOCK_UN shared OFDs
    _LEASE_HANDLES.clear()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_close_fork_leases)


def worker_environment(inherited=None):
    env = dict(os.environ if inherited is None else inherited)
    env.update({k: '1' for k in THREAD_VARIABLES})
    env.update(MOMENT_LOADER_WORKERS='0', MOMENT_NESTED_WORKERS='0',
               TOKENIZERS_PARALLELISM='false')
    return env


class Lease:
    """Lifetime OS lock. Only close: never unlock a shared flock description.

    POSIX workers deliberately inherit fd via pass_fds. Closing the controller
    copy cannot release the lease while any dataset worker still holds it.
    Windows supports local lock fixtures, but coordinate refuses production.
    """
    def __init__(self, path):
        self.path = _no_links(Path(path))
        self.handle = None

    @property
    def fd(self):
        return self.handle.fileno()

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open('a+b')
        try:
            if os.name == 'posix':
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                import msvcrt
                if self.path.stat().st_size == 0:
                    handle.write(b'0'); handle.flush()
                handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            handle.close()
            raise RuntimeError('Active controller/dataset lease: ' + str(self.path)) from exc
        self.handle = handle
        _LEASE_HANDLES.add(handle)
        return self

    def __exit__(self, *_):
        _LEASE_HANDLES.discard(self.handle)
        self.handle.close()
        self.handle = None


def check_disk(root, estimated_bytes, reserve_bytes=1024**3):
    if any(type(v) is not int or v < 0 for v in (estimated_bytes, reserve_bytes)):
        raise ValueError('Disk byte budgets must be nonnegative integers')
    root = _no_links(Path(root))
    while not root.exists():
        root = root.parent
    free = shutil.disk_usage(root).free
    if free < estimated_bytes + reserve_bytes:
        raise OSError(f'Insufficient disk: free={free}, estimated={estimated_bytes}, reserve={reserve_bytes}')
    return dict(free_bytes=free, estimated_bytes=estimated_bytes, reserve_bytes=reserve_bytes)


def _cleanup(children):
    # Only live Popen objects created in this invocation. Never stale PID scans
    # or pkill. No nested children are permitted; each worker owns a new session.
    for child in children:
        if child.poll() is None:
            try: child.terminate()
            except ProcessLookupError: pass
    for child in children:
        try: child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill(); child.wait()


@contextmanager
def _defer_launch_signals():
    """Finish launch ownership/housekeeping before an interrupt can escape.

    Do not block OS signals: a blocked mask would be inherited across exec.
    Caught Python handlers reset on exec, while existing SIG_IGN stays ignored.
    Only the first interrupt is replayed after restoring the caller's handlers.
    """
    previous = {}
    pending = []
    def defer(signum, frame):
        if not pending:
            pending.append((signum, frame))
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            handler = signal.getsignal(signum)
            if handler != signal.SIG_IGN:
                previous[signum] = handler
                signal.signal(signum, defer)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        if pending:
            signum, frame = pending[0]
            handler = previous[signum]
            if callable(handler):
                handler(signum, frame)
            else:
                signal.raise_signal(signum)


def run_groups(groups, start, finish, workers=5):
    """start(group)->Popen; finish(group, process)->status dict after exit.

    Results are in input order. Dependencies must complete successfully during
    this invocation (adapters reverify/reuse prior artifacts). Missing, failed,
    incomplete and cyclic prerequisites become blocked; ready work fills five
    slots across every category. Fixed workers=5 also applies to short queues.
    """
    if type(workers) is not int or workers != 5:
        raise ValueError('Exactly five outer dataset slots required')
    groups = list(groups)
    ids = [g['group_id'] for g in groups]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate active dataset group')
    remaining, active, results = list(groups), {}, {}
    peak = 0
    try:
        while remaining or active:
            changed = False
            for g in list(remaining):
                deps = g.get('depends_on', [])
                bad = [d for d in deps if d not in ids or (d in results and results[d]['status'] != 'complete')]
                if bad:
                    results[g['group_id']] = dict(group_id=g['group_id'], status='blocked', prerequisites=bad)
                    remaining.remove(g); changed = True
                elif len(active) < workers and all(d in results for d in deps):
                    remaining.remove(g); changed = True
                    try:
                        active[g['group_id']] = (g, start(g))
                        peak = max(peak, len(active))
                    except Exception as exc:
                        results[g['group_id']] = dict(group_id=g['group_id'], status='failed',
                                                     error=dict(type=type(exc).__name__, message=str(exc)))
            for gid, (g, child) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                child.wait()
                try:
                    value = finish(g, child)
                    if not isinstance(value, dict) or value.get('status') not in {'complete','failed','incomplete','blocked'}:
                        raise ValueError('Invalid worker group result')
                    if code != 0:
                        value = dict(value, status='failed', exit_code=code)
                    value = dict(value, group_id=gid)
                except Exception as exc:
                    value = dict(group_id=gid, status='failed', exit_code=code,
                                 error=dict(type=type(exc).__name__, message=str(exc)))
                results[gid] = value
                del active[gid]; changed = True
            if remaining and not active and not changed:
                for g in remaining:
                    results[g['group_id']] = dict(group_id=g['group_id'], status='blocked', reason='Dependency cycle')
                remaining.clear()
            if active and not changed:
                time.sleep(.02)
    finally:
        _cleanup([child for _, child in active.values()])
    ordered = [results[gid] for gid in ids]
    return dict(schema='moment-downstream-pool-v1', groups=ordered, peak_workers=peak,
                counts=dict(Counter(v['status'] for v in ordered)), workers=5)


def coordinate(plan, context, state_root, stage='all', *, reserve_bytes=1024**3):
    """Execute production workers. context uses cache_root rather than Cache.

    state_root must be the run's fixed downstream-state directory on every
    invocation; jobs_root must be its sibling jobs directory. Each invocation
    gets immutable request/result files; no previous completion file is trusted.
    """
    if os.name != 'posix':
        raise RuntimeError('Production pool requires POSIX inherited lease; Windows fixtures only')
    if stage not in {'all', 'test-only'}:
        raise ValueError('Unknown stage')
    if plan.get('plan_identity') != fingerprint({k:v for k,v in plan.items() if k!='plan_identity'}):
        raise ValueError('Plan identity mismatch')
    state_root = _no_links(Path(state_root))
    jobs_root = _no_links(Path(context['jobs_root']))
    if jobs_root != state_root.parent/'jobs' or state_root.name != 'downstream-state':
        raise ValueError('Use fixed sibling jobs/downstream-state directories under one run')
    context = dict(context)
    if 'cache' in context or 'checkpoint' in context or 'payload' in context:
        raise ValueError('Serialized context must not inject cache/checkpoint objects')
    context = {k: str(v) if isinstance(v, Path) else v for k,v in context.items()}
    with Lease(state_root/'controller.lock') as lease:
        disk = check_disk(jobs_root, sum(g['estimated_bytes'] for g in plan['groups']), reserve_bytes)
        from moment_base.downstream.worker import prepare_execution
        execution = prepare_execution(plan, context)
        invocation = uuid.uuid4().hex
        folder = state_root/invocation
        folder.mkdir()
        write_new_json(folder/'plan.json', plan)
        write_new_json(folder/'execution.json', execution)
        write_new_json(folder/'resources.json', dict(disk, threads=1, loader_workers=0, gpu_chunk=64,
                                                     prefetch=0, platform=sys.platform))
        children = {}
        def start(g):
            # Recheck space at each launch; concurrent writers may consume it.
            check_disk(jobs_root, g['estimated_bytes'], reserve_bytes)
            key = fingerprint({'group_id': g['group_id']})
            request, result = folder/(key+'.request.json'), folder/(key+'.result.json')
            body = dict(schema='moment-downstream-request-v1', invocation=invocation,
                        group=g, context=context, stage=stage, result=str(result),
                        lease_path=str(state_root/'controller.lock'), lease_fd=lease.fd,
                        dataset_lock=str(state_root/'datasets'/(key+'.lock')))
            write_new_json(request, body)
            child = None
            try:
                with _defer_launch_signals():
                    log = (folder/(key+'.log')).open('xb')
                    try:
                        child = subprocess.Popen([sys.executable, '-B', '-m', 'moment_base.downstream.worker',
                                                  '--request', str(request)],
                                                 cwd=str(Path(__file__).parents[2]), env=worker_environment(),
                                                 pass_fds=(lease.fd,), start_new_session=True,
                                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                        children[g['group_id']] = (child, result, body)
                    finally:
                        log.close()
                    publish_json(folder/'owned.json', dict(invocation=invocation, children=[
                        dict(group_id=k, pid=p.pid, session_id=p.pid) for k,(p,_,_) in children.items()]))
            except BaseException:
                if child is not None:
                    _cleanup([child])
                raise
            return child
        def finish(g, child):
            _, result, body = children[g['group_id']]
            value = json.loads(_no_links(result).read_text(encoding='utf-8'))
            if value.get('request_identity') != fingerprint(body) or value.get('group_id') != g['group_id']:
                raise ValueError('Worker result/request identity mismatch')
            # Complete is an adapter decision backed by immutable fit/TEST
            # commits, rechecked here before releasing any dependent group.
            from moment_base.downstream.worker import verify_group_result
            verify_group_result(g, value, jobs_root, execution['expected_bindings'])
            return value
        try:
            value = run_groups(plan['groups'], start, finish)
            value.update(invocation=invocation, plan_identity=plan['plan_identity'], stage=stage,
                         excluded=plan['excluded'], missing=plan['missing'], extension=plan['extension'])
            write_new_json(folder/'summary.json', value)
            publish_json(state_root/'latest.json', dict(invocation=invocation, summary=str(folder/'summary.json')))
            return value
        finally:
            # Also catches failures after Popen but before start returns.
            _cleanup([p for p,_,_ in children.values()])
