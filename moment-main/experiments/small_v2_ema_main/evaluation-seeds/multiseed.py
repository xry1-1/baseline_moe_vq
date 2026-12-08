"""Five independent full downstream runs sharing one read-only checkpoint.

Each process owns one seed and executes its 21 jobs serially. Process exit is
recorded separately from scientific completion: the caller must independently
verify each seed's completion, binding and metrics before reporting success.
"""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE/'vendor')]

from moment_base.common import _no_links,fingerprint,publish_json,write_new_json
from moment_base.downstream.run_parallel import _cleanup,_defer_launch_signals,worker_environment

DEFAULT_SEEDS=(13,14,15,16,17)


def _emit(event,**fields):
    print(json.dumps(dict(event=event,**fields),ensure_ascii=False,allow_nan=False),flush=True)


def validate_seeds(seeds):
    seeds=tuple(seeds)
    if (len(seeds)!=5 or any(type(seed) is not int or not 0<=seed<2**32 for seed in seeds)
            or len(set(seeds))!=5):
        raise ValueError('Supply exactly five distinct integer seeds in [0, 2**32)')
    return seeds


def schedule_seed_processes(seeds,start,*,poll_seconds=.05,on_result=None):
    """Launch five full-run processes once, reap all, isolate per-seed failure.

    ``start(seed)`` returns a Popen-like object. A zero exit code is deliberately
    named ``process_succeeded`` and still requires artifact verification.
    No dataset workers or automatic retry are created here.
    """
    seeds=validate_seeds(seeds)
    if poll_seconds<0:raise ValueError('Negative process polling interval')
    active,records={},{}
    peak=0
    def record(seed,value):
        records[seed]=dict(value,seed=seed,needs_verification=True)
        if on_result is not None:on_result(records[seed])
    try:
        for seed in seeds:
            try:
                active[seed]=start(seed)
                peak=max(peak,len(active))
            except Exception as exc:
                record(seed,dict(status='failed',exit_code=None,
                    error=dict(type=type(exc).__name__,message=str(exc))))
        while active:
            changed=False
            for seed,child in list(active.items()):
                code=child.poll()
                if code is None:continue
                child.wait()
                # Reap and remove before calling observers, so interruption
                # cannot leave an already-finished child in the live set.
                del active[seed]
                record(seed,dict(status='process_succeeded' if code==0 else 'failed',exit_code=int(code)))
                changed=True
            if active and not changed:time.sleep(poll_seconds)
    finally:
        with _defer_launch_signals():_cleanup(list(active.values()))
    ordered=[records[seed] for seed in seeds]
    return dict(schema='ema-main-multiseed-processes-v1',seeds=list(seeds),records=ordered,
        peak_workers=peak,workers=5,counts=dict(Counter(r['status'] for r in ordered)))


def verify_suite_lease(fd,path):
    """Verify inode and active POSIX flock without taking ownership from parent."""
    if os.name!='posix':raise RuntimeError('Inherited suite leases require POSIX')
    if type(fd) is not int or fd<3:raise ValueError('Supply an inherited suite lease fd')
    path=_no_links(Path(path))
    actual,expected=os.fstat(fd),path.stat()
    if (actual.st_dev,actual.st_ino)!=(expected.st_dev,expected.st_ino):
        raise ValueError('Inherited suite lease fd does not identify controller.lock')
    import fcntl
    with path.open('a+b') as probe:
        try:fcntl.flock(probe.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise ValueError('Suite controller lease is not locked')
    return path


def inherit_suite_lease(fd,path):
    """Worker handshake; caller keeps returned fd open and closes it on exit.

    Closing a copied descriptor after a library fork does not unlock the shared
    parent's open-file description; forked children must not prolong ownership.
    """
    verify_suite_lease(fd,path)
    if hasattr(os,'register_at_fork'):
        def close_after_fork():
            try:os.close(fd)
            except OSError:pass
        os.register_at_fork(after_in_child=close_after_fork)
    return fd


def run_seeds(context,output,seeds=DEFAULT_SEEDS,*,lease_fd=None,popen_factory=None,operation='all'):
    """Launch five seed_worker.py processes while caller holds controller.lock.

    Required JSON context keys: ``cache_root``, ``checkpoint``, ``device``.
    Worker arguments include the parent's inherited lease, and separate
    ``output/seed-N`` directories. Each worker itself owns operation.lock and
    performs all 21 tasks without additional dataset process pools.
    """
    if os.name!='posix':raise RuntimeError('Production multiseed controller requires POSIX inherited leases')
    if type(lease_fd) is not int or lease_fd<3:raise ValueError('Supply the active parent controller lease_fd')
    if operation not in {'all','collect'}:raise ValueError('Seed operation must be all or collect')
    seeds=validate_seeds(seeds)
    if not isinstance(context,dict) or any(not isinstance(context.get(k),str) or not context[k]
            for k in ('cache_root','checkpoint','device')):
        raise ValueError('Context requires string cache_root, checkpoint and device')
    if any(k in context for k in ('cache','payload')):
        raise ValueError('Use read-only checkpoint/cache paths, not loaded numerical objects')
    fingerprint(context)
    output=_no_links(Path(output))
    lease_path=verify_suite_lease(lease_fd,output/'controller.lock')
    invocation=uuid4().hex
    state_root=_no_links(output/'suite-state')
    folder=_no_links(state_root/invocation);folder.mkdir(parents=True)
    write_new_json(folder/'launch.json',dict(schema='ema-main-multiseed-launch-v1',
        invocation=invocation,context=context,seeds=list(seeds),workers=5,operation=operation,
        per_seed_tasks=21,nested_dataset_workers=0))
    publish_json(state_root/'latest.json',dict(invocation=invocation,processes=str(folder/'processes.json')))
    children={}
    observed={}
    create=popen_factory or subprocess.Popen
    from moment_base.scripts.run import pool_signals

    def start(seed):
        seed_root=_no_links(output/f'seed-{seed}');seed_root.mkdir(parents=True,exist_ok=True)
        (seed_root/'eval.status').write_text('running\n',encoding='utf-8')
        log_path=_no_links(seed_root/'console.log')
        argv=[sys.executable,'-u',str(HERE/'seed_worker.py'),operation,
            '--seed',str(seed),'--cache',context['cache_root'],'--checkpoint',context['checkpoint'],
            '--output',str(seed_root),'--device',context['device'],
            '--suite-lease-fd',str(lease_fd),'--suite-lease-path',str(lease_path)]
        write_new_json(folder/f'seed-{seed}.request.json',dict(seed=seed,argv=argv,output=str(seed_root),
            console=str(log_path),context=context,invocation=invocation))
        child=None
        try:
            with _defer_launch_signals():
                with log_path.open('ab') as log:
                    log.write((json.dumps(dict(event='seed_invocation',seed=seed,invocation=invocation))+'\n').encode('utf-8'))
                    log.flush()
                    child=create(argv,cwd=str(HERE),env=worker_environment(),pass_fds=(lease_fd,),
                        start_new_session=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                    children[seed]=(child,seed_root,log_path,time.monotonic())
                publish_json(folder/'owned.json',dict(invocation=invocation,children=[
                    dict(seed=s,pid=p.pid,session_id=p.pid,output=str(root)) for s,(p,root,_,_) in children.items()]))
                _emit('seed_start',seed=seed,pid=child.pid,output=str(seed_root),log=str(log_path),
                    total_seeds=5,per_seed_tasks=21,nested_dataset_workers=0)
        except BaseException:
            if child is not None:
                with _defer_launch_signals():_cleanup([child])
            raise
        return child

    def on_result(record):
        seed=record['seed']
        value=dict(record)
        if seed in children:
            _,root,log_path,since=children[seed]
            value.update(output=str(root),console=str(log_path),elapsed_seconds=time.monotonic()-since)
        seed_root=_no_links(output/f'seed-{seed}');seed_root.mkdir(parents=True,exist_ok=True)
        status=('completed-pending-verification' if record['status']=='process_succeeded'
                else f"failed (exit={record.get('exit_code')})")
        (seed_root/'eval.status').write_text(status+'\n',encoding='utf-8')
        observed[seed]=value
        publish_json(folder/'processes.json',dict(schema='ema-main-multiseed-processes-v1',
            invocation=invocation,seeds=list(seeds),workers=5,records=[observed[s] for s in seeds if s in observed],
            counts=dict(Counter(r['status'] for r in observed.values())),verification='pending independent seed artifact verification'))
        _emit('seed_process_finished',**value,finished_seeds=len(observed),total_seeds=5)

    try:
        with pool_signals():
            result=schedule_seed_processes(seeds,start,on_result=on_result)
        result.update(invocation=invocation,context=context,
            records=[observed[seed] for seed in seeds],verification='pending independent seed artifact verification')
        publish_json(folder/'processes.json',result)
        _emit('seed_pool_finished',counts=result['counts'],peak_workers=result['peak_workers'],
            total_seeds=5,per_seed_tasks=21,verification=result['verification'])
        return result
    finally:
        # Also reap a child registered just before a launch observer raised.
        with _defer_launch_signals():_cleanup([p for p,_,_,_ in children.values()])
