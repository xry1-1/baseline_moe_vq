"""One dataset, serial task adapters; executable bootstrap imports no NumPy/Torch."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import sys
import time

from moment_base.common import _no_links, fingerprint, safe_relative, write_new_json
from moment_base.downstream.run_parallel import Lease, THREAD_VARIABLES, worker_environment

STATUSES = {'complete', 'excluded', 'missing-fit', 'unscorable', 'failed', 'blocked'}


def run_job(job, context, stage='all'):
    """Lazy dispatch; exceptions stay exceptions for run_group to record."""
    if stage not in {'all','test-only'}:
        raise ValueError('Unknown job stage')
    kind = job['kind']
    if kind in {'long_forecast','short_forecast'}:
        from moment_base.downstream.forecast import run_job as adapter
    elif kind == 'classification':
        from moment_base.downstream.classification import run_job as adapter
    elif kind in {'anomaly','imputation'}:
        from moment_base.downstream.reconstruction import run_job as adapter
    else:
        raise ValueError('Unknown downstream kind: ' + str(kind))
    return adapter(job, context, stage)


def _failure(exc):
    text = str(exc)
    oom = isinstance(exc, MemoryError) or 'out of memory' in text.lower() or type(exc).__name__ == 'OutOfMemoryError'
    return dict(type=type(exc).__name__, message=text, category='out-of-memory' if oom else 'execution')


def _peak_resources(context):
    value = dict(cpu_peak_rss_bytes=None, gpu_peak_allocated_bytes=None, gpu_peak_reserved_bytes=None)
    if os.name == 'posix':
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        value['cpu_peak_rss_bytes'] = int(peak if sys.platform=='darwin' else peak*1024)
    torch = sys.modules.get('torch')
    if torch is not None and str(context.get('device','')).startswith('cuda') and torch.cuda.is_initialized():
        value.update(gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(context['device']),
                     gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(context['device']))
    return value


def run_group(group, context, stage='all'):
    """Execute every job once, in planned order, without threads/prefetch/pools."""
    if stage not in {'all','test-only'}:
        raise ValueError('Unknown stage')
    jobs = group['jobs']
    if not jobs or any(j['group_id'] != group['group_id'] or j['dataset_id'] != group['dataset_id'] for j in jobs):
        raise ValueError('Worker must own exactly one dataset group')
    if len({j['job_id'] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate jobs within group')
    started = time.monotonic()
    results = []
    for job in jobs:
        print(json.dumps(dict(event='downstream_job_start',job_id=job['job_id'],
            dataset=job['dataset_id'],kind=job['kind'],horizon=job.get('horizon'),mode=job.get('mode'))),flush=True)
        try:
            result = run_job(job, context, stage)
            if result.get('status') not in STATUSES:
                raise ValueError('Unknown adapter status')
            result = dict(result, job_id=job['job_id'])
        except Exception as exc:
            result = dict(job_id=job['job_id'], status='failed', error=_failure(exc))
        results.append(result)
        print(json.dumps(dict(event='downstream_job_complete',job_id=job['job_id'],
            status=result['status'],error=result.get('error'),reused=result.get('reused',False))),flush=True)
    states = Counter(j['status'] for j in results)
    status = 'complete' if states.get('complete') == len(jobs) else 'failed' if states.get('failed') else 'incomplete'
    return dict(schema='moment-downstream-worker-v1', group_id=group['group_id'], dataset_id=group['dataset_id'],
                status=status, jobs=results, counts=dict(states), elapsed_seconds=time.monotonic()-started,
                resources=_peak_resources(context),
                execution_profile=dict(outer_workers=5, nested_workers=0, loader_workers=0,
                                       cpu_threads=1, gpu_chunk=64, prefetch=0, automatic_retries=0))


def expected_bindings(cache, context, checkpoint_sha256, groups):
    """Independent identity anchors from committed cache/final, never TEST JSON.

    These are deliberately a binding subset, not fabricated adapter envelopes.
    Cache view identities already bind committed membership and scaler selectors.
    Element/order completeness is additionally checked by verified_test. This
    metadata pass does not read sample arrays or execute a model.
    """
    expected = {}
    for group in groups:
        for job in group['jobs']:
            kind = job['kind']
            view = {'long_forecast':'forecast', 'anomaly':'reconstruction'}.get(kind, kind)
            original = cache.group(job['group_id'])
            if original['dataset_id'] != job['dataset_id']:
                raise ValueError('Planned canonical dataset/group mismatch')
            target = kind == 'short_forecast' and job['dataset_id'].startswith('m3_')
            zero = job.get('mode') == 'zero-shot'
            splits = ('test',) if target or zero else ('train','test') if kind=='classification' else ('train','val','test')
            identities = {}
            for split in splits:
                ds = cache.dataset(view, split, job['group_id'], job.get('horizon', 0))
                if kind in {'anomaly','imputation'}:
                    from moment_base.downstream.reconstruction import MaskedDataset
                    ds = MaskedDataset(ds, job.get('mask_rate'), training=split=='train', seed=13)
                identities[split] = ds.identity
            anchor = dict(run_identity=context['checkpoint_expected']['run_identity'],
                          checkpoint_sha256=checkpoint_sha256, cache_identity=cache.identity,
                          model_config_sha256=fingerprint(context['model_config']),
                          scaler_identity=original['scalers'][view]['identity'], view_identity=identities,
                          logical_batch=1 if kind=='classification' else 16)
            for key in ('job_id','kind','dataset_id','group_id','horizon','mode','mask_rate','source_job_id'):
                if key in job:
                    anchor[key] = job[key]
            if kind == 'anomaly':
                anchor['mask_rate'] = None
            expected[job['job_id']] = anchor
    return expected


def prepare_execution(plan, context):
    """Verify final/cache once before launch; release CPU checkpoint before pool.

    Returns JSON-safe immutable collector context, including expected bindings.
    No native model is initialized and no fitting/evaluation is performed.
    """
    from moment_base.data.cache import open_cache
    from moment_base.downstream.artifacts import load_final
    with open_cache(Path(context['cache_root'])) as cache:
        if cache.identity != plan['cache_identity']:
            raise ValueError('Plan/cache identity mismatch')
        payload = load_final(dict(context, cache=cache))
        checkpoint_sha = payload['_recovery']['checkpoint_sha256']
        anchors = expected_bindings(cache, context, checkpoint_sha, plan['groups'])
        return dict(schema='moment-downstream-execution-v1', context=context,
                    cache_identity=cache.identity, checkpoint_sha256=checkpoint_sha,
                    expected_bindings=anchors, plan_identity=plan['plan_identity'])


def verify_group_result(group, value, jobs_root, expected):
    """Coordinator verifies complete envelopes before marking source dependency ready."""
    jobs = value.get('jobs', [])
    if [j.get('job_id') for j in jobs] != [j['job_id'] for j in group['jobs']]:
        raise ValueError('Incomplete/reordered worker jobs')
    if value['status'] == 'complete' and any(j.get('status') != 'complete' for j in jobs):
        raise ValueError('False complete group status')
    from moment_base.downstream.artifacts import verified_fit, verified_test
    for job, result in zip(group['jobs'], jobs):
        if result['status'] != 'complete':
            continue
        root = safe_relative(jobs_root, job['job_id'])
        fit_binding, binding = result['fit']['binding'], result['test']['binding']
        for key in ('job_id','group_id','dataset_id','kind'):
            if binding.get(key) != job[key]:
                raise ValueError('Adapter artifact job mismatch')
        source_id = job.get('source_job_id', job['job_id'])
        for actual, anchor in ((binding, expected[job['job_id']]), (fit_binding, expected[source_id])):
            if any(actual.get(key) != expected_value for key, expected_value in anchor.items()):
                raise ValueError('Artifact differs from independently expected binding')
        fit_dir = safe_relative(jobs_root, source_id)
        fit = verified_fit(fit_dir, fit_binding)
        test = verified_test(root, binding, fit_dir=fit_dir, fit_binding=fit_binding)
        if (fit is None or test is None or fit['commit_sha256'] != result['fit']['commit_sha256']
                or test['commit_sha256'] != result['test']['commit_sha256']):
            raise ValueError('Worker completion artifact verification failed')


def _inherit_lease(request):
    if os.name != 'posix':
        raise RuntimeError('Inherited worker lease requires POSIX')
    fd = request['lease_fd']
    if type(fd) is not int or fd < 3:
        raise ValueError('Invalid inherited lease descriptor')
    actual, expected = os.fstat(fd), _no_links(Path(request['lease_path'])).stat()
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
        raise ValueError('Inherited lease inode mismatch')
    # Probe on a separate open description: inherited inode alone is not proof
    # of an active lease. A worker must never acquire a new unlocked controller.
    import fcntl
    with Path(request['lease_path']).open('a+b') as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise ValueError('Controller lease is not locked')
    def close_after_fork():
        # DataLoader/nested children never own this lifetime: close, NO LOCK_UN.
        try: os.close(fd)
        except OSError: pass
    os.register_at_fork(after_in_child=close_after_fork)
    return fd


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--inspect-environment', action='store_true')
    args = parser.parse_args(argv)
    if args.inspect_environment:
        print(json.dumps(dict(threads={k: os.environ.get(k) for k in THREAD_VARIABLES},
                              nested_workers=int(os.environ.get('MOMENT_NESTED_WORKERS', '-1')),
                              torch_imported='torch' in sys.modules, numpy_imported='numpy' in sys.modules)))
        return 0
    if args.request is None:
        parser.error('--request required')
    # Override inherited conflicting values BEFORE importing numerical modules.
    os.environ.update(worker_environment())
    request = json.loads(_no_links(args.request).read_text(encoding='utf-8'))
    if request['schema'] != 'moment-downstream-request-v1':
        raise ValueError('Unknown worker request schema')
    lease_fd = _inherit_lease(request)
    def terminate(signum, frame):
        raise SystemExit(128+signum)
    old_sigterm = signal.signal(signal.SIGTERM, terminate)
    try:
        try:
            with Lease(Path(request['dataset_lock'])):
                import torch
                torch.set_num_threads(1); torch.set_num_interop_threads(1)
                from moment_base.data.cache import open_cache
                context = dict(request['context'])
                with open_cache(Path(context.pop('cache_root'))) as cache:
                    context['cache'] = cache
                    # Every adapter verifies the final checkpoint itself; no payload
                    # shortcut, random head or TRAIN/VAL fit in test-only is added.
                    value = run_group(request['group'], context, request['stage'])
        except Exception as exc:
            value = dict(schema='moment-downstream-worker-v1', group_id=request['group']['group_id'],
                         status='failed', error=_failure(exc), resources=_peak_resources(request['context']),
                         jobs=[dict(job_id=j['job_id'], status='blocked', reason='Worker bootstrap failed')
                               for j in request['group']['jobs']])
        value['request_identity'] = fingerprint(request)
        write_new_json(_no_links(Path(request['result'])), value)
        return 1 if value['status'] == 'failed' else 0
    finally:
        signal.signal(signal.SIGTERM, old_sigterm)
        os.close(lease_fd)  # Siblings retain their inherited descriptors.


if __name__ == '__main__':
    raise SystemExit(main())
