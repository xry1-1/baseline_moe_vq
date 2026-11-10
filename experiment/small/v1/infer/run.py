"""Independent, frozen-parameter Small/v1 JitRL-VQ TEST runner."""
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
V1 = HERE.parent
STOP = False


def actor_input(row):
    """The only boundary through which a cached TEST row reaches adaptation."""
    valid = np.asarray(row['x_valid'], dtype=bool)
    observed = np.asarray(row.get('observed_mask', valid), dtype=bool)
    if valid.shape != observed.shape or (observed & ~valid).any():
        raise ValueError('Observed points must be a subset of valid points')
    values = np.asarray(row['x'], dtype=np.float32)
    if values.shape != valid.shape or values.ndim != 2 or values.shape[-1] != 512:
        raise ValueError('Expected channels x 512 input and masks')
    if not np.isfinite(values[observed]).all():
        raise ValueError('Nonfinite observed input')
    return {'x': np.where(observed, values, 0).astype(np.float32),
            'valid': valid.copy(), 'observed': observed.copy()}


def event(name, **kwargs):
    print(json.dumps(dict(event=name, **kwargs), ensure_ascii=False, allow_nan=False), flush=True)


def code_identity():
    value = hashlib.sha256()
    for path in sorted(HERE.glob('*.py')):
        value.update(path.name.encode())
        value.update(path.read_bytes())
    return value.hexdigest()


def sync(device):
    import torch
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)


def captured_arrays(captures, log_mode):
    """Top4 is explicitly sparse logging; full mode stores every FP32 logit."""
    import torch
    result = {}
    if not captures:
        return {'valid_mask': np.zeros((0,64), bool), 'indices': np.zeros((0,64), np.int64),
                'base_indices': np.zeros((0,64), np.int64)}
    for name in ('valid_mask', 'base_indices', 'indices'):
        result[name] = torch.cat([c[name].detach().cpu() for c in captures]).numpy()
    for prefix in ('base', 'adapt'):
        logits = torch.cat([c[prefix+'_logits'].detach().float().cpu() for c in captures])
        normalizer = torch.logsumexp(logits, dim=-1)
        chosen = torch.from_numpy(result['indices']).long().clamp_min(0)
        result[prefix+'_chosen_probability'] = torch.exp(logits.gather(-1, chosen[...,None])[...,0]-normalizer).numpy()
        result[prefix+'_log_normalizer'] = normalizer.numpy()
        probs = torch.softmax(logits, -1)
        result[prefix+'_entropy'] = -(probs * torch.log_softmax(logits, -1)).sum(-1).numpy()
        if log_mode == 'full':
            result[prefix+'_logits'] = logits.numpy()
        else:
            values, ids = torch.topk(logits, k=min(4, logits.shape[-1]), dim=-1)
            result[prefix+'_top4_logits'], result[prefix+'_top4_ids'] = values.numpy(), ids.numpy()
    result['kl'] = torch.cat([c['policy_diagnostics']['kl'].detach().cpu() for c in captures]).numpy()
    for key in ('candidate_actions', 'candidate_support', 'candidate_q', 'state_values',
                'neighbor_count', 'nearest_similarity', 'correction_scale', 'fallback_codes'):
        values = [c['policy_diagnostics'].get(key) for c in captures]
        if all(isinstance(v, torch.Tensor) for v in values):
            result[key] = torch.cat([v.detach().cpu() for v in values]).numpy()
    if all('normalized_advantages' in c['policy_diagnostics'] and
           'candidate_actions' in c['policy_diagnostics'] for c in captures):
        result['candidate_normalized_advantage'] = torch.cat([
            c['policy_diagnostics']['normalized_advantages'].gather(
                -1, c['policy_diagnostics']['candidate_actions'].long()).detach().cpu()
            for c in captures]).numpy()
    chosen = result['indices'][result['valid_mask']]
    result['code_histogram'] = np.bincount(chosen[chosen >= 0], minlength=logits.shape[-1])
    return result


def metrics_from_totals(totals):
    count = totals.get('count', 0)
    result = {'count': count}
    for total, metric in [('squared_sum','mse'), ('absolute_sum','mae'),
                          ('smape_sum','smape'), ('correct','accuracy')]:
        if total in totals:
            result[metric] = totals[total]/count if count else None
    return result


def run_method(task, job, root, binding, config, method, device, limit_cases, stop_after):
    import torch
    from recorder import Recorder, model_digest, atomic_bytes, write_json
    from vq_policy import PolicyConfig, VQPolicy
    from vq_runtime import VQRuntime
    from proxy_reward import ProxyReward
    from task_adapter import evaluate_case

    root = Path(root)
    rec = Recorder(root, dict(binding, method=method))
    policy = VQPolicy(PolicyConfig(**config['policy']))
    main = VQRuntime(task.model, policy)
    proxy_runtime = VQRuntime(task.proxy_model, policy)
    proxy = ProxyReward(task.proxy_model, proxy_runtime, policy=policy, config=config['proxy'])
    codebook = task.model.vq_vae.codebook.weight.detach().float().cpu().numpy()
    initial = {'model': model_digest(task.model), 'proxy': model_digest(task.proxy_model),
               'codebook': hashlib.sha256(codebook.tobytes()).hexdigest()}
    code_path = root / 'codebook_original.npz'
    if code_path.exists():
        with np.load(code_path, allow_pickle=False) as saved:
            if not np.array_equal(saved['codebook'], codebook):
                raise ValueError('Original codebook differs on resume')
    else:
        atomic_bytes(code_path, lambda stream: np.savez(stream, codebook=codebook))
    before_path = root / 'frozen_tensors.json'
    if before_path.exists():
        if json.loads(before_path.read_text(encoding='utf-8')) != initial:
            raise ValueError('Frozen model/head identity changed on resume')
    else:
        write_json(before_path, initial)
    state = rec.state
    if state['cursor']:
        policy.memory.load_state_dict(state['memory'])
        proxy.load_state_dict(state['proxy'])
    totals = dict(state.get('totals', {}))
    total_cases = len(task.dataset)
    stop = min(total_cases, limit_cases) if limit_cases else total_cases
    # Unlabelled anomaly normality is not a reliable gate; default remains static.
    adapt = method == 'jitrl' and job['kind'] != 'anomaly'
    start_cursor = state['cursor']
    event('infer_job_start', job_id=job['job_id'], dataset=job['dataset_id'], kind=job['kind'],
          method=method, cursor=start_cursor, test_cases=total_cases, requested_cases=stop,
          adaptation_enabled=adapt, memory_entries=len(policy.memory))
    try:
        for index in range(start_cursor, stop):
            if STOP:
                break
            row = task.dataset[index]
            actor = actor_input(row)
            sync(device)
            begin = time.perf_counter()
            outputs, captures, inputs, capture_channels = [], [], [], []
            main.mode = 'adaptive' if adapt else 'static'
            with torch.inference_mode():
                for start in range(0, len(actor['x']), config['channel_chunk']):
                    end = start + config['channel_chunk']
                    x = torch.from_numpy(actor['x'][start:end,None]).to(device)
                    valid = torch.from_numpy(actor['valid'][start:end]).to(device)
                    observed = torch.from_numpy(actor['observed'][start:end]).to(device)
                    main.last = None
                    outputs.append(task.predict_chunk(x, valid, observed))
                    active = np.asarray(task.last_active, dtype=bool)
                    if main.last is not None:
                        captures.append(main.last)
                        keep = torch.from_numpy(active).to(device)
                        inputs.append((x[keep], observed[keep]))
                        capture_channels.extend((start+np.flatnonzero(active)).tolist())
                prediction = task.finish_prediction(outputs)
                feature_guard = False
                if job['kind'] == 'classification' and adapt:
                    main.mode = 'static'
                    reference = [task.predict_chunk(torch.from_numpy(actor['x'][s:s+config['channel_chunk'],None]).to(device),
                                 torch.from_numpy(actor['valid'][s:s+config['channel_chunk']]).to(device),
                                 torch.from_numpy(actor['observed'][s:s+config['channel_chunk']]).to(device))
                                 for s in range(0,len(actor['x']),config['channel_chunk'])]
                    base = task.finish_prediction(reference)
                    delta = float(np.linalg.norm(prediction['features']-base['features']) /
                                  max(float(np.linalg.norm(base['features'])), 1e-12))
                    if delta > config['classification_max_feature_drift']:
                        prediction, feature_guard = base, True
                        # Proposal logits remain logged; actual decisions are marked separately.
                sync(device)
                inference_seconds = time.perf_counter()-begin
                # TEST truth is consumed ONLY by this independent evaluator.
                sums, extra = evaluate_case(job, row, prediction)
                for key, value in sums.items():
                    totals[key] = totals.get(key, 0) + value
                probe_start = time.perf_counter()
                proxy_summary = {'reason': 'static_method' if method == 'static' else 'anomaly_adaptation_disabled'}
                if adapt and inputs:
                    # All channels have finished the current origin before any memory update.
                    # A bounded probe from the first chunk controls cost independently of channel count.
                    x, observed = inputs[0]
                    proxy_summary = proxy.observe(x, observed, canonical=captures[0])
                sync(device)
                proxy_seconds = time.perf_counter()-probe_start
            log_start = time.perf_counter()
            arrays = captured_arrays(captures, config['logits'])
            arrays['vq_channel_indices'] = np.asarray(capture_channels, dtype=np.int64)
            arrays.update({k: np.asarray(v) for k,v in prediction.items()})
            arrays.update(extra)
            arrays['observed_mask'] = actor['observed']
            arrays['input_valid_mask'] = actor['valid']
            arrays['actual_indices'] = arrays['base_indices'].copy() if feature_guard else arrays['indices'].copy()
            ids = arrays['actual_indices'][arrays['valid_mask']]
            arrays['actual_code_histogram'] = np.bincount(ids[ids >= 0], minlength=len(codebook))
            next_state = dict(cursor=index+1, memory=policy.memory.state_dict(), proxy=proxy.state_dict(),
                              totals=totals, last_inference_seconds=inference_seconds,
                              last_proxy_seconds=proxy_seconds)
            diagnostics = []
            for capture in captures:
                d = capture['policy_diagnostics']
                valid = capture['valid_mask']
                diagnostics.append(dict(valid_patches=int(valid.sum()),
                    proposed_changes=int(((capture['indices'] != capture['base_indices']) & valid).sum()),
                    fallback_reasons=d.get('fallback_reasons', {})))
            rec.commit(index, arrays, dict(sample_id=str(row.get('sample_id', index)),
                       inference_seconds=inference_seconds, proxy_seconds=proxy_seconds,
                       feature_drift_fallback=feature_guard, proxy=proxy_summary,
                       diagnostics=diagnostics, logits_format=config['logits']), next_state)
            logging_seconds = time.perf_counter()-log_start
            step = index+1
            if step == 1 or (step <= 1000 and step % 100 == 0) or (step > 1000 and step % 1000 == 0) or step == stop:
                event('infer_progress', job_id=job['job_id'], method=method, case=step, cases=stop,
                      inference_seconds=inference_seconds, proxy_seconds=proxy_seconds,
                      logging_seconds=logging_seconds, memory_entries=len(policy.memory),
                      metrics=metrics_from_totals(totals))
            if stop_after and step-start_cursor >= stop_after:
                break
        final = {'model': model_digest(task.model), 'proxy': model_digest(task.proxy_model),
                 'codebook': hashlib.sha256(task.model.vq_vae.codebook.weight.detach().float().cpu().numpy().tobytes()).hexdigest()}
        if final != initial:
            raise RuntimeError('A frozen model tensor changed during inference')
        cursor = rec.state['cursor']
        status = 'complete' if cursor == total_cases else 'smoke_complete' if limit_cases and cursor == stop else 'interrupted'
        summary = dict(binding, method=method, status=status, cursor=cursor, test_cases=total_cases,
                       metrics=metrics_from_totals(totals), totals=totals, frozen_tensors_equal=True,
                       frozen_tensors=final, adaptation_enabled=adapt, memory_entries=len(policy.memory))
        if job['kind'] == 'anomaly' and status == 'complete':
            from moment_base.downstream.reconstruction import reference_metrics
            scores, labels = [], []
            for path, _ in rec.chunks():
                with np.load(path, allow_pickle=False) as values:
                    scores.append(values['anomaly_scores'])
                    labels.append(values['anomaly_labels'])
            reference = reference_metrics(V1/'source', np.concatenate(scores), np.concatenate(labels))
            summary['metrics'].update(reference['metrics'])
            summary['metric_reference'] = reference
        write_json(root/'summary.json', summary)
        event('infer_job_end', job_id=job['job_id'], method=method, status=status, cursor=cursor,
              metrics=summary['metrics'], frozen_tensors_equal=True)
        return summary
    finally:
        main.close()
        proxy_runtime.close()


def collect(output):
    from recorder import Recorder, atomic_bytes, write_json
    output = Path(output)
    rows = []
    for bound in sorted((output/'jobs').glob('*/*/binding.json')):
        binding = json.loads(bound.read_text(encoding='utf-8'))
        rec = Recorder(bound.parent, binding)
        if not rec.state['cursor']:
            continue
        path = bound.parent/'summary.json'
        summary = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        metrics = metrics_from_totals(rec.state.get('totals', {}))
        if summary.get('cursor') == rec.state['cursor']:
            metrics = summary['metrics']
        job = binding['job']
        row = dict(model='VQ-VAE-small+MoE', inference_method=binding['method'],
                   task=job['kind'], dataset=job['dataset_id'], mode=job.get('mode',''),
                   horizon=job.get('horizon',''), mask_rate=job.get('mask_rate',''),
                   job_id=job['job_id'], status=summary.get('status','in_progress') if summary.get('cursor') == rec.state['cursor'] else 'in_progress',
                   completed_cases=rec.state['cursor'], test_cases=binding['test_cases'],
                   checkpoint_sha256=binding['checkpoint_sha256'], **metrics)
        rows.append(row)
    fields = ['model','inference_method','task','dataset','mode','horizon','mask_rate','job_id',
              'status','completed_cases','test_cases','count','mse','mae','smape','accuracy',
              'adjbestf1','raucroc','raucpr','vusroc','vuspr','keoghscore','checkpoint_sha256']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(output/'metrics.csv', lambda file: file.write(stream.getvalue().encode('utf-8-sig')))
    write_json(output/'metrics.json', rows)
    event('infer_collected', rows=len(rows), csv=str(output/'metrics.csv'))
    return rows


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation', choices=['plan','run','collect'])
    p.add_argument('--source-downstream', type=Path, required=True)
    p.add_argument('--cache', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--small-config', type=Path, default=V1/'configs/model_small.json')
    p.add_argument('--output-name', default='infer-jitrl-v1')
    p.add_argument('--config', type=Path, default=HERE/'configs/jitrl_v1.json')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--method', choices=['static','jitrl','both'], default='both')
    p.add_argument('--task', action='append', choices=['long_forecast','short_forecast','classification','imputation','anomaly'])
    p.add_argument('--dataset', action='append')
    p.add_argument('--job-id', action='append')
    p.add_argument('--limit-cases', type=int, default=0, help='Software smoke only; marked incomplete scientific TEST')
    p.add_argument('--stop-after', type=int, default=0, help='Graceful stop after N more cases; resume same command')
    return p


def main(argv=None):
    global STOP
    args = parser().parse_args(argv)
    if not re.fullmatch(r'infer-[A-Za-z0-9_-]{1,80}', args.output_name):
        raise ValueError('Use an infer-* output name')
    if args.limit_cases < 0 or args.stop_after < 0:
        raise ValueError('Case limits must be nonnegative')
    source = args.source_downstream.resolve()
    output = source.parent/args.output_name
    sys.path.insert(0, str(HERE))
    if args.operation == 'collect':
        collect(output)
        return 0
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0, str(V1/'downstream/vendor'))
    sys.path.insert(0, str(V1/'downstream'))
    if args.cache is None:
        raise ValueError('--cache is required for plan/run')
    from moment_base.data.cache import open_cache
    from moment_base.recovery.checkpoints import run_lock
    from task_adapter import source_context, prepare_task
    from recorder import write_json
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if (set(config) != {'policy','proxy','channel_chunk','logits','classification_max_feature_drift'} or
        not 1 <= config['channel_chunk'] <= 64 or config['logits'] not in {'top4','full'} or
        not 0 <= config['classification_max_feature_drift'] <= 1):
        raise ValueError('Invalid inference configuration')
    checkpoint = args.checkpoint or source.parent/'checkpoint_final.pt'
    for sig in (signal.SIGINT, signal.SIGTERM):
        def stopped(signum, frame):
            global STOP
            STOP = True
        signal.signal(sig, stopped)
    methods = ['static','jitrl'] if args.method == 'both' else [args.method]
    output.mkdir(parents=True, exist_ok=True)
    with open_cache(args.cache.resolve()) as cache:
        context, payload, plan = source_context(V1, checkpoint, cache, source, args.device, args.small_config)
        jobs = [j for j in plan['jobs'] if
                (not args.task or j['kind'] in args.task) and
                (not args.dataset or j['dataset_id'] in args.dataset) and
                (not args.job_id or j['job_id'] in args.job_id)]
        if not jobs:
            raise ValueError('No jobs match the requested filters')
        event('infer_plan', jobs=len(jobs), methods=methods, output=str(output),
              datasets=sorted({j['dataset_id'] for j in jobs}), logits=config['logits'],
              excluded=['FaceDetection','InsectWingBeat'], missing_source_fit='skip and record; never fit on TEST')
        if args.operation == 'plan':
            return 0
        with run_lock(output):
            manifest = dict(schema='jitrl-vq-infer-v1', checkpoint_sha256=context['vq_checkpoint_sha256'],
                            cache_identity=cache.identity, plan_identity=plan['plan_identity'],
                            config=config, code_identity=code_identity())
            manifest_path = output/'experiment.json'
            if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
                raise ValueError('Inference experiment/config/code changed; use a new output name')
            write_json(manifest_path, manifest)
            failures = []
            for job in jobs:
                if STOP:
                    break
                try:
                    task = prepare_task(job, context, payload, source)
                except FileNotFoundError as error:
                    failures.append(dict(job_id=job['job_id'], reason=str(error)))
                    event('infer_missing_fit', job_id=job['job_id'], reason=str(error))
                    continue
                binding = dict(schema='jitrl-vq-infer-v1', job=job,
                     checkpoint_sha256=context['vq_checkpoint_sha256'], cache_identity=cache.identity,
                     plan_identity=plan['plan_identity'], source_fit_sha256=task.fit['commit_sha256'],
                     task_binding=task.binding, code_identity=code_identity(), config=config,
                     device=args.device, test_cases=len(task.dataset), limit_cases=args.limit_cases)
                for method in methods:
                    if STOP:
                        break
                    run_method(task, job, output/'jobs'/job['job_id']/method, binding, config,
                               method, args.device, args.limit_cases, args.stop_after)
                del task
                import gc
                gc.collect()
            write_json(output/'missing_fits.json', failures)
            collect(output)
    return 130 if STOP else 3 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
