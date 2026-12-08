"""Verify completed Main V2 EMA checkpoints and their task-bank state."""
from copy import deepcopy
from functools import lru_cache
import importlib.metadata
import json
import math
from pathlib import Path

from moment_base.common import _no_links, fingerprint, sha256_file

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
MAIN = EXP.parents[1]
SCHEMA = "small-v2-ema-main-downstream-seed-context-v1"


def runtime_versions():
    return {name: importlib.metadata.version(name) for name in ("torch", "numpy", "transformers")}


def verify_sources(binding):
    source = binding["model_source"]
    for relative, digest in source["model_source_files"].items():
        path = _no_links(MAIN / relative)
        if not path.is_relative_to(MAIN) or sha256_file(path) != digest:
            raise ValueError(f"Native Main source differs from pretraining: {relative}")
    for relative, digest in binding["experiment_source_files"].items():
        path = _no_links(EXP / relative)
        if not path.is_relative_to(EXP) or sha256_file(path) != digest:
            raise ValueError(f"Training source differs from checkpoint: {relative}")
    if sha256_file(EXP / "configs/t5-small.json") != source["t5_config_sha256"]:
        raise ValueError("T5 configuration differs from pretraining")
    if sha256_file(EXP / "compat/SOURCE.json") != source["compatibility_manifest_sha256"]:
        raise ValueError("EMA compatibility manifest differs from pretraining")
    vq=json.loads((EXP/'configs/vq_ema.json').read_text(encoding='utf-8'))
    if any(source['quantizer_info'].get(k)!=vq[k] for k in ('vq_latent_dim','vq_initial_codebook_size',
            'vq_commitment_cost','vq_loss_coef','moe_num_experts','moe_top_k','moe_aux_loss_coef')):
        raise ValueError('VQ/MoE configuration differs from pretraining')


def verify_quantizer_state(binding, state):
    import torch
    specs=binding.get('data',{}).get('codebooks')
    if not isinstance(specs,dict) or not specs:
        raise ValueError('Checkpoint has no task codebook registry')
    total=0
    for index,key in enumerate(sorted(specs)):
        spec=specs[key]
        if (not isinstance(spec,dict) or spec.get('task') not in {'forecast','imputation','classification','anomaly'}
                or type(spec.get('size')) is not int or spec['size']<1):
            raise ValueError('Invalid task codebook registry')
        centers=state.get(f'vq_vae._banks.{index}.centers')
        if (not torch.is_tensor(centers) or tuple(centers.shape)!=(spec['size'],64)
                or not centers.is_floating_point() or not torch.isfinite(centers).all()):
            raise ValueError(f'Invalid codebook tensor for {key}')
        total+=spec['size']
    for name,shape,dtype in [('ema_mass',(total,),None),('pending_count',(total,),torch.long),
                              ('pending_sum',(total,64),None)]:
        tensor=state.get('vq_vae.'+name)
        if (not torch.is_tensor(tensor) or tuple(tensor.shape)!=shape or (dtype is not None and tensor.dtype!=dtype)
                or not torch.isfinite(tensor).all()):
            raise ValueError(f'Invalid EMA quantizer state: {name}')


def _signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=1)
def _read(path, signature):
    import torch
    digest = sha256_file(path)
    # Trusted user's local checkpoint, also containing Python/NumPy RNG state.
    value = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if _signature(path) != signature:
        raise ValueError("Checkpoint changed while reading")
    if (not isinstance(value, dict) or not isinstance(value.get("binding"), dict)
            or not isinstance(value.get("model"), dict) or not value["model"]
            or any(not torch.is_tensor(v) for v in value["model"].values())):
        raise ValueError("Not an EMA Main training checkpoint")
    # Do not retain Adam states and RNG in the evaluator's checkpoint cache.
    return dict(checkpoint_sha256=digest, **{k: value[k] for k in
        ("binding", "model", "state", "epoch", "step", "validation", "consumed_samples") if k in value})


def load_checkpoint(cache, checkpoint_path):
    checkpoint = _no_links(Path(checkpoint_path)).resolve(strict=True)
    allowed = {"checkpoint_best.pt", "checkpoint_epoch1.pt", "checkpoint_epoch2.pt", "checkpoint_final.pt"}
    if checkpoint.name not in allowed or checkpoint.parent.parent.name != "checkpoints":
        raise ValueError("Select best/epoch1/epoch2/final from the completed run's checkpoints directory")
    payload = _read(checkpoint, _signature(checkpoint))
    binding = payload["binding"]
    if binding.get("schema") != "small-v2-ema-main-v1" or binding.get("epochs") != 2:
        raise ValueError("Expected the two-epoch small_v2_ema_main run")
    architecture = dict(num_layers=6,num_heads=8,d_ff=2048,d_model=512)
    info=binding.get('model_source',{}).get('quantizer_info',{})
    if (binding.get("model_source", {}).get("architecture") != architecture
            or any(info.get(k)!=v for k,v in dict(vq_latent_dim=64,moe_num_experts=8,moe_top_k=2).items())):
        raise ValueError("Expected Small 6 layers, 8 heads, FFN2048, D512")
    if any(binding.get("versions",{}).get(k) != v for k,v in runtime_versions().items()):
        raise ValueError("Use the same torch/NumPy/transformers runtime environment as training")
    if binding.get("data",{}).get("cache_identity") != cache.identity:
        raise ValueError("Training checkpoint and shared cache differ")
    for split in ("train", "val"):
        view = cache.dataset("pretrain", split)
        original = binding["data"]["splits"][split]
        if original.get("view_identity") != view.identity or original.get("rows") != len(view):
            raise ValueError(f"Checkpoint and frozen {split} cache view differ")
        if binding.get(split+"_rows") != len(view):
            raise ValueError(f"Checkpoint {split} sample count differs")
    records = checkpoint.parents[2] / "records" / checkpoint.parent.name
    try:
        completion = json.loads((records / "completion.json").read_text(encoding="utf-8"))
        recorded = json.loads((records / "training_binding.json").read_text(encoding="utf-8"))
        registry = json.loads((records/'codebook_registry.json').read_text(encoding='utf-8'))
        history = [json.loads(line) for line in (records / "validation.jsonl").read_text(encoding="utf-8").splitlines() if line]
    except FileNotFoundError as exc:
        raise ValueError("Run completion/validation records are missing; finish both epochs first") from exc
    if (recorded != binding or completion.get("completed_epochs") != 2
            or completion.get("consumed_samples") != 2*binding["train_rows"]
            or [row.get("epoch") for row in history] != [1,2]
            or any(type(row.get("reconstruction_loss")) not in (float,int) or not math.isfinite(row["reconstruction_loss"]) or row["reconstruction_loss"] < 0 for row in history)):
        raise ValueError("Run completion records do not prove two validated epochs")
    if registry!=binding['data'].get('codebooks'):
        raise ValueError('Recorded codebook registry differs from the checkpoint')
    best = min(history, key=lambda row: row["reconstruction_loss"])
    if completion.get("best_validation_loss") != best["reconstruction_loss"]:
        raise ValueError("Completed run best VAL does not match validation history")
    if checkpoint.name == "checkpoint_best.pt":
        if (payload.get("epoch") != best["epoch"] or payload.get("validation") != best
                or payload.get("step") != best["step"]
                or payload.get("consumed_samples") != best["epoch"]*binding["train_rows"]):
            raise ValueError("Selected best weights do not match the lowest pretraining VAL result")
        epoch = best["epoch"]
    else:
        state = payload.get("state", {})
        epoch = 1 if checkpoint.name == "checkpoint_epoch1.pt" else 2
        if (state.get("validated_epochs") != epoch or state.get("consumed_samples") != epoch*binding["train_rows"]
                or state.get("validation_history") != history[:epoch]):
            raise ValueError("Selected epoch checkpoint has not completed its corresponding VAL")
    verify_sources(binding)
    verify_quantizer_state(binding,payload['model'])
    return dict(payload, epoch=epoch)


def model_config_for(binding, *, evaluation_seed=None):
    t5 = json.loads((EXP / "configs/t5-small.json").read_text(encoding="utf-8"))
    vq=json.loads((EXP/'configs/vq_ema.json').read_text(encoding='utf-8'))
    vq['ema_decay']=binding['ema_decay']
    config=dict(t5, **vq, seq_len=512,patch_len=8,patch_stride_len=8,mask_ratio=.3,
        transformer_backbone="google/flan-t5-small",transformer_type="encoder_only",
        patch_dropout=.1,head_dropout=.1,add_positional_embedding=True,
        revin_affine=False,value_embedding_bias=False,orth_gain=1.41,
        codebooks=deepcopy(binding['data']['codebooks']),
        expected_parameter_count=173842248)
    if evaluation_seed is not None:
        if type(evaluation_seed) is not int or not 0<=evaluation_seed<2**32:
            raise ValueError('Evaluation seed must be an integer in [0, 2**32)')
        config['evaluation_seed']=evaluation_seed
    return config


def _adapt(payload, config, cache):
    from model_adapter import native_provenance
    provenance = native_provenance(MAIN, config)
    return dict(run_identity=fingerprint(dict(schema=SCHEMA,checkpoint=payload["checkpoint_sha256"],
                    cache=cache.identity,model=provenance)),
        settings=dict(model=provenance),cache_identity=cache.identity,
        model_state_dict=payload["model"],_recovery=dict(checkpoint_sha256=payload["checkpoint_sha256"]))


def _binding(virtual):
    return {key:virtual[key] for key in ("run_identity","settings","cache_identity")}


def base_view_identities(cache,config):
    """Canonical cache memberships before the seed-tagged anomaly wrapper."""
    from eval_common import select_groups
    from selected_plan import DEFAULT_HORIZONS
    from moment_base.downstream.catalog import _job
    from moment_base.downstream.forecast import settings
    identities={}
    jobs=[]
    for group in select_groups(cache):
        kind=group['kind']
        if kind=='long_forecast':jobs.extend(_job(group,kind,horizon=h,epochs=settings(kind,group['dataset_id'],h)['epochs']) for h in DEFAULT_HORIZONS)
        elif kind=='classification':jobs.append(_job(group,kind,mode='svm'))
        else:jobs.extend(_job(group,kind,mode=m) for m in ['zero-shot','linear-probe'])
    for job in jobs:
        kind=job['kind']
        view={'long_forecast':'forecast','classification':'classification','anomaly':'reconstruction'}[kind]
        splits=('train','test') if kind=='classification' else ('test',) if job.get('mode')=='zero-shot' else ('train','val','test')
        identities[job['job_id']]={split:cache.dataset(view,split,job['group_id'],job.get('horizon',0)).identity for split in splits}
    return identities


def prepare_context(payload, checkpoint_path, cache, output_root, device, *, evaluation_seed=13):
    from moment_base.downstream.reconstruction import METRIC_SHA
    checkpoint,output,root = map(lambda p:_no_links(Path(p)),(checkpoint_path,output_root,cache.root))
    if output.is_relative_to(root) or root.is_relative_to(output) or checkpoint.is_relative_to(output):
        raise ValueError("Evaluation output must be separate from cache and checkpoint files")
    if not output.is_relative_to(EXP):
        raise ValueError("Keep evaluation results inside experiments/small_v2_ema_main")
    if output.is_relative_to(HERE):
        raise ValueError("Evaluation results must be outside the evaluation source directory")
    reference = HERE / "reference"
    if sha256_file(reference / "moment/utils/anomaly_detection_metrics.py") != METRIC_SHA:
        raise ValueError("Pinned anomaly metric source changed")
    config=model_config_for(payload["binding"],evaluation_seed=evaluation_seed)
    virtual=_adapt(payload,config,cache)
    return dict(schema=SCHEMA,evaluation_seed=evaluation_seed,checkpoint=str(checkpoint),checkpoint_sha256=payload["checkpoint_sha256"],
        checkpoint_expected=_binding(virtual),model_config=config,cache_root=str(root),repo=str(MAIN),
        research_repo=str(reference),pretrain_run=str(output),jobs_root=str(output/"jobs"),device=str(device),
        base_view_identities=base_view_identities(cache,config))


def load_final(context, *, loader=None):
    cache=context["cache"]
    if context.get("schema")!=SCHEMA or context.get("repo")!=str(MAIN) or context.get("research_repo")!=str(HERE/"reference"):
        raise ValueError("Downstream context does not bind this EMA Main model")
    if "cache_root" in context and context["cache_root"]!=str(_no_links(Path(cache.root))):
        raise ValueError("Cache path changed after planning")
    payload=load_checkpoint(cache,Path(context["checkpoint"]))
    config=model_config_for(payload["binding"],evaluation_seed=context.get('evaluation_seed'))
    virtual=_adapt(payload,config,cache)
    if (payload["checkpoint_sha256"]!=context["checkpoint_sha256"]
            or context.get("checkpoint_expected")!=_binding(virtual) or context.get("model_config")!=config):
        raise ValueError("Downstream checkpoint or configuration changed after planning")
    if context.get('base_view_identities')!=base_view_identities(cache,config):
        raise ValueError('Canonical dataset memberships changed after seed planning')
    return virtual
