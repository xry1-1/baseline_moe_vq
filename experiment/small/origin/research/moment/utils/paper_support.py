"""Explicit local T5 configuration and visible, paper-only dataset selection.

No raw data, split rules, resampling or reader implementations are rewritten.
"""
import hashlib
import json
from pathlib import Path


def config_file_hash(args):
    path = getattr(args, "transformer_config_path", None)
    if not path:
        return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_local_t5_config(args):
    path = getattr(args, "transformer_config_path", None)
    if not path:
        if getattr(args, "paper_training", False):
            raise ValueError("paper_training requires transformer_config_path")
        return None
    if not args.randomly_initialize_backbone:
        raise ValueError("Local architecture override requires random initialization")
    from transformers import T5Config
    content = Path(path).read_bytes()  # local JSON only; no Hub access
    values = json.loads(content)
    if values.get("model_type") != "t5":
        raise ValueError("Local configuration must have model_type=t5")
    config = T5Config.from_dict(values)
    if args.d_model != config.d_model:
        raise ValueError("d_model differs from the local T5 configuration")
    if getattr(args, "paper_training", False):
        actual = (config.d_model, config.num_layers, config.num_heads, config.d_ff)
        if actual != (512, 6, 8, 2048):
            raise ValueError(f"Paper Small dimensions must be (512,6,8,2048), got {actual}")
        if args.transformer_type != "encoder_only" or not args.add_positional_embedding:
            raise ValueError("Paper Small requires encoder_only and absolute positions")
    config.paper_source_sha256 = hashlib.sha256(content).hexdigest()
    return config


def paper_model_signature(task):
    if not getattr(task.args, "paper_training", False):
        return None
    cfg = task.model.encoder.config
    return dict(d_model=cfg.d_model, num_layers=cfg.num_layers,
                num_heads=cfg.num_heads, d_ff=cfg.d_ff,
                feed_forward_proj=cfg.feed_forward_proj,
                parameters=sum(p.numel() for p in task.model.parameters()),
                loaded_config_sha256=getattr(cfg, "paper_source_sha256", None),
                current_config_sha256=config_file_hash(task.args))


def select_pretraining_datasets(dataset_classes, args):
    if not getattr(args, "paper_training", False):
        return [ds for ds in dataset_classes if ds.length_timeseries >= args.seq_len]
    kept = []
    for ds in dataset_classes:
        reader = type(ds).__name__
        path = getattr(ds, "full_file_path_and_name", "unknown")
        field = getattr(ds, "length_timeseries", None)
        legacy_keep = field is not None and field >= args.seq_len
        # These original readers create full sliding windows, not padded items.
        # Their negative __len__ for a too-short split is a known limitation.
        # Exclude explicitly, without calling invalid Python len or inventing
        # a padded window/new split. Short/classification readers already pad.
        if reader in {"LongForecastingDataset", "AnomalyDetectionDataset"} and field < args.seq_len:
            count, reason = 0, "no_full_window_original_reader_has_no_padding"
        else:
            try:
                count = len(ds)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid dataset length: {path}; split={args.data_split}; "
                                 f"reader={reader}; length_field={field}") from exc
            reason = "valid_samples" if count else "empty_split"
        if count:
            kept.append(ds)
        print("PAPER_DATA_SELECTION " + json.dumps(dict(
            split=args.data_split, path=path, reader=reader, length_field=field,
            samples=count, legacy_keep=bool(legacy_keep), paper_keep=bool(count),
            reason=reason), ensure_ascii=True), flush=True)
    print(f"PAPER_DATA_SUMMARY split={args.data_split} candidates={len(dataset_classes)} "
          f"retained={len(kept)} excluded={len(dataset_classes)-len(kept)}", flush=True)
    return kept
