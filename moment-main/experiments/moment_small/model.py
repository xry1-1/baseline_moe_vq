"""Build only the MOMENT implementation in the containing Main project."""
from argparse import Namespace
import hashlib
import importlib
import json
from pathlib import Path
import sys


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_model(config_path, *, project_root=None):
    root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
    expected = root / "momentfm/models/moment.py"
    if not expected.is_file():
        raise FileNotFoundError(f"Main model is missing at {expected}; extract into the actual moment-main root")
    sys.path.insert(0, str(root))
    module = importlib.import_module("momentfm.models.moment")
    actual = Path(module.__file__).resolve()
    if actual != expected.resolve():
        raise ImportError(f"Refusing another MOMENT package: imported {actual}, expected {expected}")
    t5 = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if any(t5.get(key) != value for key, value in
           dict(d_model=512, num_layers=6, num_heads=8, d_ff=2048, d_kv=64).items()):
        raise ValueError("This experiment requires paper Small: D512, 6 layers, 8 heads, FFN2048")
    config = Namespace(
        task_name="reconstruction", transformer_backbone="google/flan-t5-small",
        transformer_type="encoder_only", t5_config=t5, d_model=512,
        seq_len=512, patch_len=8, patch_stride_len=8, mask_ratio=.3,
        randomly_initialize_backbone=True, enable_gradient_checkpointing=True,
        freeze_embedder=False, freeze_encoder=False, freeze_head=False,
        patch_dropout=.1, head_dropout=.1, add_positional_embedding=True,
    )
    model = module.MOMENT(config)
    cfg = model.encoder.config
    architecture = dict(num_layers=len(model.encoder.block), num_heads=cfg.num_heads,
                        d_ff=cfg.d_ff, d_model=cfg.d_model)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if total != trainable or architecture != dict(num_layers=6, num_heads=8, d_ff=2048, d_model=512):
        raise ValueError("Unexpected frozen parameters or Small architecture")
    files = {path.relative_to(root).as_posix(): file_sha256(path)
             for path in sorted((root / "momentfm").rglob("*.py"))}
    source = dict(model_file=str(actual), model_sha256=file_sha256(actual),
                  model_source_files=files, architecture=architecture,
                  total_parameters=total, trainable_parameters=trainable,
                  t5_config_sha256=file_sha256(config_path))
    return model, source


def weights_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
