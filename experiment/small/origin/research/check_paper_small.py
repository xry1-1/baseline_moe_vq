"""Offline structure check; optional tiny forward/backward and strict reload.

Does not load PILE, launch W&B, save checkpoints or claim a training ETA.
"""
import argparse
import io
import json

import torch

from moment.models.moment import MOMENT
from moment.utils.config import Config
from moment.utils.paper_support import paper_model_signature
from moment.utils.utils import control_randomness, parse_config


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", default="configs/pretraining/pretrain_small_paper.yaml")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--gpu_id", type=int, default=0)
    cli.add_argument("--forward-test", action="store_true")
    options = cli.parse_args()
    cfg = Config(config_file_path=options.config, default_config_file_path="configs/default.yaml").parse()
    if not cfg.get("paper_training"):
        raise ValueError("Use the independent paper configuration")
    if options.device == "cuda":
        if not torch.cuda.is_available() or not 0 <= options.gpu_id < torch.cuda.device_count():
            raise RuntimeError("Requested CUDA GPU unavailable")
        device = torch.device(f"cuda:{options.gpu_id}")
        if cfg["use_amp"] and cfg["torch_dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 is unavailable")
    else:
        device = torch.device("cpu")
        torch.set_num_threads(min(4, torch.get_num_threads()))
    cfg["device"] = device
    control_randomness(cfg["random_seed"])
    args = parse_config(cfg)
    model = MOMENT(args).to(device)
    task = argparse.Namespace(args=args, model=model)
    print("PAPER_MODEL " + json.dumps(paper_model_signature(task), sort_keys=True), flush=True)
    assert len(model.encoder.block) == 6
    assert model.encoder.block[0].layer[0].SelfAttention.n_heads == 8
    assert model.patch_embedding.add_positional_embedding
    assert model.encoder.block[0].layer[0].SelfAttention.has_relative_attention_bias
    print("PAPER_STRUCTURE_OK: layers=6 heads=8 width=512 ff=2048; absolute+relative positions", flush=True)
    if not options.forward_test:
        return
    x = torch.randn(2, 1, 512, device=device)
    input_mask = torch.ones(2, 512, device=device, dtype=torch.long)
    fixed_mask = torch.ones_like(input_mask)
    fixed_mask[:, :160] = 0
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["init_lr"], weight_decay=cfg["weight_decay"])
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=device.type == "cuda" and cfg["use_amp"]):
        output = model(x_enc=x, input_mask=input_mask, mask=fixed_mask)
        weight = (input_mask * (1-output.pretrain_mask)).unsqueeze(1)
        loss = (weight * (output.reconstruction-x).square()).nansum() / (weight.sum()+1e-7)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite smoke loss")
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all().item() for g in grads):
        raise RuntimeError("Missing/non-finite smoke gradients")
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_norm"])
    optimizer.step()
    model.eval()
    with torch.no_grad():
        expected = model(x_enc=x, input_mask=input_mask, mask=fixed_mask).reconstruction
    stream = io.BytesIO()
    torch.save({"model_state_dict": model.state_dict()}, stream)
    stream.seek(0)
    second = MOMENT(args).to(device)
    second.load_state_dict(torch.load(stream, map_location=device, weights_only=True)["model_state_dict"], strict=True)
    second.eval()
    with torch.no_grad():
        actual = second(x_enc=x, input_mask=input_mask, mask=fixed_mask).reconstruction
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print(f"PAPER_FORWARD_BACKWARD_RELOAD_OK: tiny synthetic batch=2 loss={loss.item():.8f}; not a full-batch GPU test", flush=True)


if __name__ == "__main__":
    main()
