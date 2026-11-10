#!/usr/bin/env bash
set -euo pipefail

export WORK="${WORK:-/hy-tmp/awei_moment_small_20261012}"
export PY="$WORK/envs/moment/bin/python"
export V1_ROOT="$WORK/baseline/experiment/small/v1"
export SOURCE="$V1_ROOT/runs/vq-vae-small-v1-epoch1-01/downstream-01"
export FORMAL_NAME=infer-jitrl-formal-ten-datasets-v1
export FORMAL_TOOLS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

test -x "$PY"
test -f "$WORK/base_a800_cache_path.txt"
test -f "$SOURCE/plan.json"
test -f "$V1_ROOT/infer/run.py"
export CACHE="$(cat "$WORK/base_a800_cache_path.txt")"
test -d "$CACHE"
mkdir -p "$V1_ROOT/logs"

"$PY" -B - <<'PYTHON' 2>&1 | tee -a "$V1_ROOT/logs/$FORMAL_NAME.console.log"
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import uuid

sys.path.insert(0, os.environ["FORMAL_TOOLS"])
from report import export_results

v1 = Path(os.environ["V1_ROOT"])
source = Path(os.environ["SOURCE"])
name = os.environ["FORMAL_NAME"]
plan = json.loads((source / "plan.json").read_text(encoding="utf-8"))
config_path = v1 / "infer/configs/jitrl_v1.json"
config = json.loads(config_path.read_text(encoding="utf-8"))
pilot_path = source.parent / "infer-jitrl-weather-h96-64-v1/experiment.json"
if not pilot_path.is_file():
    raise SystemExit("Missing 64-case pilot experiment.json; verify the WORK directory.")
pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
identity = hashlib.sha256()
for path in sorted((v1 / "infer").glob("*.py")):
    identity.update(path.name.encode())
    identity.update(path.read_bytes())
if config != pilot["config"] or identity.hexdigest() != pilot["code_identity"]:
    raise SystemExit("Infer config/code differs from the 64-case pilot. Do not mix experiment versions.")

specifications = [
    dict(kind="long_forecast", dataset_id="ETTh1", horizon=96),
    dict(kind="long_forecast", dataset_id="ETTh2", horizon=96),
    dict(kind="imputation", dataset_id="weather", mode="zero-shot", mask_rate=0.125),
    dict(kind="imputation", dataset_id="ETTm1", mode="zero-shot", mask_rate=0.125),
    dict(kind="imputation", dataset_id="ETTm2", mode="zero-shot", mask_rate=0.125),
    dict(kind="classification", dataset_id="ArrowHead", mode="svm"),
    dict(kind="classification", dataset_id="Beef", mode="svm"),
    dict(kind="classification", dataset_id="Coffee", mode="svm"),
    dict(kind="classification", dataset_id="Fish", mode="svm"),
    dict(kind="classification", dataset_id="Trace", mode="svm"),
]
selected = []
for spec in specifications:
    matches = [job for job in plan["jobs"] if all(job.get(key) == value for key, value in spec.items())]
    if len(matches) != 1:
        raise SystemExit(f"Expected one source job, found {len(matches)}: {spec}")
    job = matches[0]
    fit_path = source / "jobs" / job["job_id"] / "fit.json"
    if not fit_path.is_file():
        raise SystemExit(f"Source FIT is not committed: {fit_path}")
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    binding = fit["binding"]
    if any(binding.get(key) != value for key, value in spec.items()):
        raise SystemExit(f"Source FIT belongs to a different task: {fit_path}")
    if binding["checkpoint_sha256"] != pilot["checkpoint_sha256"]:
        raise SystemExit("Source FIT and pilot checkpoints differ.")
    for descriptor in fit["files"].values():
        artifact = (fit_path.parent / descriptor["path"]).resolve()
        if not artifact.is_relative_to(fit_path.parent.resolve()):
            raise SystemExit(f"Source artifact path is outside its job: {artifact}")
        if not artifact.is_file() or artifact.stat().st_size != descriptor["size"]:
            raise SystemExit(f"Source FIT artifact is missing or has a different size: {artifact}")
        checksum = hashlib.sha256()
        with artifact.open("rb") as stream:
            for block in iter(lambda: stream.read(4*1024*1024), b""):
                checksum.update(block)
        if checksum.hexdigest() != descriptor["sha256"]:
            raise SystemExit(f"Source FIT artifact checksum mismatch: {artifact}")
    coverage = binding["case_order_identity"]["test"]
    selected.append(dict(job=job, test_cases=coverage["samples"], test_elements=coverage["elements"],
                         source_fit_sha256=hashlib.sha256(fit_path.read_bytes()).hexdigest()))

if len({item["job"]["dataset_id"] for item in selected}) != 10:
    raise SystemExit("Formal selection must contain exactly ten distinct datasets.")

protocol = dict(schema="jitrl-vq-formal-ten-datasets-v1", scope="full-TEST",
                source_plan_identity=plan["plan_identity"], checkpoint_sha256=pilot["checkpoint_sha256"],
                cache_identity=pilot["cache_identity"],
                code_identity=identity.hexdigest(), config=config, methods=["static", "jitrl"],
                selected=selected, case_limit=0)
output = source.parent / name
output.mkdir(parents=True, exist_ok=True)
manifest = output / "formal_protocol.json"
if manifest.exists():
    if json.loads(manifest.read_text(encoding="utf-8")) != protocol:
        raise SystemExit("Existing formal output has a different protocol.")
else:
    temporary = output / (".formal-protocol-" + uuid.uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(protocol, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, manifest)
print(json.dumps(dict(event="formal_selection", output=str(output), scope="full-TEST",
                      methods=["static", "jitrl"], selected=selected), ensure_ascii=False), flush=True)

command = [sys.executable, "-B", "-u", str(v1 / "infer/run.py"), "run",
           "--source-downstream", str(source), "--cache", os.environ["CACHE"],
           "--method", "both", "--output-name", name, "--device", "cuda:0",
           "--config", str(config_path)]
for item in selected:
    command.extend(["--job-id", item["job"]["job_id"]])

def save_metrics():
    result = export_results(output, protocol)
    print(json.dumps(dict(event="formal_metrics_saved", **result), ensure_ascii=False), flush=True)
    return result

save_metrics()
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding="utf-8", errors="replace", bufsize=1)

def forward_signal(signum, frame):
    if process.poll() is None:
        process.send_signal(signum)

for signum in (signal.SIGINT, signal.SIGTERM):
    signal.signal(signum, forward_signal)
try:
    for line in process.stdout:
        print(line, end="", flush=True)
        try:
            message = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(message, dict) and message.get("event") == "infer_job_end":
            if save_metrics().get("has_errors") and process.poll() is None:
                process.terminate()
    returncode = process.wait()
finally:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    if process.stdout is not None:
        process.stdout.close()
result = save_metrics()
if result.get("has_errors") or (returncode == 0 and not result.get("all_complete")):
    raise SystemExit(3)
raise SystemExit(returncode if returncode >= 0 else 128-returncode)
PYTHON
