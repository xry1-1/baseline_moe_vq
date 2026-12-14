# MOMENT-Small 原生对照

本实验的服务器目录为 `/hy-tmp/awei_moment_small_20261012/baseline/experiment/small/origin`。入口为本目录的 `run.sh`。训练从随机初始化开始，使用此前 Base 和 VQ-Small 已经划分的 TRAIN、VAL。

## 服务器部署

把 `moment_small_origin_cached_2epoch.zip` 上传到 A800 的 `/hy-tmp/`。压缩包自带 `experiment/small/origin/` 目录层级，在服务器 Bash 中执行：

```bash
BASE=/hy-tmp/awei_moment_small_20261012/baseline
ORIGIN="$BASE/experiment/small/origin"
ZIP=/hy-tmp/moment_small_origin_cached_2epoch.zip
unzip -tq "$ZIP" && unzip -nq "$ZIP" -d "$BASE" && (
  cd "$ORIGIN" && sha256sum --quiet -c SHA256SUMS
)
```

首次训练时运行：

```bash
ORIGIN=/hy-tmp/awei_moment_small_20261012/baseline/experiment/small/origin
tmux new-session -d -s moment-small-official-2ep "bash '$ORIGIN/run.sh' train"
tail -F "$ORIGIN/records/moment-small-official-cache-01/train.log"
```

`Ctrl+C` 结束 `tail` 后，后台训练继续。想先检查时，可运行 `bash "$ORIGIN/run.sh" check`；正式训练也会检查缓存。若上一次已经在旧目录启动了同一训练，请先查看下方“已有服务器结果”，避免重复训练。

## 配置与数据

| 项目 | 设置 |
| --- | --- |
| 模型 | 本机官方 research 源码快照 `3ab637e413f35f2c317573c0ace280d825c558de`。原生 Small 为 6 层、8 头、隐藏维度 512、FFN 2048，共 41,630,984 个参数 |
| 输入与目标 | 窗口 512、patch 8、随机遮挡比例 0.3，在被遮且有效的位置计算重建 MSE |
| 训练 | 单 GPU、BF16、训练 batch 2048、验证 batch 3072、workers 5、seed 13。AdamW、权重衰减 0.05、梯度裁剪 5，余弦学习率跨两轮从 `1e-4` 到 `1e-5` |
| 数据 | 从 `/hy-tmp/awei_moment_small_20261012/base_a800_cache_path.txt` 取得共享缓存路径，只读打开已提交的 TRAIN 和 VAL 窗口、掩码及标准化统计 |
| 已归档的缓存规模 | TRAIN 102,979,455 个窗口、VAL 15,647,071 个。每轮 50,283 个训练 batch，两轮共 100,566 步，以服务器输出的 `READY` 为准 |

缓存身份为 `87ace257e9edb4306aa631e78a4dd25239722e4d8ed59e1e488e6f2bcaa319c2`。程序优先复用同级 `v2/runs/vq-small-v2-01/orders` 的已提交顺序；缺少对应轮次时只在当前运行的记录目录生成该轮的读取排列。两轮各做一次完整预训练验证。没有完整可见 patch 的序列在 RevIN 中使用均值 0、尺度 1；具有可见 patch 时采用官方统计。

## 日志与结果

所有下列路径均相对于 `experiment/small/origin/`。默认运行名为 `moment-small-official-cache-01`。

| 路径 | 内容 |
| --- | --- |
| `records/moment-small-official-cache-01/train.log` | 首步、每 1,000 步和轮末的进度、loss、LR、单步耗时、UTC 时间 |
| `records/moment-small-official-cache-01/config.yaml` | 本次生效配置、缓存及 TRAIN/VAL 标识 |
| `runs/moment-small-official-cache-01/loss.csv` 和 `metrics.jsonl`（同目录） | 每步原始 loss、轮次、步数和计时；JSONL 还记录验证与完成事件 |
| `runs/moment-small-official-cache-01/validation.csv` | 每轮的验证 loss 和对应的 checkpoint 文件名 |
| `runs/moment-small-official-cache-01/MOMENT_checkpoint_<step>.pth` | 每 5,000 步以及每轮末的模型、优化器和 AMP scaler |
| `tensorboard/moment-small-official-cache-01/` | 两个标量 `train/loss`、`train/reconstruction_loss` 的事件文件 |

```bash
ORIGIN=/hy-tmp/awei_moment_small_20261012/baseline/experiment/small/origin
RUN="$ORIGIN/runs/moment-small-official-cache-01"
tail -n 3 "$RUN/loss.csv"
cat "$RUN/validation.csv"
tail -n 1 "$RUN/metrics.jsonl"
```

末行出现 `run_complete`、`epoch=2`，表示两轮训练与验证完成。启动 TensorBoard：

```bash
tmux new-session -d -s tb-moment-small-6010 \
  'bash /hy-tmp/awei_moment_small_20261012/baseline/experiment/small/origin/run.sh tensorboard'
```

在 VS Code 转发远程端口 `6010`，打开端口面板显示的本地地址。如果旧面板仍占用 6010，可用 `TB_PORT=6011` 启动本实验的 TensorBoard，并使用新的会话名和转发端口 6011。

## 已有服务器结果

已在旧缓存版目录 `/hy-tmp/awei_moment_small_20261012/official_small_cached_2epoch_20261130` 启动的进程会继续向原路径写入。让它完成后，可用下面的命令把已有指标、checkpoint 和日志复制到本实验目录，随后直接从本目录启动 TensorBoard 即可从指标补录曲线。请在旧训练命令退出后执行。此段仅适用于上一次使用相同缓存的训练。

```bash
(
  set -eu
  WORK=/hy-tmp/awei_moment_small_20261012
  ORIGIN="$WORK/baseline/experiment/small/origin"
  OLD="$WORK/official_small_cached_2epoch_20261130"
  NAME=moment-small-official-cache-01
  export OLD NAME
  "$WORK/envs/moment/bin/python" - <<'PY'
import csv, json, os
from pathlib import Path
run = Path(os.environ["OLD"]) / "runs" / os.environ["NAME"]
with (run / "metrics.jsonl").open() as f:
    last = json.loads(next(line for line in reversed(f.readlines()) if line.strip()))
with (run / "validation.csv").open() as f:
    rows = list(csv.DictReader(f))
if (last.get("event"), last.get("epoch")) != ("run_complete", 2) or [r["epoch"] for r in rows] != ["1", "2"]:
    raise SystemExit("旧训练尚未完成两轮验证。")
if not all((run / r["checkpoint"]).is_file() for r in rows):
    raise SystemExit("旧运行缺少验证对应的 checkpoint。")
PY
  for part in runs records; do
    test -d "$OLD/$part/$NAME"
    test ! -e "$ORIGIN/$part/$NAME" || { echo "目标已存在，请核对：$ORIGIN/$part/$NAME"; exit 1; }
  done
  mkdir -p "$ORIGIN/runs" "$ORIGIN/records"
  cp -a --reflink=auto "$OLD/records/$NAME" "$ORIGIN/records/"
  cp -a --reflink=auto "$OLD/runs/$NAME" "$ORIGIN/runs/"
)
```

复制完成后查看本目录的 `validation.csv` 和 `metrics.jsonl`。历史 `config.yaml` 保留该次训练启动时使用的路径。
