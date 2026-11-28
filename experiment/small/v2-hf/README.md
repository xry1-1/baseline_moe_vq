# Small v2-hf

以现有 Small v2 代码和初始化配置为起点。每累计 100 次成功的优化器更新，运行一次 v2 的 ReCast 码本刷新。step、候选池和随机数状态跨 epoch 连续。该增量包依赖同一 baseline 下已经部署的 `experiment/small/v1` 和 `experiment/small/v2`。

## A800

把 `vq_small_v2_hf_20261128.zip` 上传到 `/hy-tmp`，执行下列命令完成第 1 轮训练及固定 VAL。

```bash
BASELINE=/hy-tmp/awei_moment_small_20261012/baseline
unzip -n /hy-tmp/vq_small_v2_hf_20261128.zip -d "$BASELINE" &&
  bash "$BASELINE/experiment/small/v2-hf/run.sh" train
```

第 1 轮开始后如果中断，用 `resume` 继续第 1 轮。看到 `epoch1_complete` 后，可在后续实验中运行 `epoch2`。第 2 轮中断时再次使用 `epoch2`。

```bash
bash /hy-tmp/awei_moment_small_20261012/baseline/experiment/small/v2-hf/run.sh resume
bash /hy-tmp/awei_moment_small_20261012/baseline/experiment/small/v2-hf/run.sh epoch2
```

默认运行目录为 `experiment/small/v2-hf/runs/vq-small-v2-hf-01/`。保留整个运行目录，续跑读取 `checkpoint_latest.pt`，并保留独立的 `checkpoint_epoch1.pt` 和 `validation_epoch1.json`。第 2 轮从第 1 轮的模型、优化器和码本状态接续，使用 v2 的第二轮学习率 `1e-5`。

控制台在第 1 步、每 1000 步和每轮末显示进度条、累计 step、总损失、重建/VQ/MoE 分项、单步耗时和 UTC 时间戳。逐步指标保存在 `loss.csv` 和 `metrics.jsonl`。控制台日志保存在 `experiment/small/v2-hf/logs/vq-small-v2-hf-01.console.log`。
