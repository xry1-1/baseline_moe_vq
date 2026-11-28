# Small v2-ema

沿用 Small v2 的任务码本、K 和初始化配置。完整可见 patch 参与最近邻量化，EMA 统计使用前向实际命中的码字，分类和异常检测也用同一口径。只在 TRAIN 中采集统计和更新中心。该增量包依赖同一 baseline 下已经部署的 `experiment/small/v1` 和 `experiment/small/v2`。

一次成功的 optimizer step 汇总所有 micro-batch 中各码字的命中次数和 latent 向量和。默认启用命中更新，衰减系数为 `0.99`，每步结束后只写回有命中的中心。用 `--no-ema-update-on-hit` 可改为累计命中统计，每 5000 步计算并写回一次 EMA。续训使用建档时相同的开关和衰减系数。

## A800

把 `vq_small_v2_ema_20261128.zip` 上传到 `/hy-tmp`，执行下列命令完成第 1 轮训练及固定 VAL。

```bash
BASELINE=/hy-tmp/awei_moment_small_20261012/baseline
unzip -n /hy-tmp/vq_small_v2_ema_20261128.zip -d "$BASELINE" &&
  bash "$BASELINE/experiment/small/v2-ema/run.sh" train
```

第 1 轮开始后如果中断，用 `resume` 继续第 1 轮。看到 `epoch1_complete` 后，可在后续实验中运行 `epoch2`。第 2 轮中断时再次使用 `epoch2`。

```bash
bash /hy-tmp/awei_moment_small_20261012/baseline/experiment/small/v2-ema/run.sh resume
bash /hy-tmp/awei_moment_small_20261012/baseline/experiment/small/v2-ema/run.sh epoch2
```

默认运行目录为 `experiment/small/v2-ema/runs/vq-small-v2-ema-01/`。保留整个运行目录，续训读取 `checkpoint_latest.pt` 中的优化器、EMA 累计权重、待提交命中统计和随机数状态。同时留存 `checkpoint_epoch1.pt`、`validation_epoch1.json`。第 2 轮使用 v2 的第二轮学习率 `1e-5`。

控制台在第 1 步、每 1000 步和每轮末显示进度条、累计 step、总损失、重建/VQ/MoE 分项、单步耗时和 UTC 时间戳。逐步指标保存在 `loss.csv` 和 `metrics.jsonl`。控制台日志保存在 `experiment/small/v2-ema/logs/vq-small-v2-ema-01.console.log`。
