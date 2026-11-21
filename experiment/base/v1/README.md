# MOMENT Base v1 · VQ-VAE + MoE

本实验测量 VQ-VAE 与 MoE 联合接入后，MOMENT Base 的预训练与下游表现。原生对照是 A800 上已训练两轮的 `base-a800-01`。增强模型从随机初始化开始训练，两项改动一起进入本轮对比。

## 模型与对照口径

| 项目 | Base v1 设置 |
|---|---|
| 骨干 | FLAN-T5-Base encoder，12 层、12 个注意力头、维度 768、FFN 3072 |
| 输入 | 单变量窗口 512 点，RevIN 后按不重叠的 8 点切成 64 个 patch |
| VQ-VAE | patch embedding 后、T5 前，768→64→768，可训练码本 256×64，L2 最近邻与 STE，完整可见有效 patch 参与 |
| MoE | 每层 FFN 替换为 8 个 gated-GELU 专家，Top-2 路由，专家 768→3072→768 |
| 训练目标 | 遮挡重建 MSE + 1.0 ×（码本 MSE + 0.25 × commitment MSE）+ 0.01 × MoE 负载均衡损失 |
| 参数 | 732,685,000，完整模型实际计数 |
| 预训练 | 完整 TRAIN 两轮、seed 13、effective batch 2048、BF16，AdamW，学习率 1e-4 到 1e-5 跨两轮余弦衰减 |
| 数据 | 读取已有共享缓存的固定 TRAIN/VAL，预期 cache identity 为 `87ace257e9edb4306aa631e78a4dd25239722e4d8ed59e1e488e6f2bcaa319c2` |
| 收尾 | 每轮计算固定遮挡 VAL。最后以最终权重无随机遮挡遍历完整 TRAIN，导出码本活跃 ID 和计数 |

模型、更新引擎、缓存读取器和下游任务实现沿用同一 checkout 的 `../../small/v1`。Base 的配置、训练状态和 checkpoint 格式在本目录独立定义。恢复时核对源码、配置、共享缓存、运行库和训练设置。

MoE 沿用 Small 的实现并关闭 encoder 梯度检查点。microbatch 初始设为 16，原生 Base 用 256。MoE 辅助损失在各 microbatch 内计算。后续以同一缓存、任务配置和指标协议比较，记录参数量、microbatch、实际更新次数与耗时差异。

## A800 操作

将增量 ZIP 上传为 `/hy-tmp/moment_base_vq_moe_v1_20261121.zip`。以下命令把新目录解压到现有 baseline，`-n` 保留已有文件。

```bash
unzip -n /hy-tmp/moment_base_vq_moe_v1_20261121.zip -d /hy-tmp/awei_moment_small_20261012/baseline
export WORK=/hy-tmp/awei_moment_small_20261012
export BASE_V1="$WORK/baseline/experiment/base/v1"
export RUN_NAME=vq-moe-base-v1-01
export MICRO_BATCH=16
bash "$BASE_V1/run.sh" preflight
bash "$BASE_V1/run.sh" inspect
```

检查预检输出的 `BASE_PREFLIGHT_OK`、三个 loss 分项及显存分配。预检用合成数据执行一个 Base 大小的更新。`inspect` 输出真实缓存身份、训练/验证样本数和轮数，正式入口校验缓存身份与原生 Base 对照一致。要调整 microbatch，在正式训练前修改 `MICRO_BATCH`，并以该值再次预检。正式跑两轮，存储空间须覆盖最终和滚动 checkpoint，以及原子保存时的临时副本。训练与评估开销以 A800 实测为准。

```bash
bash /hy-tmp/awei_moment_small_20261012/baseline/experiment/base/v1/run.sh train
```

需要预先安排暂停时，在 `train` 或 `resume` 后加 `--stop-after-updates` 和目标累计 step，程序会在该更新边界保存。终端中断后，从最近一次已提交的 checkpoint 恢复，沿用相同运行名与训练参数。

```bash
bash /hy-tmp/awei_moment_small_20261012/baseline/experiment/base/v1/run.sh resume
```

默认运行目录为 `runs/vq-moe-base-v1-01`。训练输出 `event=complete` 后执行计划与下游 TEST。下游默认同时处理 1 个分组以控制显存用量，冻结整个含 VQ/MoE 的骨干；linear probe 重新拟合任务头，分类使用 TRAIN-only SVM。沿用固定数据、全通道长预测以及对 FaceDetection、InsectWingBeat 和异常子集的排除规则。正式缓存预期有 704 个 TEST 配置，以生成的计划为准。

```bash
bash /hy-tmp/awei_moment_small_20261012/baseline/experiment/base/v1/run.sh plan
bash /hy-tmp/awei_moment_small_20261012/baseline/experiment/base/v1/run.sh all
```

`all` 可在同名输出目录续跑。只汇总已提交的 TEST 时，运行 `bash /hy-tmp/awei_moment_small_20261012/baseline/experiment/base/v1/run.sh collect`。如果另开终端，依旧使用该次训练实际配置的环境变量或默认值。

## 核对记录与指标

| 文件，相对运行目录 | 内容 |
|---|---|
| `config.resolved.json` | 架构、更新设定、运行库、源码及缓存身份 |
| `loss.csv`、`metrics.jsonl` | 跨两轮累计 step、总 loss、重建/VQ/MoE 分项、学习率及阶段日志 |
| `validation_epoch1.json`、`validation_epoch2.json` | 两轮各自的 VAL 结果 |
| `checkpoint_latest.pt`、`checkpoint_final.pt` | 可恢复状态、完成后可供下游使用的权重 |
| `codebook_memory.pt` | 最终权重的 TRAIN-only 活跃码字记录 |
| `downstream-01/results/metrics.csv`、`coverage.csv` | 已提交 TEST 指标、任务覆盖 |

与原生 Base 的比较使用其独立 collector 结果。本机已有 `D:/something/moment-base-result/metrics.csv` 与同目录的 `coverage.csv`。按任务、数据集、预测步长、模式、mask 比例和指标匹配，并核对 cache、view、scaler、case order 与 metric protocol。训练 loss 横向比较使用重建 MSE。原生 Base 与本实现的固定 VAL 遮挡种子派生公式不同，模型效果以配对的下游 TEST 为主要依据。当前本机验证见 [验证记录](VERIFICATION.md)，正式指标待 A800 出结果。
