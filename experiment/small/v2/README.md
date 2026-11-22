# MOMENT Small v2 · ReCast 任务码本

以 Small v1 为基线，从随机初始化完成两轮预训练。复用同一仓库中 `../v1` 的 6 层 512 维骨干、VQ 投影、MoE、数据缓存和掩码重建训练协议。保持 512 点输入、8 点 patch、相同固定 TRAIN/VAL 划分和训练窗口。此阶段在模型训练、VAL 和最终 TRAIN 码本统计完成时结束。

## 码本

| 任务 | 码本与 K |
|---|---|
| 预测 | 每个数据集有独立预测码本，每个窗口按覆盖小时数向上取整，检索该表前 K 个码字 |
| 插补 | 与预测使用相同的小时数口径，码本独立 |
| 分类 | 每数据集一个码本，K 为固定预训练 TRAIN 中实际出现的类别数，类别号不跨数据集共享 |
| 异常检测 | 两个码字分别对应正常和异常。完整有效 patch 包含任一异常点即记为异常候选 |

长预测 CSV 的日期没有写入旧缓存。已核实的规则采样序列使用数据源的标称采样间隔，例如原始 512 点的 ETTh 为 K=512，ETTm 为 K=128，Weather 为 K=86。对旧缓存重采样成 512 点的定频序列，按其原始来源区间的点数计算覆盖时长。同一任务、同一数据集的不同长度共享一张表，容量为其中最大的 K。没有可确认的小时级采样间隔、或者源频率比小时更粗时，使用独立的 K=256 码本并记录原因。现场 `inspect` 会列出码本注册表、总码字数及最大表。

预测和插补沿用原有预训练窗口。长预测样本按原始起点奇偶分配到预测或插补码本，TSF 以稳定的样本标识散列分配。同一轮窗口总数保持原样，模型仍以掩码重建训练。标签仅参与 TRAIN 中候选码字的分配。前向在任务对应码本中进行最近邻查找，VAL 只读取冻结码本。TRAIN 缺异常正例时，异常码字保持上次状态，刷新统计用于检查覆盖。

## ReCast 更新

- 自第 5000 次成功优化器更新开始，每累计 5000 step 刷新一次，计数跨 epoch。每批完整可见 patch 的 64 维 latent 用于对应码本的均匀限额采样，默认每表最多 2048 个，分类和异常为类别预留配额。候选缓冲和 RNG 一并保存，续跑沿用刷新位置。
- 预测/插补以最多四轮 Lloyd 聚类产生候选码字，长码本逐步扩展参与刷新的范围。分类/异常按类计算候选均值。未覆盖的码字保留当前值。
- 评分实现 ReCast §3.4 的重建质量、历史漂移、OOD 能量与固定温度 soft-min（公式 10–13、15）。公式 14 若严格求解 KL 半径约束，还需优化其对偶温度。本版使用论文式 15 的固定温度 `γ=0.1`。
- 第一次有数据时用候选中心初始化该码字。后续更新向候选中心移动，步长为归一化 soft-min 除以该码字的有效刷新次数。归一化对原式 15 加上 `γ log(3)`，将等分数时的结果校准为原分数。这里将式 16 的可靠性用于移动步长，以避免直接缩放 64 维 latent 向量。码字由周期刷新写入，VQ 投影与骨干仍用 AdamW，原重建、VQ、MoE 损失系数保留。

## A800 运行

增量包解压到已有 baseline。先检查共享缓存、数据量和实际码本大小。

```bash
unzip -n /hy-tmp/vq_small_v2_recast_20261122.zip -d /hy-tmp/awei_moment_small_20261012/baseline
BASELINE=/hy-tmp/awei_moment_small_20261012/baseline
bash "$BASELINE/experiment/small/v2/run.sh" inspect
```

看到 `SMALL_V2_INSPECT_OK` 后启动。沿用 effective batch 2048、microbatch 256、seed 13、BF16。第 1 轮余弦学习率从 `1e-4` 到 `1e-5`，第 2 轮沿用 `1e-5`。

```bash
bash /hy-tmp/awei_moment_small_20261012/baseline/experiment/small/v2/run.sh train
```

正式训练每 1000 个有效 step 打印 loss、累计进度和该步时间，每个有效 step 写 CSV。终端中断后以同一运行名和参数恢复。可在启动或恢复命令后加 `--stop-after-updates` 和累计 step 来安排存档暂停。

```bash
bash /hy-tmp/awei_moment_small_20261012/baseline/experiment/small/v2/run.sh resume
```

## 保存结果

默认目录为 `runs/vq-small-v2-01/`。

| 文件 | 内容 |
|---|---|
| `loss.csv`、`metrics.jsonl` | 累计 step、总损失与重建/VQ/MoE 分项、学习率、耗时和阶段事件 |
| `codebook_registry.json` | 数据集、任务、K、频率来源和类别映射 |
| `codebook_updates.json` | 已提交刷新各表的候选采样量、更新码字数和累计 step |
| `validation_epoch1.json`、`validation_epoch2.json` | 每轮固定 VAL 结果 |
| `checkpoint_latest.pt`、`checkpoint_final.pt` | 可续跑状态和训练完成权重 |
| `codebook_memory.pt` | 最终权重在固定 TRAIN 上无随机遮挡的分码本活跃统计 |

控制台输出 `event=complete` 表示两轮训练、VAL 和最终统计已结束。异常中断后，以恢复时校对的 `loss.csv` 和由 checkpoint 恢复的 `codebook_updates.json` 为准。实际验证见 [VERIFICATION.md](VERIFICATION.md)。
