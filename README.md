# baseline：MOMENT + 输入 VQ-VAE + 稀疏 MoE

这是整合后的研究项目。当前正式实验集中在 **`experiment/small/v1/`**，已包含预训练、下游任务头适配、TEST 评估、指标汇总、TensorBoard 日志转换及说明文档。

模型路径为：`patch embedding → VQ-VAE → MoE-T5 encoder → 任务头`。Small/v1 使用 6 层、512 维 encoder，默认 8 个专家、top-k=2、256×64 的 VQ 码本；实际模型参数量在训练启动时记录。

## 1. 从哪里开始读

| 顺序 | 文档 | 内容 |
| --- | --- | --- |
| 1 | [Small/v1 首页](experiment/small/v1/README.md) | 当前实验的入口、目录和默认设置 |
| 2 | [00 项目导航](experiment/small/v1/docs/00_项目导航.md) | 文件分工、两套模型目录的区别和阅读顺序 |
| 3 | [01 环境与预训练](experiment/small/v1/docs/01_环境与预训练.md) | 新服务器部署、一轮预训练、验证与 bank 构建 |
| 4 | [02 下游适配与 TEST](experiment/small/v1/docs/02_下游适配与TEST.md) | 下游任务、数据集排除、启动与指标 |
| 5 | [03 结果与续跑](experiment/small/v1/docs/03_结果与续跑.md) | 输出文件、失败状态、断点和收集 |
| 6 | [04 代码阅读](experiment/small/v1/docs/04_代码阅读.md) | 模型、缓存、checkpoint 和下游调用链 |
| 7 | [05 TensorBoard](experiment/small/v1/docs/05_TensorBoard.md) | 将已有 CSV 转为可持续更新的曲线 |

## 2. 目录职责

```text
baseline/
├── README.md                    本项目的中文导航
├── README_UPSTREAM.md           原 README 历史快照，含之前添加的增强说明
├── experiment/small/v1/          当前正式实验：源码快照、入口、文档和结果
├── moment/                      早期通用研究代码及兼容入口
├── scripts/、configs/           早期通用脚本和配置
├── docs/                        历史改动与通用训练说明
├── tests/、reproduce/、notebooks/ 原项目测试、复现脚本与笔记
└── LICENSE、NOTICE              许可证与说明
```

**本次实验实际导入的是 `experiment/small/v1/source/moment/`。** 根目录的 `moment/` 用于保留通用研究入口；修改它不会自动改变 Small/v1。正式实验的源码、配置和共享数据身份绑定在 checkpoint 中，继续评估已完成的模型时应保留对应快照。

## 3. 当前实验的统一入口

在已配置的 A800 环境中：

```bash
export WORK=/hy-tmp/awei_moment_small_20261012
export PY="$WORK/envs/moment/bin/python"
export V1_ROOT="$WORK/baseline/experiment/small/v1"

bash "$V1_ROOT/scripts/run_experiment.sh" help
```

| 阶段 | 命令最后一项 | 作用 |
| --- | --- | --- |
| 数据检查 | `inspect` | 检查固定 TRAIN/VAL 与 Small 配置 |
| 预训练 | `pretrain` | 完整 TRAIN 一轮，再验证、构建 bank 并保存结果 |
| 预训练恢复 | `resume` | 从最近保存的预训练 checkpoint 继续 |
| 下游规划 | `plan` | 校验最终 checkpoint，列出任务与排除项 |
| 下游完整流程 | `downstream` | 任务头适配、完整 TEST、指标汇总 |
| 仅下游测试 | `test-only` | 复用已拟合任务头评估 TEST |
| 指标收集 | `collect` | 校验并重新导出已完成的指标 |

下游沿用此前 Base 的**冻结骨干协议**：预测/插补/异常检测使用任务头 linear-probe，分类使用冻结特征加 TRAIN-only RBF SVM。它不表示全部骨干参数端到端微调。`FaceDetection` 与 `InsectWingBeat` 在下游训练和 TEST 中硬排除。

## 4. 结果保存位置

```text
experiment/small/v1/
├── logs/                                  预训练、下游和可视化服务日志
└── runs/vq-vae-small-v1-epoch1-01/
    ├── loss.csv、metrics.jsonl              逐步预训练记录与 step 耗时
    ├── checkpoint_final.pt                 训练完成后生成的模型与状态
    ├── codebook_memory.pt                  码本和 TRAIN-only memory bank
    └── downstream-01/results/
        ├── metrics.csv                     各任务 TEST 指标
        ├── coverage.csv                    完成、跳过、缺失、失败等状态
        ├── summary.json
        └── summary.txt
```

共享数据和 Python 环境通过已有路径引用。完整项目压缩包保存代码、配置和说明；正式服务器生成的权重、数据与指标应另外备份。已有服务器工程按文档增量同步工具和文档，保留 `runs/`、配置与训练源码快照。

## 5. 历史内容与验证记录

- [历史 README](README_UPSTREAM.md) 保留原项目介绍和之前的通用增强入口，不作为 Small/v1 当前操作手册。
- [预训练验证记录](experiment/small/v1/verification/checks.json) 和 [下游验证记录](experiment/small/v1/downstream/verification/checks.json) 记录软件检查范围。
- 整合过程保留原预训练和下游 Python 实现；本地软件验证不能代替服务器上的完整科学评估。实际成绩以对应 checkpoint 的 TEST 输出为准。
