# Small / v1：一轮预训练与下游 TEST

本目录是本次 MoE + 输入 VQ-VAE 实验的工作单元。预训练、下游代码、工具、说明和运行结果统一组织在这里。下游入口已内置，完整项目无需再单独拼接补充包。

## 阅读顺序

1. [00 项目导航](docs/00_项目导航.md)：先了解目录职责与流程。
2. [01 环境与预训练](docs/01_环境与预训练.md)：配置、上传、一轮训练和检查点。
3. [02 下游适配与 TEST](docs/02_下游适配与TEST.md)：任务头、分类 SVM、排除项与指标。
4. [03 结果与续跑](docs/03_结果与续跑.md)：查找文件、解释状态和恢复运行。
5. [04 代码阅读](docs/04_代码阅读.md)：从入口沿调用链阅读。
6. [05 TensorBoard](docs/05_TensorBoard.md)：观察已有 loss 和 step 耗时。

## 目录

```text
v1/
├── scripts/run_experiment.sh     统一阶段入口；原入口也继续可用
├── run.sh、train.py              预训练入口与完整一轮流程
├── engine.py、shared.py          损失、梯度累积、只读缓存适配
├── configs/model_small.json      6层/512维/FFN2048的Small配置
├── source/moment/                本次实际导入的冻结模型源码
├── cache_reader/moment_base/     原预训练缓存读取器快照
├── downstream/                  已融合的下游适配、TEST与收集
│   ├── run_downstream.py         plan / all / test-only / collect
│   ├── checkpoint_adapter.py     严格读取本次最终checkpoint
│   ├── model_adapter.py          保留VQ/MoE的特征与预测接口
│   ├── vendor/moment_base/       固定版本的下游协议实现
│   └── tests/、verification/     下游测试与记录
├── tools/tensorboard/            CSV到TensorBoard的独立工具
├── docs/                        按00—05编号的说明
├── data/                        共享缓存引用与运行时身份记录
├── environment/                 已配置环境的版本参考
├── tests/、verification/         预训练测试、历史与整合记录
├── logs/                        控制台日志
└── runs/                        预训练权重、码本、下游任务与指标
```

## 常用操作

```bash
export WORK=/hy-tmp/awei_moment_small_20261012
export PY="$WORK/envs/moment/bin/python"
export V1_ROOT="$WORK/baseline/experiment/small/v1"

# 已完成预训练：先检查任务，再执行下游全流程
bash "$V1_ROOT/scripts/run_experiment.sh" plan
bash "$V1_ROOT/scripts/run_experiment.sh" downstream
```

预训练默认完整 TRAIN 一轮，effective batch 2048、microbatch 256、BF16、8 专家/top-k2、VQ256×64。loss 按 100、200、…、1000、2000、… step 打印，CSV每步记录 `seconds`。一轮更新结束后还会运行 VAL 和无梯度 TRAIN-only bank 构建，最后以 `event=complete` 为完成标志。

下游默认冻结骨干、只训练任务头；分类采用冻结特征加 TRAIN-only SVM。FaceDetection 和 InsectWingBeat（包含缓存拼写 InsectWingbeat）在下游阶段排除。主要结果位于 `runs/<预训练运行名>/downstream-01/results/`。

预训练模型/配置/数据/运行库版本受 checkpoint 身份校验保护。此次整合只新增嵌套工具、下游和文档，保留原训练实现及其源码身份。
