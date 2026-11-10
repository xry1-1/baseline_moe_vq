# 02 下游适配与 TEST

## 1. 评估协议

下游已融合在本项目 [downstream](../downstream/README.md)，无需额外安装旧 Base 项目。

| 类别 | 训练或适配 | 主要TEST指标 |
| --- | --- | --- |
| 分类 | 冻结VQ/MoE特征；在官方TRAIN内CV选择RBF SVM的C | accuracy |
| 长期预测 | 冻结骨干，训练预测头，VAL选择 | MSE、MAE |
| 短期预测 | 按原M4来源与M3迁移协议训练预测头 | sMAPE及已记录的误差统计 |
| 插补 | 既定zero-shot与linear-probe对照 | 隐藏有效位置MSE、MAE |
| 异常检测 | 既定重建头zero-shot与linear-probe对照 | adjusted-best-F1、range/VUS AUC等可定义指标 |

这套协议是任务头适配与冻结特征评估，不是全部encoder参数的端到端微调。各头沿用原协议的5或10个epoch。异常指标保留原参考实现中使用TEST标签的oracle阈值/窗口定义，应按该协议报告。

**FaceDetection 和 InsectWingBeat 在本阶段的特征提取、训练和TEST中均硬排除**，也识别缓存拼写 `InsectWingbeat`、大小写及目录前缀。排除项记入计划和coverage，不产生伪造的零分。

## 2. 检查完成的模型

新终端中先重新设置：

```bash
export WORK=/hy-tmp/awei_moment_small_20261012
export PY="$WORK/envs/moment/bin/python"
export V1_ROOT="$WORK/baseline/experiment/small/v1"
export PRETRAIN_RUN_NAME=vq-vae-small-v1-epoch1-01
export DOWNSTREAM_NAME=downstream-01
export CUDA_VISIBLE_DEVICES=0

bash "$V1_ROOT/scripts/run_experiment.sh" plan
```

入口自动读取共享缓存路径，默认checkpoint为 `$V1_ROOT/runs/$PRETRAIN_RUN_NAME/checkpoint_final.pt`。`plan` 校验完成状态、预训练源码、配置、运行库和缓存身份，并列出实际可运行、排除及缺失的任务。

## 3. 执行完整流程

确认所选GPU和磁盘可用于此次任务后执行：

```bash
set -o pipefail
bash "$V1_ROOT/scripts/run_experiment.sh" downstream \
  2>&1 | tee -a "$V1_ROOT/logs/$DOWNSTREAM_NAME.console.log"
```

原协议使用5个按数据集分组的外层进程，每个数据集内部任务串行，关闭内层额外worker。依赖M4来源头的M3任务等待来源fit验证完成。已验证的fit/TEST会复用，完整结束后自动收集指标。

## 4. 直接Python入口与额外选项

统一入口原样转发额外参数，例如显式选择checkpoint和输出名：

```bash
bash "$V1_ROOT/scripts/run_experiment.sh" downstream \
  --checkpoint "$V1_ROOT/runs/$PRETRAIN_RUN_NAME/checkpoint_final.pt" \
  --output-name downstream-02 --device cuda:0
```

底层入口保持原样，便于定位调用：

```bash
export CACHE="$(cat "$WORK/base_a800_cache_path.txt")"
"$PY" -B -u "$V1_ROOT/downstream/run_downstream.py" all \
  --cache "$CACHE" \
  --checkpoint "$V1_ROOT/runs/$PRETRAIN_RUN_NAME/checkpoint_final.pt" \
  --output-name "$DOWNSTREAM_NAME" --device cuda:0
```

## 5. 保存内容

结果位于 `runs/<预训练运行名>/<下游目录名>/results/`，包含 `metrics.csv`、`coverage.csv`、`summary.json` 和 `summary.txt`。任务头、预测和可验证提交保存在相邻 `jobs/`，进程日志在 `downstream-state/`。解释和恢复方式见 [03 结果与续跑](03_结果与续跑.md)。
