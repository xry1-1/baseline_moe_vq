# Verification — 2026-12-04

## 已验证

- 16项针对性单测通过：best/full checkpoint格式、两epoch完成校验、VAL最佳选择可来自epoch1、缓存及环境不一致拒绝、输出不能进入源码目录、9组21项计划、原生Main构造、配置不可变和launcher保护。
- 真实Main Small：41,630,984参数，模型文件SHA256 `70510f443376c9e15bc41326cf7ed3374b1f9e43d9cda2ac448e6004c0943820`。本机CUDA合成窗口验证重建、embedding与预测接口；预测head更新、骨干冻结且无梯度。
- 已提交synthetic cache上端到端运行ETTh1 horizon96、GunPoint完整TRAIN-only SVM、135 anomaly zero-shot及LP，共4项；artifact独立覆盖校验和collector通过，保存19行指标；再次运行4项均复用完成产物。
- 上述端到端QA使用随机权重及明确标注QA的完成记录；仅在QA进程内将下游head训练缩为1epoch。正式入口仍为预测5epoch、异常LP10epoch。这些QA数值不能作为本研究的效果结果。
- 固定异常指标文件已按LF保存并实际校验SHA256 `1c50c56c19944aead21fdddef67f9bff68fad3728310a7d38f9368224a66673c`。
- 独立代码审查完成；补充了tee错误处理和源码目录输出保护，并运行回归检查。

本机环境：Windows、Python3.13、PyTorch2.11.0+cu128、Transformers5.4.0、NumPy2.3.1、RTX5080。QA日志、完整报告留在交付工作区 `work/moment_small_selected_test/qa`，不携带到服务器正式结果目录。

## 增量范围

所有新增文件位于 `experiments/moment_small/evaluation/`，包括Main checkpoint/model适配器、选定测试计划与入口、tmux启动器、既有下游协议依赖、固定官方异常指标文件和说明文档。发布包不含模型副本、权重、数据、训练入口、环境和QA输出。

vendor继承之前选定测试的实现。相对旧版的行为扩展仅为任务/特征/head拟合进度日志；collector移除历史QA写死的“未执行实验”说明，保留真实artifact和覆盖校验。正式数据划分、head优化、VAL选择、SVM、预测与异常评分不变。`PROVENANCE.json`记录复用文件的源hash和修改状态。

## 尚未验证

本交付尚未执行服务器上的真实21项下游测试；正式性能须以服务器输出为准。本机未执行Linux Bash/tmux；用户部署命令包含`bash -n`与真实checkpoint预检查，成功后才启动tmux。不会根据TEST选择checkpoint。
