# Small v2 验证记录 · 2026-11-22

本机使用 Python 3.13、torch 2.11.0+cu128 和 transformers 5.4.0。运行覆盖以下行为。

- 公式测试逐项对比重建、漂移和 OOD 分数及固定温度 soft-min，覆盖极值、空候选、冷启动和已刷新后的更新。
- 缓存夹具覆盖预测、插补、分类、异常，以及重采样的小时数计算。对照 Small v1 的样本身份、原始范围和固定 TRAIN/VAL。VAL 不给更新提供类别候选。
- 量化测试覆盖分表、类别配额、屏蔽 patch、跨块最近邻搜索、冻结验证、候选池 checkpoint 恢复和码本导出。
- 合成缓存两轮端到端训练在第 3 step 暂停，测试加速周期为 2，恢复在 step 4 正确刷新。直接运行和续跑逐张量一致，刷新边界均为 2 和 4。生产入口默认每 5000 step 刷新和每 1000 step 报告。
- RTX 5080 使用完整 Small 骨干和四类任务合成 batch，完成 BF16 前向、反向、AdamW 更新及码本刷新。该实验精度和损失用于检查代码能否执行。

A800 的生产缓存、microbatch 256、两轮正式训练时间和真实验证指标待实跑确认。测试集留待后续阶段。

在拥有 Small v1 依赖的 baseline checkout 中可运行本机验证。

```powershell
Set-Location -LiteralPath 'D:\pycharm2025\DHI\moment-research-main\baseline'
& 'D:/Anaconda/envs/HH/python.exe' -B -m unittest discover -s experiment/small/v2/tests -v
```
