# Base v1 验证记录 · 2026-11-21

| 验证项 | 本机结果 |
|---|---|
| 完整 Base BF16 前向、反向及 AdamW 更新 | RTX 5080，microbatch 16，732,685,000 个参数，CUDA 峰值分配 11,037,465,600 B（约 10.3 GiB）；重建、VQ、MoE 分项均为有限值 |
| 两轮训练、验证及续跑 | 合成时序写入真实缓存格式。两轮顺序身份不同，在第二轮暂停并恢复后，模型逐张量及 loss 数值与连续运行一致 |
| 码本统计 | 最终活跃码字计数之和等于固定 TRAIN 视图中完整有效 patch 数 |
| 下游 FIT、TEST、收集 | 合成分类数据，从两轮 checkpoint 开始，训练冻结骨干的 SVM、提交 TEST、复用已有产物并生成 metrics/coverage。检查两项用户排除、拒绝未完成绑定 |
| 正式启动器缓存检查 | 检查程序接受原生 Base 的缓存身份，拒绝不一致的缓存身份 |
| A800 生产实验 | 待运行预检、完整缓存预训练、下游 TEST。暂未获得增强 Base 的实际研究指标 |

本机 Python 3.13、torch 2.11.0+cu128、transformers 5.4.0、numpy 2.3.1。合成数据的 loss 与分类分数仅用于检查运行。

本机可在完整 baseline checkout 中复查。以 PowerShell 运行以下命令。

```powershell
$baseV1 = 'D:/pycharm2025/DHI/moment-research-main/baseline/experiment/base/v1'
$momentPython = 'D:/Anaconda/envs/HH/python.exe'
& $momentPython -B -m unittest discover -s "$baseV1/tests" -v
& $momentPython -B -m unittest discover -s "$baseV1/downstream/tests" -v
& $momentPython -B "$baseV1/train.py" --preflight --micro-batch 16 --device cuda:0 --precision bfloat16
```
