# 本机验证记录（2026-12-01）

正式服务器训练尚未执行。本文件记录实现检查和小规模测试，不能作为模型效果指标。

## 已验证

- 实际导入路径：`D:/pycharm2025/DHI/moment-main/moment-main/momentfm/models/moment.py`。
- 该模型文件 SHA256：`70510f443376c9e15bc41326cf7ed3374b1f9e43d9cda2ac448e6004c0943820`。
- 架构为 6 layers、8 heads、D512、FFN2048；参数总量与可训练参数量均为 **41,630,984**，随机初始化，gradient checkpointing 开启。
- 实验 QA 共 **20 项：19 项通过、1 项因沙箱环境跳过**。覆盖真实已提交缓存的 TRAIN/VAL 身份与组成、只读访问、pickle 独立重开、完整 epoch 乱序与尾批、精确样本游标、全局 RNG 隔离、微批次遮挡点加权、非有限 loss 停止更新、余弦学习率端点、实际 Main 模型来源与训练入口。
- 小模型与真实缓存读取器完成了两个完整 epoch；训练中途及 epoch 边界中断后，恢复的模型参数、优化器状态、CPU RNG 与连续训练一致。训练日志中的步数、样本数、验证记录正确，TensorBoard 事件回读无重复 loss 点。
- 在 epoch 验证结果已写日志、最佳模型保存失败的故障注入中，latest 仍保留此前安全断点；恢复能重算验证并补齐 artifacts 和曲线。
- 真实完整 Main Small 在 RTX 5080 上完成 **8 个 QA 窗口、micro batch=2、BF16** 的一次前向、反向、裁剪和 AdamW 更新。embedding、encoder 和 head 的权重均更新，loss/gradient 有限。这项测试不代表 A800 上 batch2048 的吞吐或训练效果。
- 独立代码审查发现并修正恢复时丢失 epoch/train loss 标量的问题；复核无其他阻断项。

QA 命令在构建工作区执行：

```powershell
& 'D:/Anaconda/envs/HH/python.exe' 'work/moment_main_paper/qa/verify_suite.py'
& 'D:/Anaconda/envs/HH/python.exe' 'work/moment_main_paper/qa/smoke_main.py'
```

机器可读结果见同目录 `verification/qa_report.json` 与 `verification/smoke_main_report.json`。QA 使用 TRAIN2810/VAL21 的**合成内容缓存**；正式生产缓存应由服务器 `check` 校验，不能混淆为真实模型结果。

## 尚待服务器反馈

- Linux DataLoader 的 spawn 多 worker：Windows 沙箱禁止 multiprocessing named pipe，因此本机跳过该项；已实测 workers=0 及 pickle 重开句柄。
- Linux Bash/tmux 执行：本机 Git Bash 在启动阶段因 Win32 error5 无法创建 signal pipe，未进入脚本解析；三个 Python 部署契约检查通过，不能替代服务器运行。
- 服务器 Python3.11、Torch2.4/Transformers4.33 训练环境与完整生产缓存检查。
- A800 上有效 batch2048、micro batch256 的正式两 epoch 训练、全量 VAL、实际 loss 与最终 checkpoint。

本机测试环境为 Python3.13.5、Torch2.11.0+cu128、Transformers5.4.0。TensorBoard QA 通过追加现有本地依赖路径运行；EventAccumulator 的旧版 NumPy dtype 别名兼容只加在 QA 进程中，没有进入训练代码。服务器依赖安装建议见 README。
