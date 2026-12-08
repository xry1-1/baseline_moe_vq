# 本机验证记录：2026-12-02

服务器正式训练尚未执行。以下是实现正确性检查，合成QA数据产生的loss不属于研究结果。

## 已验证

- **16项实验QA全部通过**，无失败或跳过：实际Main适配器4项、旧EMA数值/源码等价2项、数据与有限epoch2项、loss与刷新时机3项、训练恢复2项、部署契约3项。
- 原生模型来自 `D:/pycharm2025/DHI/moment-main/moment-main/momentfm/models/moment.py`，SHA256=`70510f443376c9e15bc41326cf7ed3374b1f9e43d9cda2ac448e6004c0943820`。适配器调用Main原生reconstruction，未复制Research的完整模型。
- 6个Transformer层、8头、D512、FFN2048；每层FFN接8专家/top2 MoE。全部可训练参数合计 **173,842,248**。中心、EMA mass、pending count/sum是buffers，未加入AdamW。
- 兼容文件5个逐字节相同；另外3个只修改import，除import外AST相同。前向值、indices、梯度、pending统计、连续三次optimizer+EMA刷新、待刷新状态保存恢复，与原EMA算法一致。来源清单见`compat/SOURCE.json`。
- 完整两个epoch的CPU集成测试：连续训练、中途step2中断恢复、epoch1结束后中断恢复，模型及全部EMA buffers、AdamW状态、Python/NumPy/CPU RNG逐tensor一致。epoch尾批与精确样本游标正确。
- EMA命中开关关闭时，未到5000步的pending命中完整保留，续跑一致；验证不会修改EMA、activation/memory counts或训练RNG。
- 六项loss的train/validation/epoch TensorBoard事件完整，恢复无重复点。CSV/JSONL回滚与TensorBoard purge同步。
- 独立审查发现零目标batch未提供gradient_norm的接口缺口；新增回归测试复现后补齐日志默认值，未修改旧算法。
- **真实完整Main+VQ+六层MoE模型**在RTX5080/Torch2.11 CUDA上完成一次BF16逻辑batch更新：8个QA窗口、micro2；embedding、encoder、head、VQ encoder/decoder、router均更新；全6项loss和梯度有限；优化器更新后才刷新码本，刷新前360次命中，2个码字更新，pending清空。

机器可读结果：`verification/qa_report.json`与`verification/smoke_main_report.json`。测试使用已提交的合成缓存TRAIN2810/VAL21；不能把这些数值当作生产数据训练结果。

## 验证命令与范围

构建工作区命令：

```powershell
& 'D:/Anaconda/envs/HH/python.exe' 'work/small_v2_ema_main/qa/verify_suite.py'
& 'D:/Anaconda/envs/HH/python.exe' 'work/small_v2_ema_main/qa/smoke_main.py'
```

本机Python3.13.5、Torch2.11.0+cu128、Transformers5.4.0。旧TensorBoard读取器的NumPy2别名兼容仅用于QA，没有进入训练代码。

尚未验证Linux Bash/tmux、多worker=5、服务器Python3.11/Torch2.4/Transformers4.33、A800上正式有效batch2048/micro256和完整生产TRAIN/VAL。此前Git Bash启动因Windows沙箱signal pipe权限被拒绝，因此部署契约测试不能替代Linux执行。

本次版本保留8专家/top2。`MOE_ANALYSIS.md`中的细分/共享候选是理论预算分析，没有运行或声称最优效果。
