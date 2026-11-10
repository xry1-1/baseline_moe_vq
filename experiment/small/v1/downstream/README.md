# Small/v1 下游任务

本模块已融合进完整 baseline，读取 `../runs/<预训练运行名>/checkpoint_final.pt`，输出同一预训练运行目录下的 `downstream-01/`。

先读 [下游操作说明](../docs/02_下游适配与TEST.md)，再读 [结果与续跑](../docs/03_结果与续跑.md)。统一入口为 `../scripts/run_experiment.sh`；直接 Python 入口继续可用：

```bash
"$PY" -B "$V1_ROOT/downstream/run_downstream.py" all \
  --cache "$CACHE" \
  --checkpoint "$V1_ROOT/runs/vq-vae-small-v1-epoch1-01/checkpoint_final.pt" \
  --output-name downstream-01 --device cuda:0
```

| 文件 | 作用 |
| --- | --- |
| `run_downstream.py` | 规划、执行、仅测试与收集；硬排除两个指定数据集 |
| `checkpoint_adapter.py` | 校验最终 VQ checkpoint、缓存、配置、源码和运行库身份 |
| `model_adapter.py` | 用原增强模型提供完整 patch 特征和预测接口；保留 VQ/MoE |
| `vendor/moment_base/downstream/` | 复用的分类、预测、插补、异常检测与结果验证协议 |
| `tests/` | 实际 tiny 预训练 checkpoint 到 TEST/CSV 的软件联通测试 |
| `verification/` | 对应验证记录；正式成绩由服务器运行生成 |

协议是冻结骨干的 linear-probe / TRAIN-only SVM，包含既定 zero-shot 对照。FaceDetection 与 InsectWingBeat 在特征提取、适配和 TEST 前排除，兼容大小写和目录前缀。

`vendor` 保留 Base 协议来源，因此其中的历史文案可能写 paper-base；此次实际模型由上面的两个 adapter 构建和加载，结果绑定的是增强 Small checkpoint 的真实配置与权重哈希。不要用历史 paper-base 描述替代本实验模型规格。
