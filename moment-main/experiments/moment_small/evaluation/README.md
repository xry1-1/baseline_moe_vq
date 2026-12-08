# Main Small：此前选定的九组数据集测试

本增量仅增加 `experiments/moment_small/evaluation/`，不覆盖模型、训练入口、已有记录或 checkpoint。直接使用所在 Main 工程的 `momentfm` 和本次两个 epoch 训练所得权重；不下载 Hub 权重，也不使用 Research 版或 VQ 模型。

| 任务 | 数据集 | 协议 / 主要指标 |
|---|---|---|
| 长期预测 | ETTh1、ETTm1、Weather | 每组96/192/336/720；冻结骨干，TRAIN拟合预测head，VAL选head；TEST MSE、MAE |
| 分类 | PenDigits、GunPoint、ArticularyWordRecognition | 冻结模型特征，每通道完整patch均值后拼接；TRAIN-only RBF SVM CV；TEST accuracy |
| 异常检测 | 135 InternalBleeding16、027 DISTORTEDInternalBleeding16、034 DISTORTEDInternalBleeding6 | 每组zero-shot及linear-probe；AdjBestF1、Range AUROC/AUPRC、VUS AUROC/AUPRC，以及重建MSE/MAE |

共21项主任务。Plain MOMENT没有码本，本包不执行纯码本SVM。预测继续沿用此前的全通道测试协议，不宣称与论文单通道协议完全相同。

日志逐项打印开始、结束及复用状态；神经head拟合每1000步和每轮尾部打印loss、步数、进度、LR及耗时，并打印每轮VAL；分类每1000条序列打印特征提取进度。

## 权重与验证选择

默认 `checkpoints/small-paper-seed13/checkpoint_best.pt`。它是在预训练每个epoch结束时，按全量VAL遮挡点重建MSE选出的权重，可能来自epoch1或epoch2。本入口要求同一run已完成两epoch，并验证 `completion.json`、`validation.jsonl`、`training_binding.json`、cache身份、模型和训练源码SHA以及Torch/NumPy/Transformers版本。best是精简模型文件，无optimizer/state；本适配器专门处理这一格式。

预测head训练5epochs，Adam、batch16、FP32、LR1e-4→1e-5；异常LP仅训练原有重建head10epochs、LR5e-5→1e-5。两者每轮VAL后选择最低MSE的head；骨干始终冻结且eval。分类C在完整官方TRAIN中进行最多5折分层CV；不使用TEST选C。zero-shot不拟合。任务batch16与预训练有效batch2048用途不同。

共用既有缓存的下游TRAIN/VAL/TEST视图与TRAIN scaler，不重新初始化或划分缓存。代码沿用此前测试的cache reader、拟合、指标及collector。官方异常指标文件固定SHA256 `1c50c56c19944aead21fdddef67f9bff68fad3728310a7d38f9368224a66673c`。其best-F1阈值、VUS窗口涉及TEST标签，这是沿用的原指标约定，不用于选择预训练checkpoint或下游head。原指标入口不计算Keogh，仍保存null和原因。

## 部署与启动

上传 `moment_small_main_selected_test_20261204.zip` 到服务器 `/hy-tmp/`，执行：

```bash
bash <<'BASH'
set -euo pipefail
WORK=/hy-tmp/awei_moment_small_20261012
MAIN="$WORK/moment-main"
if [ ! -f "$MAIN/momentfm/models/moment.py" ] && [ -f "$MAIN/moment-main/momentfm/models/moment.py" ]; then
  MAIN="$MAIN/moment-main"
fi
test -f "$MAIN/momentfm/models/moment.py"
EXP="$MAIN/experiments/moment_small"
test -f "$EXP/records/small-paper-seed13/completion.json"
unzip -oq /hy-tmp/moment_small_main_selected_test_20261204.zip -d "$MAIN"
bash -n "$EXP/evaluation/run.sh"
bash -n "$EXP/evaluation/start_tmux.sh"
bash "$EXP/evaluation/start_tmux.sh"
BASH
```

使用训练环境 `$EXP/.venv/bin/python`，不会执行pip或更改CUDA/PyTorch。若训练时使用其他Python，需保持相同Torch/NumPy/Transformers并传 `PYTHON_BIN=/完整路径/python bash .../start_tmux.sh`。预检查先验证依赖、九组数据、权重和来源，通过后创建 `moment-small-main-test` tmux，`CUDA_VISIBLE_DEVICES=0`、device=cuda:0。一个会话按数据集顺序执行，避免同一卡同时创建21个模型。对正常完成的预训练无需再训练。

## 结果与恢复

所有产物位于：

```text
experiments/moment_small/
  evaluation/                                      # 新入口、适配器、只读依赖、固定异常指标
  evaluation-results/small-paper-seed13/selected-best-01/
    eval.status                                    # running / complete / failed
    console.log                                    # dataset/job进度、失败原因
    source-binding.json, plan.json, context.json
    jobs/<job_id>/fit.json, test.json               # 任务指标、预测、head、验证及校验信息
    downstream-state/<invocation>/                 # 本轮每组执行结果
    results/metrics.csv                            # 逐任务/逐指标长表
    results/coverage.csv                           # 21项任务完成及覆盖状态
    results/summary.json, summary.txt
```

每个数据集完成后更新一次汇总。某组失败时继续处理其他组，汇总保留缺失/拒绝状态，最终返回非零且`eval.status`标记failed；只有21项均通过独立覆盖和artifact检查才标记complete。

查看：

```bash
WORK=/hy-tmp/awei_moment_small_20261012
MAIN="$WORK/moment-main"
[ -f "$MAIN/momentfm/models/moment.py" ] || MAIN="$MAIN/moment-main"
EXP="$MAIN/experiments/moment_small"
OUT="$EXP/evaluation-results/small-paper-seed13/selected-best-01"
tail -F "$OUT/console.log"
# Ctrl+C仅停止查看；训练/测试tmux继续运行。
cat "$OUT/eval.status"
cat "$OUT/results/summary.txt"
head -n 10 "$OUT/results/metrics.csv"
```

tmux退出后可重新执行 `bash "$EXP/evaluation/start_tmux.sh"`。校验通过的已提交任务直接复用，神经head拟合从最近完整进度恢复，未提交TEST从头计算；不得改run名、权重、源码、环境或输出路径后复用旧结果。只重新收集已有指标：`bash "$EXP/evaluation/run.sh" collect`。

需固定epoch2而非VAL最佳时，可设置 `CHECKPOINT="$EXP/checkpoints/small-paper-seed13/checkpoint_epoch2.pt" EVAL_OUTPUT="$EXP/evaluation-results/small-paper-seed13/selected-epoch2-01" bash "$EXP/evaluation/start_tmux.sh"`。不要从TEST指标中反选checkpoint。默认方案已满足先前约定，无须改参数。

部署前尚未收到服务器执行结果；本机QA与真实服务器指标分开记录在 `VERIFICATION.md`。
