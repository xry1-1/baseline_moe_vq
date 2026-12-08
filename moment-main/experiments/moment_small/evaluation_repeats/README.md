# Main Small：同一预训练checkpoint的五次下游评估

复用已完成的 `selected-best-01`（seed13），新增seed14/15/16/17，各自在一个tmux中执行原先选定的9组数据集、21项任务。四个进程都用同一张GPU0。衡量的是固定预训练模型下的下游head训练随机性，不是五次重新预训练的波动，也不预先保证结果一定稳定。

独立入口在 `experiments/moment_small/evaluation_repeats/`；原 `evaluation/`、训练代码、权重和第一次结果不修改。预训练run默认 `small-paper-seed13`，权重固定为原第一次测试对应的 `checkpoint_best.pt`。启动前校验第一次21项结果、CSV/Summary校验值及当前checkpoint SHA一致。

## 协议

| 任务 | 数据集 | 保持的评估协议 |
|---|---|---|
| 长期预测 | ETTh1、ETTm1、Weather | 96/192/336/720，全通道；冻结骨干，只训练新预测head5epochs；VAL MSE选head |
| 分类 | PenDigits、GunPoint、ArticularyWordRecognition | 冻结特征+RBF SVM，完整TRAIN内确定性分层CV选C；TEST Accuracy |
| 异常检测 | KDD21 135、027、034 | zero-shot预训练重建head；LP只训练原有重建head10epochs，VAL MSE选head |

变化的随机量：预测head初始化、head训练dropout、TRAIN窗口乱序。异常LP从相同预训练重建head开始，其dropout与乱序用新seed。固定的数据视图、验证规则、归一化、任务超参和异常指标均保持不变；MaskedDataset的数据身份仍使用原data seed13，避免仅因head seed变化而改变VAL/TEST视图。

分类仍然用 `StratifiedKFold(shuffle=False)`，不为制造方差而改变CV协议；zero-shot也没有训练。两者通常会重复得到相同结果，标准差为0不代表多次独立预训练的稳定性。六个未计算的Keogh值保持空白，不填0。

## 启动

把 `moment_small_main_repeat4_20261206.zip` 上传至 `/hy-tmp/`，在服务器执行：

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
unzip -oq /hy-tmp/moment_small_main_repeat4_20261206.zip -d "$MAIN"
bash -n "$EXP/evaluation_repeats/run.sh"
bash -n "$EXP/evaluation_repeats/start_tmux.sh"
bash "$EXP/evaluation_repeats/start_tmux.sh"
BASH
```

使用原训练环境 `$EXP/.venv/bin/python`，不安装/升级依赖。启动器依次预检查四组，检查四组总磁盘估算，然后创建四个tmux：

```text
small-main-test-s14
small-main-test-s15
small-main-test-s16
small-main-test-s17
```

每个会话内部按原数据集顺序执行21项任务。神经head保持每1000步、尾步打印loss、步数和耗时，每个epoch打印VAL；分类打印特征提取进度。

## 结果

统一根目录：

```text
experiments/moment_small/evaluation-results/small-paper-seed13/
  selected-best-01/                    # 原seed13，只读复用
  selected-best-repeat-seed14-01/      # 每组console.log、eval.status、jobs、results
  selected-best-repeat-seed15-01/
  selected-best-repeat-seed16-01/
  selected-best-repeat-seed17-01/
  selected-best-five-runs-01/results/
    runs.csv                          # 五组完成状态与错误原因
    metrics_all_runs.csv              # 完成后375条原始指标，含seed及来源目录
    metrics_stats.csv                 # 75组指标，n、mean、样本SD、median、min、max
    summary.json
    summary.txt
```

每个进程结束会自动刷新汇总；锁保证四组同时结束时最后一次刷新也包含所有已完成结果。只有五组均完成且checkpoint、缓存、任务、覆盖、单位、配置一致才写五次均值/标准差。未齐时统计值为空、状态partial；校验失败为invalid并记录原因。样本标准差 `ddof=1`，保留逐数据集、horizon、模式和metric，不混算不同任务。

查看单次进度：

```bash
WORK=/hy-tmp/awei_moment_small_20261012
MAIN="$WORK/moment-main"
[ -f "$MAIN/momentfm/models/moment.py" ] || MAIN="$MAIN/moment-main"
EXP="$MAIN/experiments/moment_small"
BASE="$EXP/evaluation-results/small-paper-seed13"
tail -F "$BASE/selected-best-repeat-seed14-01/console.log"
# Ctrl+C仅停止查看；tmux继续。
```

查看/重建汇总：

```bash
bash "$EXP/evaluation_repeats/run.sh" collect
cat "$BASE/selected-best-five-runs-01/results/summary.txt"
cat "$BASE/selected-best-five-runs-01/results/runs.csv"
```

中断后在旧tmux已退出时，单独恢复对应seed，例如：

```bash
tmux new-session -d -s small-main-test-s14 \
  env CUDA_VISIBLE_DEVICES=0 EVAL_SEED=14 \
  bash "$EXP/evaluation_repeats/run.sh" all
```

相同seed、checkpoint和源码下，已提交任务复用；head从最近完整进度恢复；未提交TEST重算。重新运行启动器会跳过仍存在的tmux，已完成的重复也只复用，不重新拟合。

正式服务器四次运行及五次统计结果，须以用户执行后的日志为准。`VERIFICATION.md`只记录本机接口QA。
