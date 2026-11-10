# VQ-small 推理阶段 JitRL 选码实验

本模块只放在 `baseline/experiment/small/v1/infer/`。训练代码、已训练模型、现有码本向量、MoE 路由和已完成的下游结果均不改动。它读取 `downstream-01` 已提交并校验通过的 FIT（预测头、重建头或 SVM），重新执行独立 TEST，不训练任何参数，也不复用旧 TEST 嵌入。

## 方法与实验边界

- 参考 JitRL 的 `原始 logits + β × 检索优势`，把强化学习动作改为选择固定码本中的码字。状态是当前实际可见输入的冻结 VQ latent，外部 memory 存 `(state, code_id, proxy_reward)`。
- 参考 logits 为 FP32 的负平方距离除以温度。检索近邻得到动作奖励均值 Q 和状态奖励均值 V，优势 `Q−V` 按当前状态最大绝对值归一化。每次从原始 logits 出发，最终确定性 argmax 选码。
- 没有记忆、支持不足、相似度不足、β=0 或触发约束时回退。默认每个通道每个窗口至多更改 5% 可见完整 patch，KL≤0.02，码字距离比例≤1.5。
- 先完成当前整个 case / 预测起点的所有通道预测，再从第一个通道块中最多 1 个通道采样代理任务。额外隐藏可见完整 patch 的 12.5%，用独立且匹配预训练 checkpoint 的冻结重建模型比较至多 4 个码字。归一化重建误差改善作为单步 bandit 奖励，仅影响后续 case。
- 人工遮挡的输入有独立 RevIN 坐标，经验的 state 始终保存主预测输入的 canonical latent。反馈是增强任务的代理奖励，不是论文环境回报，也不保证改善真实任务指标。
- TEST 标签、预测未来值及插补隐藏真值只进入独立指标计算器。输入在进入 RevIN 前清除所有不可见值。memory 按任务、数据集、horizon、mask、模式独立冷启动，冷启动样本也计入指标。
- 分类沿用原 SVC，记录 `decision_function` margins 和类别顺序。它不是神经分类 logits 或校准概率。自适应特征相对原特征漂移超过 5% 时使用原特征结果。
- 异常检测默认只记录与评估原选码，不更新记忆。本版没有开启异常自适应的开关；异常适配需要另立实验，以免将异常重建得更好而损害检测。

## 文件

| 文件 | 职责 |
|---|---|
| `run.py` | plan / run / collect，按 case 顺序预测，汇总 CSV |
| `task_adapter.py` | 只读验证原 checkpoint、共享缓存和 FIT，适配五类任务 |
| `vq_runtime.py` | 临时替换单个 VQ 实例的 forward，退出时恢复 |
| `vq_policy.py` | 固定参考 logits、检索优势、概率及约束 |
| `experience.py` | 有界推理 memory bank 和恢复状态 |
| `proxy_reward.py` | 独立冻结重建模型、无标签代理奖励 |
| `recorder.py` | 数组日志、哈希校验、原子提交和恢复 |
| `configs/jitrl_v1.json` | 固定默认实验配置 |
| `tests/` | 软件测试与小型真实模型集成测试 |

不依赖额外安装的包；使用原训练 Python 环境及其 torch/numpy/transformers 版本。源码身份验证保持原规则，勿覆盖 `v1/source`、`v1/*.py` 或模型配置。

## 上传后的操作

上传 `baseline_vq_small_infer_jitrl_v1_20261109.zip` 到 `/hy-tmp`。此增量压缩包的路径以 `baseline/experiment/small/v1/infer/` 开头，可在现有 WORK 中解压：

```bash
export WORK=/hy-tmp/awei_moment_small_20261012
export PY="$WORK/envs/moment/bin/python"
export V1_ROOT="$WORK/baseline/experiment/small/v1"
export CACHE="$(cat "$WORK/base_a800_cache_path.txt")"
export SOURCE="$V1_ROOT/runs/vq-vae-small-v1-epoch1-01/downstream-01"

test -x "$PY" && test -d "$CACHE" && test -f "$SOURCE/plan.json" || exit 1
unzip -n /hy-tmp/baseline_vq_small_infer_jitrl_v1_20261109.zip -d "$WORK"
"$PY" -B "$V1_ROOT/infer/run.py" --help
```

`unzip -n` 保留已存在的同名文件。首次安装用此命令；之后升级应使用新的版本目录/备份并核对清单，不要混用旧代码继续同一结果目录。

先查看 weather 长期预测任务：

```bash
"$PY" -B "$V1_ROOT/infer/run.py" plan \
  --source-downstream "$SOURCE" --cache "$CACHE" \
  --task long_forecast --dataset weather --device cuda:0
```

先做 3 个 case 的连通检查，使用专门输出名；该结果标记 `smoke_complete`，不能充当完整 TEST 指标：

```bash
"$PY" -B "$V1_ROOT/infer/run.py" run \
  --source-downstream "$SOURCE" --cache "$CACHE" \
  --task long_forecast --dataset weather --method both \
  --limit-cases 3 --output-name infer-jitrl-smoke --device cuda:0
```

正式实验使用新的结果目录，不带 `--limit-cases`。建议先选 weather 全部预测 horizon，对比结果与耗时后再扩展；默认 `both` 会重新运行 static 和 jitrl 两种方法，提供一致的基准。先确认 GPU 空间：原下游任务仍运行时，本程序额外加载任务模型和代理模型，切勿停止原任务。

```bash
tmux new -s vq-jitrl
```

在新的 tmux 中重新执行本页开头的 `export` 环境变量，再执行：

```bash
mkdir -p "$V1_ROOT/logs"
set -o pipefail
"$PY" -B "$V1_ROOT/infer/run.py" run \
  --source-downstream "$SOURCE" --cache "$CACHE" \
  --task long_forecast --dataset weather --method both \
  --output-name infer-jitrl-v1 --device cuda:0 \
  2>&1 | tee -a "$V1_ROOT/logs/infer-jitrl-v1.console.log"
```

按 `Ctrl+B` 再按 `D` 脱离 tmux。`tmux attach -t vq-jitrl` 返回。运行期间每个 case 会提交恢复状态；前 1000 case 每 100 打印，之后每 1000 打印，另打印首末 case。打印主推理、代理计算和日志保存的秒数。这里的 step 是 TEST case/预测起点，区别于预训练 step；一个 case 可含多个通道。

扩展到全部五类任务：

```bash
"$PY" -B "$V1_ROOT/infer/run.py" run \
  --source-downstream "$SOURCE" --cache "$CACHE" \
  --method both --output-name infer-jitrl-v1 --device cuda:0
```

按原计划硬性跳过 FaceDetection、InsectWingBeat 以及官方排除项；缺失 FIT 的任务记录到 `missing_fits.json`，不在 TEST 期间训练。待原下游 FIT 完成后重复同一命令可补跑。缺失 FIT 时返回码 3，其余已完成结果仍保留。

断电或中断后，执行完全相同的正式命令即可从已提交 cursor、memory 和代理 RNG 续跑。改变策略、代码、设备、case 限制或 FIT 时必须用新的 `--output-name`。日志未提交的当前 case 会重新计算，已提交 case 不会重复更新记忆。`Ctrl+C` 会在当前 case 提交后退出；`--stop-after N` 可让每个任务/方法本次再跑 N 个 case 后暂停。

## 查看结果和保存内容

```bash
"$PY" -B "$V1_ROOT/infer/run.py" collect \
  --source-downstream "$SOURCE" --output-name infer-jitrl-v1
```

结果位于预训练 run 内的 `infer-jitrl-v1/`：

- `metrics.csv`：UTF-8 BOM，每行一个模型/推理方法/任务/数据集/设置，保留 MSE、MAE、sMAPE（百分数）、Accuracy（0–1）、异常指标及完成状态。中途 collect 也会导出已提交的部分指标，`in_progress` 和 `smoke_complete` 不代表完整 TEST。
- `experiment.json`：checkpoint/cache/plan/推理代码身份与配置；`missing_fits.json`：本次缺失 FIT。
- `jobs/<job_id>/<static|jitrl>/codebook_original.npz`：本任务原始码本；`frozen_tensors.json`：模型参数及持久 buffer 的 SHA-256；`summary.json`：最终指标及前后哈希相等记录。
- `chunks/case-XXXXXXXX.npz` 及同名 JSON：预测值，VQ 原始/修正 logits、选码、概率、熵、KL、直方图、有效/可见 mask、代理奖励及耗时；分类另存 margin、类别顺序和特征；异常另存逐点 score/label。JSON 对每个数组分片记 SHA-256。
- `pointer.json` 与 `states/*.pt`：原子提交的最新 cursor、累计指标、memory bank、代理 RNG。最后一个状态文件包含当前 memory 全部状态和 reward；原始训练的 memory bank 不改动。

默认 `logits: "top4"` 仅保存前 4 个码字及其 FP32 logits，并保存完整分布的归一化常数和实际选码概率。**这不是完整 256 维日志**。需要全部码字 logits 时复制配置到 `infer/configs/` 下的新 JSON，设 `logits: "full"`，使用 `--config 新文件 --output-name infer-jitrl-full-v1`。完整 FP32 原始和修正 logits 在 electricity/traffic 单 horizon 上可超过 200/350 GiB，运行前自行预留空间。

## 软件验证

```bash
"$PY" -B -m unittest discover -s "$V1_ROOT/infer/tests" -v
```

集成测试会生成小型共享缓存、实际训练微型 VQ/MoE checkpoint 并拟合预测头/SVM，再验证独立推理与恢复。它使用生成数据并写入版本目录下的测试临时路径，不是实际数据集的精度实验；不应在原训练正运行或磁盘紧张时并行执行。

本实现是借鉴 JitRL 的时序 VQ 工程适配，确定性 MAP、数值余弦检索与单步重建代理奖励均与原论文实验有区别。最终效果应以完整 TEST 的 static/jitrl 指标、码字变化比例、奖励与额外耗时共同判断。
