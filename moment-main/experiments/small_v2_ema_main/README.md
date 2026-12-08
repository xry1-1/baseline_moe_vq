# Small v2-EMA：Main 工程版本

本实验将此前 Small v2-EMA 的任务码本与 MoE 接入**当前 Main 工程**的 Small 模型，从随机权重开始训练两个完整 epoch。入口放在 `moment-main/experiments/small_v2_ema_main`；直接导入该仓库的 `momentfm/models/moment.py`，启动时校验实际路径并记录源码 SHA256。增量包不携带另一份 `momentfm`，不加载旧 EMA checkpoint，也不下载预训练权重。

本机实际仓库根目录是 `D:/pycharm2025/DHI/moment-main/moment-main`。服务器允许普通或嵌套的 Main 仓库布局，`run.sh` 依据自身位置定位仓库。

## 模型与训练设置

| 项目 | 设置 |
|---|---|
| Main Small backbone | 6 layers、8 heads、D=512、FFN=2048 |
| 输入 | 512 点，patch=8、stride=8，mask ratio=0.3 |
| VQ | encoder 512→64，decoder 64→512，commitment cost=0.25 |
| MoE | 6 层均使用 8 experts、top-2 路由 |
| 可训练参数 | 173,842,248；码本中心和 EMA 统计是 buffers |
| 目标 | `loss = reconstruction_loss + vq_loss + 0.01 * moe_aux_loss` |
| 初始化 | 全部随机初始化；所有可训练参数参与训练 |
| 训练 | 全部 TRAIN 遍历 2 次；有效 batch=2048，micro batch=256 |
| 优化器 | AdamW，β=(0.9,0.999)，weight decay=0.05，eps=1e-8 |
| 学习率 | 两个 epoch 的全程 cosine，1e-4→1e-5，无 warmup |
| 梯度 | norm 裁剪 5.0，BF16 autocast，数值敏感计算 FP32 |
| 随机种子 | 13 |
| 训练日志 | 每步 CSV/JSONL/TensorBoard；终端每 1000 次成功更新打印各项 loss、步数、进度、LR、耗时与 ETA |
| 验证 | 每个 epoch 结束完整 VAL，固定 sample_id 对应的 mask |

训练超参数沿用前一版 Main Small 的论文设置；VQ/MoE、EMA、微批次、记录和验证频率属于本实验扩展，不是 MOMENT 原文规定的模型。原文没有明确 warmup 和逐步调度公式，此处无 warmup、逐逻辑 batch 余弦衰减是落实首末学习率的实现选择。

**gradient checkpointing 关闭**，与旧 v2-EMA 一致；前一版纯 Main Small 的 gradient checkpointing 开启。这样保留 MoE 路由和辅助 loss 的前向行为。码本中心、EMA mass、pending count/sum 等保存为 buffers，不交给 AdamW 更新；优化器仍更新 VQ encoder/decoder、Main 参数及 MoE 参数。

遮挡保留旧 EMA 的策略：不完整观测 patch 的有效点保持可见，避免将它们当成完整 patch 遮挡；这与纯 Main Small 的边界处理有所不同。重建 MSE 仅统计有效且被遮挡的点，排除 padding，输出已通过 Main 的 RevIN 还原。微批次累积使用同一逻辑 batch 的遮挡点分母；一次逻辑 batch 结束才做梯度裁剪、优化器更新和码本刷新。BF16 不使用动态 loss scaler，非有限 loss/梯度会报错停止。

## 任务码本与 EMA 开关

任务元数据与 K 的规则沿用旧 EMA，记录到 `records/<RUN_NAME>/codebook_registry.json`。预测、插补、分类和异常检测按既有任务路由选择对应码本。

| 任务 | K 规则 |
|---|---|
| 预测 | 按 512 点输入覆盖的真实小时数确定；仍保留 512 点输入和 8 点 patch |
| 插补 | 与预测相同 |
| 分类 | 按对应 TRAIN 的类别数确定 |
| 异常检测 | 二分类，K=2 |

预测/插补缺少可靠采样频率时，沿用旧版 fallback K=256；不会根据数据集名称随意推断。注册表保存实际采用的大小与元数据依据，便于核对。

默认 `EMA_UPDATE_ON_HIT=1`、`EMA_DECAY=0.99`：训练前向累计真实命中的码字统计，**每次成功 optimizer step 后刷新一次**，只更新命中的码字。一个逻辑 batch 包含多个微批次时，先合并它们的命中统计，再刷新。

`EMA_UPDATE_ON_HIT=0` **不是停止更新**：继续累计命中统计，改为每 **5000 次成功 optimizer step** 刷新一次。刷新沿用旧版 count-weighted EMA 中心更新，不增加 Laplace 平滑、不重置未命中的码字、不引入死码重置。VAL 不收集训练命中，也不刷新码本。

开关也可通过 CLI 指定：

```bash
# 默认：每次成功优化器更新后刷新命中的码字
EMA_UPDATE_ON_HIT=1 EMA_DECAY=0.99 bash "$EXP/run.sh" check

# 另一条独立实验：累积后每 5000 步刷新
RUN_NAME=small-v2-ema-main-5000-seed13 EMA_UPDATE_ON_HIT=0 \
  bash "$EXP/run.sh" train

# 等价 CLI：--ema-update-on-hit 或 --no-ema-update-on-hit，--ema-decay 0.99
```

改变 EMA 模式或 decay 属于改变实验配置，应使用新的 `RUN_NAME`；恢复时必须保持原值。默认训练命令只启动开启命中更新的版本。

## 数据、记录与断点

继续读取已有共享缓存的 `pretrain/train` 和 `pretrain/val`，**不重建、不重新划分，也不读取 TEST**。路径来自 `MOMENT_CACHE`、`--cache`，或服务器指针 `/hy-tmp/awei_moment_small_20261012/base_a800_cache_path.txt`。预期生产 cache identity 为 `87ace257e9edb4306aa631e78a4dd25239722e4d8ed59e1e488e6f2bcaa319c2`；TRAIN=102,979,455 个窗口，VAL=15,647,071 个窗口，实际值运行时核对并记录。当前缓存的数据覆盖范围不应称为论文原始全量数据完全一致。

每个 epoch 单独无放回乱序、保留尾批，不跨 epoch 拼接。样本游标不受 DataLoader 预取影响。无有效训练目标的 batch 明确记录、不更新优化器；日志区分逻辑 batch、成功 optimizer step 和已遍历窗口数。学习率按完整两 epoch 的逻辑 batch 序号计算。

```text
experiments/small_v2_ema_main/
  run.sh / train.py / engine.py / model.py / data.py / configs/
  vendor/cache/                       # 缓存读取依赖，没有 Main 模型副本
  compat/                             # 旧 EMA/VQ/MoE/任务路由及损失算法与来源哈希
  records/small-v2-ema-main-seed13/
    train.log
    loss.csv
    metrics.jsonl
    validation.jsonl
    training_binding.json
    codebook_registry.json
    codebook_updates.jsonl
    completion.json
    orders/
  checkpoints/small-v2-ema-main-seed13/
    checkpoint_latest.pt
    checkpoint_epoch1.pt
    checkpoint_epoch2.pt
    checkpoint_best.pt
    checkpoint_final.pt
  tensorboard/small-v2-ema-main-seed13/
```

以下六项 loss 均每步接入 TensorBoard，并写入 CSV/JSONL：`loss`、`reconstruction_loss`、`vq_loss`、`vq_codebook_loss`、`vq_commitment_loss`、`moe_aux_loss`。验证保存同样的 loss 指标，`checkpoint_best.pt` 按 VAL 的重建 MSE 选择。训练不会运行下游 TEST。

`checkpoint_latest.pt` 每 1000 次成功更新覆盖保存，额外保留 epoch1、epoch2、final 和 best。恢复状态包含完整模型 buffers、optimizer、RNG、数据游标、尚未刷新的 pending 统计以及日志提交位置；未提交的日志回退并用 TensorBoard purge 对齐。不会为每 1000 步额外保留一份完整历史优化器文件。

## 导入服务器与环境

以下命令由你在服务器执行；交付时尚未执行服务器训练。先把增量包上传为 `/hy-tmp/small_v2_ema_main_20261202.zip`，zip 内从 `experiments/small_v2_ema_main/` 开始。

```bash
WORK=/hy-tmp/awei_moment_small_20261012
MAIN="$WORK/moment-main"
if [ ! -f "$MAIN/momentfm/models/moment.py" ] && [ -f "$MAIN/moment-main/momentfm/models/moment.py" ]; then
  MAIN="$MAIN/moment-main"
fi
test -f "$MAIN/momentfm/models/moment.py" && \
  unzip -o /hy-tmp/small_v2_ema_main_20261202.zip -d "$MAIN" && \
  EXP="$MAIN/experiments/small_v2_ema_main"
test -n "${EXP:-}" || echo '导入未成功；请先处理上面的错误。'
```

已有前一版 `moment_small/.venv` 时，默认可直接复用，不需重新安装依赖：

```bash
PYTHON_BIN="$MAIN/experiments/moment_small/.venv/bin/python" \
  bash "$EXP/run.sh" check
```

也可为此次实验建立**独立**环境，复用 base 训练栈、仅补 TensorBoard，并固定兼容旧 W&B 的 protobuf 4.x：

```bash
BASE_PY=/hy-tmp/awei_moment_small_20261012/envs/moment/bin/python
"$BASE_PY" -c 'import torch, transformers; print("Base:", torch.__version__, transformers.__version__)'
"$BASE_PY" -m venv --without-pip --system-site-packages "$EXP/.venv"
"$BASE_PY" -c 'import site; print("\n".join(site.getsitepackages()))' \
  > "$("$EXP/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/moment_training_env.pth"
"$EXP/.venv/bin/python" -m pip install 'tensorboard==2.20.0' 'protobuf==4.25.9'
bash "$EXP/run.sh" check
```

不要为了此入口安装 Main 的全部 requirements，以免更换现有 CUDA/PyTorch 训练栈。`check` 不训练，会核对真实 Main 模型来源、6/8/2048 架构、码本与 EMA 配置、TRAIN/VAL 缓存和记录依赖。若有缺依赖，先按完整报错定位。

## tmux 训练与 TensorBoard 6015

在刚才同一终端执行。训练只启动一份，TensorBoard 用另一个 tmux：

```bash
tmux new-session -d -s small-v2-ema-main \
  env CUDA_VISIBLE_DEVICES=0 RUN_NAME=small-v2-ema-main-seed13 \
      EMA_UPDATE_ON_HIT=1 EMA_DECAY=0.99 \
  bash "$EXP/run.sh" train

# 独立环境存在时使用它；否则复用 moment_small 环境。
TBPY="$EXP/.venv/bin/python"
if [ ! -x "$TBPY" ]; then TBPY="$MAIN/experiments/moment_small/.venv/bin/python"; fi
tmux new-session -d -s tb-small-v2-ema-main-6015 \
  env TB_PYTHON_BIN="$TBPY" TB_PORT=6015 \
  bash "$EXP/run.sh" tensorboard

tmux ls
tail -F "$EXP/records/small-v2-ema-main-seed13/train.log"
```

`tail -F` 的 Ctrl+C 只停止查看日志。训练完成以后训练 tmux 会退出，TensorBoard 独立运行，所有记录保留。VS Code PORTS 中手动添加服务器端口 **6015**，打开相应转发地址。在 Scalars 中查看 `train/` 六项 loss 和 `validation/` 验证指标，可使用 TensorBoard 的局部缩放与 smoothing；原始 loss 不做削峰或改写。

```bash
curl --noproxy '*' --connect-timeout 2 --max-time 5 \
  -sS -o /dev/null -w 'HTTP=%{http_code}\n' http://127.0.0.1:6015/
```

中断后，确认原训练已停止，使用同一配置与 run-name 恢复：

```bash
tmux new-session -d -s small-v2-ema-main \
  env CUDA_VISIBLE_DEVICES=0 RUN_NAME=small-v2-ema-main-seed13 \
      EMA_UPDATE_ON_HIT=1 EMA_DECAY=0.99 \
  bash "$EXP/run.sh" resume
tail -F "$EXP/records/small-v2-ema-main-seed13/train.log"
```

新训练不覆盖同名旧记录；从头做另一次实验请换 `RUN_NAME`。本机测试范围见 `VERIFICATION.md`，正式训练与效果须以服务器执行日志为准。

MoE 粒度、共享专家与 top-k 的预算推导见 `MOE_ANALYSIS.md`。其中的 `1共享+15路由/top3、每专家FFN1024` 是尚未实现或运行的后续候选；本次可执行版本仍保留原 EMA 的8专家/top2。兼容算法8个文件中，5个逐字节相同，3个仅调整import；`compat/SOURCE.json`保存原始和复制后的哈希。Main 与 Research 的构造顺序可能消耗不同随机数，因此固定seed不表示两者初始权重相同。
