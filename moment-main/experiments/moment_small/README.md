# MOMENT-Main Small：论文配置预训练

这是一版从随机权重开始、完成两个完整 epoch 的预训练入口。模型直接导入**本工程根目录的** `momentfm/models/moment.py`；此增量包不携带另一份 `momentfm`，也不下载 Hugging Face 预训练权重。训练启动时检查实际导入路径，记录源码 SHA256、模型参数量、可训练参数量、缓存身份与训练配置。

本机实际工程根目录是 `D:/pycharm2025/DHI/moment-main/moment-main`。服务器按同样的仓库相对位置部署：`moment-main/experiments/moment_small`。`run.sh` 通过自身位置查找工程根目录，不依赖终端当前目录。

## 配置依据

论文依据为 [MOMENT §3.3 的预训练设置](https://proceedings.mlr.press/v235/goswami24a.html)以及 §3.1 的数据切分和随机种子说明。

| 项目 | 本实验设置 | 依据 |
|---|---|---|
| Transformer | 6 layers、8 heads、D=512、FFN=2048 | 论文 §3.3 |
| 初始化 | 全部随机初始化，全部参数参与训练 | 论文 §3.3 |
| 输入与 patch | 512 点，patch=8、stride=8，共 64 patches | 论文 §3.3 |
| 遮挡 | 上游 Main 的均匀随机 patch mask，mask ratio=0.3 | 论文 §3.3 与 Main 实现 |
| 训练长度 | 完整 TRAIN 遍历 2 次，每个 epoch 保留最后短 batch | 论文的 2 epochs；尾批保留遵循公开代码 |
| Batch | 有效 batch=2048 | 论文 §3.3 |
| 优化器 | AdamW，β=(0.9, 0.999)，weight decay=0.05 | 论文 §3.3 |
| 梯度裁剪 | 全模型 norm=5.0 | 论文 §3.3 |
| 学习率 | 1e-4 → 1e-5 的全程 cosine | 论文 §3.3 |
| 精度 | BF16 autocast，数值敏感计算使用 FP32 | 论文 §3.3 |
| 显存 | gradient checkpointing 开启 | 论文 §3.3 |
| 随机种子 | 13 | 论文 §3.1 |

**论文未明确**以下工程细节，本实验的训练参数在配置与绑定文件中留档：

- micro batch=256，梯度累积实现有效 batch=2048；每个逻辑 batch 生成一张 mask。各微批次的遮挡点误差平方和，均除以整个逻辑 batch 的有效遮挡点数后反向传播。只在一个逻辑 batch 结束时裁剪和更新一次。
- 全程按两个 epoch 的逻辑 batch 序号计算余弦学习率，首批 1e-4、末批 1e-5，warmup=0。这是落实论文学习率端点的实现选择，不能称为论文明确规定了零 warmup。
- dropout=0.1 沿用 Main 源码和 T5 Small 配置，AdamW eps=1e-8；workers=5；验证 micro batch=256。
- 每 1000 次成功优化器更新打印 loss、学习率、步数、数据遍历进度、当前每步耗时和 ETA；每个逻辑训练 batch 都写 CSV/JSONL，成功更新的 loss 写入 TensorBoard。
- 每 1000 次成功更新覆盖 `checkpoint_latest.pt`。不默认保留每 1000 步的历史大文件；额外保留 epoch1、epoch2、最终断点，以及验证 MSE 最小的模型。
- 每个 epoch 结束遍历完整 VAL 一次，使用固定验证 mask，并保存指标。训练不会读取 TEST，不启动下游测试。

[公开 Research 配置](https://github.com/moment-timeseries-foundation-model/moment-research/blob/3ab637e413f35f2c317573c0ace280d825c558de/configs/pretraining/pretrain.yaml)包含 `max_epoch=50`、`warmup_steps=1000`，不能直接作为这次“论文 2 epoch”的设置。此处使用上表的论文参数，不复制该调度器在第一 epoch 进行 warmup、后续按 epoch 调整学习率的行为。

## 数据与 loss 口径

继续读取既有共享缓存的 **TRAIN/VAL**：`pretrain/train` 用于训练，`pretrain/val` 用于验证。默认从服务器的 `/hy-tmp/awei_moment_small_20261012/base_a800_cache_path.txt` 读取路径，也可设置 `MOMENT_CACHE` 或传入 `--cache`。不会重新扫描原始数据、构造数据集缓存、重新划分 TRAIN/VAL/TEST，也不会修改共享缓存。

生产缓存的预期 identity 为 `87ace257e9edb4306aa631e78a4dd25239722e4d8ed59e1e488e6f2bcaa319c2`，TRAIN 有 102,979,455 个窗口，VAL 有 15,647,071 个窗口。实际数量和分任务组成由运行时校验并记录。每个 epoch 用 seed=13、不同 epoch 编号产生全量无放回乱序；每个 epoch 单独保留尾批，不把下一 epoch 的样本拼入上一个 epoch。

这保证复用已有数据协议，但当前公开数据与缓存覆盖范围不应称为与论文原始全部数据完全一致。缓存中的数据预处理与窗口分配属于已有缓存协议，不会因为改用 Main 模型而重新执行。

`loss` 与 `reconstruction_loss` 都是模型 RevIN 还原后的输出，在**有效且被遮挡的点**上计算的重建 MSE，排除 padding。输入归一化、patch embedding、encoder、重建 head 和 RevIN 都使用实际 Main 模型。整批随机 mask 按 Main 现有逻辑生成。极短序列如果没有可见的完整 patch，或没有有效遮挡目标，不能正常构成这项重建训练；这些行被排除，数量写入日志。整个 batch 无目标时不执行优化器更新，仍计入样本遍历和学习率数据进度，并明确记录跳过原因。

因此日志同时区分数据 batch、成功 optimizer step、已遍历窗口数。BF16 不使用动态 loss scaler；非有限 loss/梯度会报错停止，不把未更新的 batch 当作成功优化器更新。

## 文件与结果

```text
moment-main/
  momentfm/                         # 由你现有的 Main 工程提供
  experiments/moment_small/
    run.sh
    train.py
    engine.py
    model.py
    data.py
    configs/
    vendor/cache/                   # 现有只读缓存读取依赖；没有模型副本
    records/small-paper-seed13/
      train.log
      loss.csv
      metrics.jsonl
      validation.jsonl
      training_binding.json
      completion.json
      orders/                       # 本 run 的 epoch 随机顺序
    checkpoints/small-paper-seed13/
      checkpoint_latest.pt
      checkpoint_epoch1.pt
      checkpoint_epoch2.pt
      checkpoint_best.pt
      checkpoint_final.pt
    tensorboard/small-paper-seed13/
```

`checkpoint_latest.pt` 是恢复训练的入口，保存模型、优化器、随机状态、数据游标和日志恢复位置。`checkpoint_best.pt` 供后续按验证结果挑选模型。恢复要求模型源码、缓存、架构和训练关键配置一致；不会把旧的 20,000 step 结果当作这次随机初始化的起点。新训练遇到同名已有记录会拒绝覆盖，应使用 `resume` 或另设 `RUN_NAME`。

## 服务器导入与环境

下列命令由你在服务器执行；交付时尚未执行服务器训练。假定增量包已上传到 `/hy-tmp/moment_main_small_paper_20261201.zip`，包内容从 `experiments/moment_small/` 开始。

先定位现有 Main 仓库，只在确实含 `momentfm/models/moment.py` 的目录解压：

```bash
WORK=/hy-tmp/awei_moment_small_20261012
MAIN="$WORK/moment-main"
if [ ! -f "$MAIN/momentfm/models/moment.py" ] && [ -f "$MAIN/moment-main/momentfm/models/moment.py" ]; then
  MAIN="$MAIN/moment-main"
fi
test -f "$MAIN/momentfm/models/moment.py" && \
  unzip -o /hy-tmp/moment_main_small_paper_20261201.zip -d "$MAIN" && \
  EXP="$MAIN/experiments/moment_small"
test -n "${EXP:-}" || echo '未成功导入；请先保留并处理上面的错误，再执行后续命令。'
```

建议只为新实验建虚拟环境，复用当前 CUDA/PyTorch 训练栈，仅补 TensorBoard；不运行 Main 工程的全量 requirements 安装：

```bash
BASE_PY=/hy-tmp/awei_moment_small_20261012/envs/moment/bin/python
"$BASE_PY" -c 'import torch, transformers; print("Base:", torch.__version__, transformers.__version__)'
"$BASE_PY" -m venv --without-pip --system-site-packages "$EXP/.venv"
"$BASE_PY" -c 'import site; print("\n".join(site.getsitepackages()))' \
  > "$("$EXP/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/moment_training_env.pth"
"$EXP/.venv/bin/python" -m pip install 'tensorboard==2.20.0' 'protobuf==4.25.9'
bash "$EXP/run.sh" check
```

`protobuf` 保持 4.x，兼容此前环境中的 W&B 0.16.4；不会安装或升级 Torch。若检查报告 Main 的依赖缺失，先保留完整报错定位，避免用全量 requirements 改动已有训练栈。`check` 会检查实际模型来源、6/8/2048 架构、全部参数可训练、BF16、TRAIN/VAL 缓存身份和日志依赖，不进行训练。

## tmux 启动与 TensorBoard

在上面的同一终端继续执行。两个 tmux 分别运行新模型训练和 TensorBoard，训练只启动一份：

```bash
tmux new-session -d -s moment-small-paper \
  env CUDA_VISIBLE_DEVICES=0 RUN_NAME=small-paper-seed13 \
  bash "$EXP/run.sh" train

tmux new-session -d -s tb-moment-small-paper-6014 \
  env TB_PYTHON_BIN="$EXP/.venv/bin/python" TB_PORT=6014 \
  bash "$EXP/run.sh" tensorboard

tmux ls
tail -F "$EXP/records/small-paper-seed13/train.log"
```

`tail -F` 的 Ctrl+C 只停止查看。训练结束后训练 tmux 会退出；日志和 checkpoints 保留，TensorBoard tmux 独立运行。VS Code 的 PORTS 手动添加服务器端口 `6014`，点击对应转发地址。若已有其他进程占用 6014，先检查 `ss -lntp | grep ':6014'`，不要重复启动同端口服务。

TensorBoard 页面查看 Scalars 中的 `train/` loss、学习率、耗时、梯度等，以及 `validation/` 每个 epoch 的验证 MSE。loss 每步记录到磁盘，不会修改、剪掉或平滑原始 loss；网页可自行选择 TensorBoard 的 smoothing/局部缩放。服务停掉以后曲线文件仍在，重新运行 `tensorboard` 动作即可再次查看。

服务器端检查 HTTP：

```bash
curl --noproxy '*' --connect-timeout 2 --max-time 5 \
  -sS -o /dev/null -w 'HTTP=%{http_code}\n' http://127.0.0.1:6014/
```

## 中断后恢复

只在旧训练进程已经结束后启动恢复。保持原来的 `RUN_NAME` 和训练设置：

```bash
tmux new-session -d -s moment-small-paper \
  env CUDA_VISIBLE_DEVICES=0 RUN_NAME=small-paper-seed13 \
  bash "$EXP/run.sh" resume
tail -F "$EXP/records/small-paper-seed13/train.log"
```

恢复到最近一个完整保存的断点，其后尚未提交的 CSV/JSONL 会回退，TensorBoard 通过 purge 对齐步数。两个完整 epoch 以后保存 `completion.json` 和最终 checkpoint。训练阶段不运行 TEST 或下游任务；这次正式训练的实际 loss 和效果须以你贴回的服务器日志与指标为准。

本机验证记录见 `VERIFICATION.md`；本机通过不代表服务器已经完成两 epoch。
