# 05 TensorBoard

## 1. 工作方式

预训练已有 `loss.csv` 和 `metrics.jsonl`；可视化工具只读CSV并生成独立events，不需要修改训练脚本。脚本已融合在 [tools/tensorboard](../tools/tensorboard/live_tensorboard.py)，可观察loss、辅助loss、学习率和step耗时。

## 2. 独立可视化环境

在A800的新终端中设置路径。已有可用TensorBoard环境时可跳过安装：

```bash
export WORK=/hy-tmp/awei_moment_small_20261012
export TRAIN_PY="$WORK/envs/moment/bin/python"
export V1_ROOT="$WORK/baseline/experiment/small/v1"
export RUN="$V1_ROOT/runs/vq-vae-small-v1-epoch1-01"
export TBENV="$WORK/envs/tensorboard"
export TBPY="$TBENV/bin/python"

"$TRAIN_PY" -m venv --without-pip "$TBENV"
"$TRAIN_PY" -m pip --python "$TBPY" install pip tensorboard
"$TBPY" -c 'import tensorboard; print("TENSORBOARD_ENV_OK", tensorboard.__version__)'
```

`--python` 需要调用方pip≥22.3，用已有pip管理没有pip的目标环境，绕过此前ensurepip引导失败；包安装到单独的TensorBoard环境。

## 3. 启动旁路进程

确认 `$RUN/loss.csv` 已存在，下面两个启动命令各执行一次：

```bash
mkdir -p "$V1_ROOT/logs"
nohup "$TBPY" -u "$V1_ROOT/tools/tensorboard/live_tensorboard.py" \
  --run "$RUN" > "$V1_ROOT/logs/tensorboard_bridge.log" 2>&1 &

nohup "$TBPY" -m tensorboard.main \
  --logdir "$RUN/tensorboard" --host 127.0.0.1 --port 6006 --reload_interval 5 \
  > "$V1_ROOT/logs/tensorboard_server.log" 2>&1 &
```

每次启动转换进程会创建新的可视化session目录；训练恢复时同一进程会识别CSV替换/回退并重放。若训练因断点重算，相应的未提交未来点将被清除。

## 4. 本地浏览器访问

在Windows PowerShell中建立转发，按提示输入服务器登录凭据并保持窗口打开：

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 16006:127.0.0.1:6006 -p 45160 root@i-2.gpushare.com
```

浏览器打开 `http://127.0.0.1:16006`。若你的当前实例地址或端口改变，使用该实例实际连接信息。

## 5. 曲线与日志

| 标签 | 含义 |
| --- | --- |
| `train/loss` | 总预训练loss |
| `train/reconstruction_loss` | 重建loss |
| `train/vq_loss`、`train/moe_aux_loss` | 辅助loss |
| `train/learning_rate` | 学习率 |
| `timing/step_seconds` | 训练计算耗时，单位秒 |

诊断日志位于 `logs/tensorboard_bridge.log` 与 `logs/tensorboard_server.log`。曲线用于观察已有训练记录；最终TEST成绩以 `downstream-01/results/` 的可验证指标文件为准。
