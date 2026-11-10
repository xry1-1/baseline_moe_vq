# VQ-small 十数据集正式实验

本轮使用已训练 checkpoint、已拟合且校验通过的下游头/SVM，以及 64-case 试验的固定 infer 配置。选择 10 个不同数据集，每个设置分别运行 static 和 jitrl，共 20 项完整 TEST；每个任务/方法独立冷启动。程序只做推理，不拟合参数。

| 任务 | 数据集 | 设置 | 每方法 TEST cases |
|---|---|---|---:|
| 长期预测 | ETTh1 | H=96 | 2785 |
| 长期预测 | ETTh2 | H=96 | 2785 |
| 插补 | weather | zero-shot，mask=0.125 | 21 |
| 插补 | ETTm1 | zero-shot，mask=0.125 | 23 |
| 插补 | ETTm2 | zero-shot，mask=0.125 | 23 |
| 分类 | ArrowHead | 原 SVM | 175 |
| 分类 | Beef | 原 SVM | 30 |
| 分类 | Coffee | 原 SVM | 28 |
| 分类 | Fish | 原 SVM | 175 |
| 分类 | Trace | 原 SVM | 100 |

样本数来自已核对的共享缓存结果快照，运行时会再次验证。上述是 10 个不同数据集，不通过重复 horizon/mask 凑数。合计 12290 次 case 评估。继续排除 FaceDetection、InsectWingBeat，本轮也不选择 electricity/traffic。原 downstream-01 可以继续运行；新进程与它共享 GPU 算力。

## 上传与启动

将 `vq_small_formal_ten_datasets_v1_20261109.zip` 上传到 `/hy-tmp`，在服务器执行：

```bash
export WORK=/hy-tmp/awei_moment_small_20261012
unzip -n /hy-tmp/vq_small_formal_ten_datasets_v1_20261109.zip -d "$WORK"
tmux new -s vq-formal10
```

进入 tmux 后执行：

```bash
export WORK=/hy-tmp/awei_moment_small_20261012
bash "$WORK/baseline/experiment/small/v1/infer/formal_ten_v1/run.sh"
```

启动器自动设置 Python、cache、source、日志及正式输出路径，动态读取原 plan 中精确的 10 个 job_id。启动前检查所有源 FIT artifacts 的大小/哈希，并核对推理配置和代码与 64-case pilot 一致。完整环境/缓存/模型身份仍由原 infer runner 校验。

本轮没有 `--limit-cases` 或 `--stop-after`。开头应显示 `formal_selection` 和 `infer_plan` 的 `jobs: 10`、`methods: ["static", "jitrl"]`。任务顺序遵循原 plan，可能先看到分类；每个 job 的 static/jitrl 依次执行。每项结束后还会打印 `formal_metrics_saved`，并更新所有已完成评估的指标文件。

`Ctrl+B` 再按 `D` 脱离；`tmux attach -t vq-formal10` 返回。断电或进程退出后，重复同一条启动命令，从原输出中的状态续跑。保持代码、配置、环境、checkpoint 和 cache 一致。已有 tmux 仍运行时查看该会话即可。

## 指标保存

所有本轮结果保存到：

```text
/hy-tmp/awei_moment_small_20261012/baseline/experiment/small/v1/runs/
vq-vae-small-v1-epoch1-01/infer-jitrl-formal-ten-datasets-v1/
```

| 文件 | 内容与更新时间 |
|---|---|
| `completed_metrics.csv` | 每组完整 TEST 结束后立即更新；全部结束为 20 行原始指标，UTF-8 BOM |
| `comparison.csv` | 同一任务两种方法均完成后更新；全部结束为 10 行配对对照 |
| `formal_status.json` | 完成/待运行/无效记录及整轮完成状态 |
| `formal_protocol.json` | 10 个任务、完整 TEST 数量、原 FIT 哈希、checkpoint、推理代码和固定配置 |
| `metrics.csv` / `metrics.json` | 原 infer runner 在全轮或正常中断时生成的总汇总 |
| `jobs/<job_id>/<method>/summary.json` | 每组完整指标、累计统计、样本数、参数及码本冻结检查 |
| `jobs/<job_id>/<method>/chunks/` | 每个 case 的预测、logits 摘要、选码、代理奖励、mask、耗时 |
| `jobs/<job_id>/<method>/pointer.json` 与 `states/` | 已提交进度、累计指标、memory bank、代理 RNG 的恢复状态 |

MSE、MAE、sMAPE 越小越好；分类 Accuracy 保持 0–1 单位。对照表中的误差相对改善为正表示下降；Accuracy 变化用百分点表示。不同任务不做不适当的混合平均。

导出器只将 `status=complete`、覆盖完整且冻结检查通过的 summary 写入完成指标表。它核对两组的 checkpoint、FIT、配置等身份；中断/缺失任务不会冒充完成。重新运行会从保留的 JSON 重建汇总，不重复追加同一任务。即使异常退出，已经结束的任务仍有独立 JSON，恢复后会补入总表。

控制台日志保存在：

```text
/hy-tmp/awei_moment_small_20261012/baseline/experiment/small/v1/logs/
infer-jitrl-formal-ten-datasets-v1.console.log
```

查看最近进度（新终端中可直接执行）：

```bash
tail -n 20 /hy-tmp/awei_moment_small_20261012/baseline/experiment/small/v1/logs/infer-jitrl-formal-ten-datasets-v1.console.log
```

验收条件：`formal_status.json` 的 `all_complete=true`、`has_errors=false`；原始完成表有 20 行、配对表有 10 行；各任务样本覆盖完整、冻结校验通过。

本包只增加 `infer/formal_ten_v1` 下的工具，不修改现有推理核心、训练源码和旧结果。它使用现有训练环境，不安装或升级依赖。固定随机种子沿用 pilot（代理 seed=13）；这是本轮单配置比较，不是多训练种子实验。
