# EMA Main：五个种子各执行完整21项下游任务

默认种子13、14、15、16、17，同时运行五个独立进程，每个进程顺序完成相同9个数据集的21项主任务，共105项。五次使用同一个预训练checkpoint和同一份缓存，不再划分、初始化或下载数据。每个种子的日志事件、metrics.csv、coverage.csv、summary.json沿用moment-small-main格式；仅根目录新增跨种子汇总。

## 任务和协议

- 长期预测：ETTh1、ETTm1、weather，各96/192/336/720，共12项。冻结骨干和码本，训练预测头5epoch，Adam、batch16、LR1e-4至1e-5，按VAL MSE选头。
- 分类：PenDigits、GunPoint、ArticularyWordRecognition，共3项。冻结特征，完整TRAIN拟合RBF SVM，沿用原C网格与TRAIN内分层CV，shuffle=False。
- 异常：135 InternalBleeding16、027 DISTORTEDInternalBleeding16、034 DISTORTEDInternalBleeding6，各zero-shot与linear-probe，共6项。后者仅训练重建头10epoch，LR5e-5至1e-5，按VAL MSE选头。

预测头初始化、训练数据顺序和训练态dropout使用对应评估种子。固定的SVM交叉验证和zero-shot不增加人为随机性，其结果可以完全相同。这里的标准差是同一个预训练checkpoint下的下游训练随机性，不能作为五次独立预训练的标准差。

本次不运行额外的纯码本探针，不在下游更新码本、EMA或MoE。预训练best依据两次完整VAL的重建MSE选择，可能为epoch1或epoch2；不使用TEST选checkpoint。

## 启动

```bash
EXP=/hy-tmp/awei_moment_small_20261012/moment-main/experiments/small_v2_ema_main
bash "$EXP/evaluation-seeds/run.sh" check
tmux new-session -d -s ema-main-test-5seeds \
  env CUDA_VISIBLE_DEVICES=0 bash "$EXP/evaluation-seeds/run.sh" all
```

若服务器Main路径不同，使用`$WORK/small_v2_ema_main_exp_path.txt`记录的EXP。默认Python为`$EXP/.venv/bin/python`，缓存路径从`$WORK/base_a800_cache_path.txt`读取。可通过PYTHON_BIN、MOMENT_CACHE、RUN_NAME、CHECKPOINT、EVAL_OUTPUT、DEVICE环境变量覆盖。RUN_NAME默认small-v2-ema-main-seed13。

只有一个tmux管理会话；其中启动五个种子进程，每个种子不再启动数据集并行池。五进程共享CUDA_VISIBLE_DEVICES=0。控制进程不执行第六份下游训练。

## 保存、查看和续跑

默认输出根：

`$EXP/evaluation-results/small-v2-ema-main-seed13/five-seeds-13-17-01`

每个seed-13至seed-17子目录独立保存：

- console.log：完整日志，包含原有head训练loss、step、learning_rate和step_seconds及验证事件。
- eval.status、completion.json：进程/完成状态。
- results/metrics.csv、coverage.csv、summary.json：原moment-small-main字段与格式。
- jobs/、downstream-state/：按原协议保存的训练头、测试提交和续跑记录。

根results中新增metrics_all_seeds.csv、coverage_all_seeds.csv、metrics_mean_std.csv、summary.json。全任务完成时：105项coverage、375行原始指标、75行跨种子统计。其中69行数值统计，6行未计算的Keogh保持空值。sample_std采用ddof=1；同一指标五个种子都有效才给正式均值和标准差。

```bash
OUT="$EXP/evaluation-results/small-v2-ema-main-seed13/five-seeds-13-17-01"
tail -F "$OUT/seed-13/console.log"
cat "$OUT/results/summary.json"
```

中断后再次执行同一个all命令，在相同checkpoint、评估代码、缓存和种子绑定下复用已提交的任务。不会将旧的单次或数据集并行结果混入本次评估。修改绑定后应使用新的EVAL_OUTPUT目录。

all结束后可运行`bash "$EXP/evaluation-seeds/run.sh" collect`重新核查并汇总；它会启动五个独立collector重新验证当前fit/test提交，不执行训练。运行中请查看各seed结果和日志；父控制器持有运行锁，禁止另一个控制器同时修改同一套输出。

增量包只新增evaluation-seeds目录，不包含或替换训练源码、checkpoint、缓存、Python环境或已有evaluation目录。
