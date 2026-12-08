# Verification — 2026-12-06

已验证23项测试，包括原单次入口的checkpoint/model/21任务计划回归，以及不同head seed、固定data seed13、确定性SVM、四tmux入口；原seed13加4组汇总；缺组不发布五次均值；Keogh保持缺失；SHA不一致拒绝；seed冒充拒绝；checkpoint不一致拒绝；跨重复的样本SD计算。实际启动4个本机Python汇总进程并发写入，同一文件锁下最终结果完整通过。测试用用户提供的真实75行CSV及其coverage/summary构造软件fixtures，不把复制值当作真实重复实验。

真实原生Main Small（41,630,984参数）CUDA合成数据端到端验证：seed14、15各运行ETTh1 H96、GunPoint SVM、135 zero-shot和LP，4项/seed、19条指标/seed，完整artifact和独立覆盖检查通过。两个seed的预测/异常LP head权重不同；SVM和zero-shot结果相同；同seed第二次执行4任务全部复用。仅QA临时缩短LP为1epoch，正式预测5epoch、异常LP10epoch不变。预训练权重为先前明确标注QA的随机模型，不构成正式性能证据。

本机：Windows、RTX5080、PyTorch2.11+CUDA、Transformers5.4。服务器正式环境继续由checkpoint runtime guard核对，不升级依赖。原始单次 evaluator 和之前发布包按字节校验保持不变；新ZIP只包含 `evaluation_repeats/`，不包含权重、数据、训练源码、QA输出或修改后的原evaluation入口。

本机没有执行服务器四进程并行正式任务。Linux Bash/tmux在服务器命令中执行`bash -n`和预检查后再启动。五次真实结果及其统计在等待用户执行反馈。
