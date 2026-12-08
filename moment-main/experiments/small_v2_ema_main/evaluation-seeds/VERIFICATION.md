# 验证记录 — 2026-12-06

最终完整自动化检查35项通过，耗时13.348秒，日志为本机work/ema_main_multiseed/qa/all_tests.log。以下只描述本机验证的范围。

本机检查范围：种子13保持原moment-small-main任务设置；种子13/14确实进入预测头初始化、dropout和LP数据顺序；分类CV保持不洗牌；zero-shot不额外拟合。种子隔离会进入runidentity、config和提交绑定，目录各自独立。

CSV字段逐项与moment-small-main对照。下游classification.py、forecast.py、reconstruction.py、neural.py、collect.py在统一Windows/Linux换行符后与其原文件逐字节相同。生产计划仍为9组、21项，每组内部串行；预测5epoch、异常LP10epoch。新增汇总不修改每种子三个原始结果文件。

控制器测试包含五个真实轻量进程同时存活、失败隔离、不自动重试、只清理自有进程；产物验证区分进程成功与任务指标完整。all和collect都要求本次五个进程成功，并重新核验任务提交，旧完成快照不能掩盖本次失败。聚合测试覆盖105任务、375指标行、样本标准差ddof=1、缺种子不报告正式均值、空Keogh保持空、错checkpoint/缓存/视图/重复指标/CSV与summary不符等拒绝路径。

真实173,842,248参数Main+EMA+MoE模型集成检查复用随机QA checkpoint和合成缓存。种子13、14各完成ETTh1 H96、三个分类、135异常zero-shot及LP，共各6项主任务/21条指标，并各重跑一次。跨种子预测头SHA和预测指标不同；固定SVM和zero-shot相同；同种子所有已提交任务复用，jobs目录文件SHA未变化。异常任务seed视图绑定和collector核验通过。

上述集成仅在QA进程把LP缩短至1epoch，没有正式预训练或正式性能指标。独立记录保存在本机work/ema_main_multiseed/qa/，不打包QA缓存、随机权重、运行记录。

ZIP只包含experiments/small_v2_ema_main/evaluation-seeds；校验所有成员路径、内容、CRC、Python AST、Linux LF和固定异常指标SHA。训练模型、源码、旧evaluation、环境、缓存及既有结果不进入本次增量包。

尚待用户服务器执行：Linux Bash/tmux、POSIX文件描述符继承锁，以及真实A800上五个模型的并行运行。检查通过不代表这105项正式测试已运行。服务器先前日志明确显示软件热限频；本次没有改变功率、温控或并发设置。
