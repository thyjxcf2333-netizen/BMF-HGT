# 实验复现与校验

分支 codex/phase-action-value，基线 769db936e024dfa77e96a3e9dc4cb5e1b01d6a94。原策略权重 [full.pt](../hgt_ppo/pilot/train/full.pt) 和 P1 代码未修改。详细配置见 [action_value.json](../../configs/action_value.json)，场景种子范围含首尾。环境 Python 3.12.14、PyTorch 2.7.1+cpu，单进程单线程，最多 10 个独立仿真进程。绘图用系统 Python、ReportLab、文泉驿微米黑、DejaVu Sans 和系统 Poppler。

| 实测代码 SHA | 工作 |
|---|---|
| f95114fa7cd73ddbb843b2ee9801452aad2d8ffe | 协议、P1 配对干预和标签生成 |
| 6110c8af7df1b72b316e5ca12acd2126063f0913 | 三种监督估值模型训练 |
| fc8b0a0c8236c8e556fa4ce2454c9716e2a02853 | 冻结权重，独立预测检验 |
| 8a47dc17749463df8470efc5b06c8fece940bb93 | 闭环比较 |
| 37e26fa0dbe19f4303fc8fb3e3c44b608921b34f | 闭环归档、回放审计、事后到达拆分 |

## 从头复现

在仓库根目录执行，使用新临时目录，不改原始数据。若换 Python 环境，先确认兼容 PyTorch 版本。各阶段会拒绝覆盖已有训练或评估目录。末尾逐项比较实际输出。运行清单中的提交号会随代码版本变化。

~~~bash
set -eo pipefail
source runs/legacy_20261217_01/env.sh
export ACTION_VALUE_OUT=$(mktemp -d)
for stage in collect learn evaluate closed audit partition
do
  "$PYTHON" -B -m "src.action_value.$stage" | tee "$ACTION_VALUE_OUT/$stage.log"
done
for name in holdout/predictions.csv holdout/metrics.csv closed/cases.csv closed/summary.csv alignment.csv release_split.csv
do
  cmp "$ACTION_VALUE_OUT/$name" "reports/action_value/$name"
done
echo "$ACTION_VALUE_OUT"
unset ACTION_VALUE_OUT
~~~

图表位于 [PDF](../../output/pdf/action-value.pdf) 和 figures 下。可在干净副本从已归档统计重新绘制。

~~~bash
/usr/bin/python3 -B -m src.action_value.figures
/usr/bin/pdftoppm -scale-to 1800 -png output/pdf/action-value.pdf reports/action_value/figures/page
~~~

## 核验与字段

在项目根目录执行 `sha256sum --quiet -c reports/action_value/SHA256SUMS`。需要重跑测试时，沿用上述环境并执行 `"$PYTHON" -B -m unittest discover -s tests -v`。

- [原始审计](audit.json)核对 48 条历史策略基轨迹、1,251 个替代动作后缀与共同前缀、128 个独立闭环回合，共 1,427 条完整轨迹和 91,328 次动作。原始 Simulator 重新计算合法动作、完成时刻、资源互斥、等待分量和总奖励。分支共用前缀不能作为独立统计样本。
- [测试日志](tests.log)记录 51 项测试，49 项通过，2 项 CUDA 测试跳过。新测试覆盖动作条件对照、未来到达与私有耗时扰动隔离、权重摘要、单例多方法决策与预测复现。
- 同一种子在临时目录从归档配对重新训练，三个模型的参数和四组标准化统计逐张量一致。独立检验预测与误差表、闭环逐例与汇总表四份 CSV 逐字节一致。复现实验未计为新实例。
- pairs 目录逐例记录 steps（时刻、订单、任务、节点、奖励），orders 为各单的流动时间、计算分配等待、计算上传后排队、制造等待、物流等待。branches 逐决策存合法候选，首项为本地。forks 中 null 表示复用基轨迹，其他对象包含从该步起的后缀与各单输出。targets 顺序见配置，等于各边缘分支减本地分支。
- [模型清单](models/metadata.json)记录 SHA、训练实例、均值及三份权重。模型文件为 [任务](models/local.pt)、[竞争](models/competition.pt)、[竞争与图](models/graph.pt)。复用 HGT 的 24 维任务、本地、边缘嵌入。可见前瞻只从公开观测建立预测分支，名义用时，保持历史策略贪心续策。
- holdout/predictions.csv 按 case、step、edge 唯一定位。truth 是事后真值。metrics.csv 的 lo、hi 为各方法 MAE 减零参照 MAE 的配对区间，local_lo、local_hi 为相对任务信息模型。closed/summary.csv 的 diff 是本行方法减 ref 的平均流动时间。各置信区间均为完整场景配对百分位重采样。辅助结果归因仅支持探索性判断。
