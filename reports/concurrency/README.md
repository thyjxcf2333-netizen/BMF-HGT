# HC01 复核与复现

先看[分析报告](高并发实验分析报告.md)和[四项指标](metrics.csv)。[配对明细](paired_flow.csv)的 difference 为研究算法减参照算法，负数表示研究算法更快。[分批结果](flow_comparison.csv)的 reduction_pct 使用均值差除以参照均值，正数表示改善。diagnostics.csv 只用于验证负载和解释排队。

## 已保存的输入与输出

- [配置](../../configs/concurrency.json)与[生成程序](../../src/concurrency/scenario.py)以 4.4 C4 为模板，输入包括环境种子、订单数、边缘节点数和到达参数。每个回合的 signature 是 P1 场景表示的 SHA-256，包括未观察到的服务时间扰动，策略看不到这个摘要。
- pilot.tar.gz 保存标定表和五策略预验记录。fixed.tar.gz、expanded.tar.gz 分别保存首轮与第 6–10 个重点实例，带 replication 的归档为第 11–20 个重点实例。各包保留原始 JSON、日志和运行版本。校验命令为在本目录运行 `sha256sum -c SHA256SUMS`。
- 每组 CSV 一行对应一个回合，时间和内存单位为 ms/次与 MiB。原始 JSON 的 actions 各列为决策时刻、订单、计算任务、节点、步奖励、决策秒数、当时活动单数。flows 按订单存流动时间。timeline 为事件时刻及该刻事件处理后的活动单数。parts 为调试计时，model 为权重摘要。
- 在项目根目录运行 `python3 -B -m src.concurrency.aggregate` 可从已入库 CSV 重新核对配对关系并汇总。全历史复核需要将各数据包解开到空的 runs/hc01 下，恢复以下权重，再按组运行 `python3 -B -m src.concurrency.check fixed` 等。复核只重放动作，不重新推理。
- 此次复用 [4.4 的权重及备份](../../VERSION_HISTORY.md)，两个模型均为 44401。各文件 SHA-256 如下。

```text
ddb291862398b094a8448a29400b2dac5a8dcb5273146c0fc7e1081167dac415  runs/phase44/444/bmf/last.pt
08ec417edab5bae38a726d9c5074dcac538a2fd23050bb8920880a453328cc5c  runs/phase44/445/ppo/last.pt
```

## 在干净副本重新运行

使用 Python 3.10.12、PyTorch 2.10.0 CPU 推理。原始环境的 python 在 /home/tuf/VLM_MEC_Research/VLM_MEC_Profiling/.venv/bin 下。恢复两个模型文件，在新副本根目录执行以下命令。已有结果应留在原目录。完整在线时延与内存受主机负载和运行时影响。

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p runs/hc01
python -m src.concurrency.pilot
python -c 'from src.concurrency.pilot import refine, sizes, confirm; refine(); sizes(); confirm()'
python -m src.concurrency.run verify | tee runs/hc01/verify.log
for group in fixed fixed_extra fixed_replication expanded expanded_extra expanded_replication
do
  python -m src.concurrency.run "$group" | tee "runs/hc01/$group.log"
done
for group in fixed fixed_replication expanded expanded_replication
do
  bash scripts/hc_archive.sh "$group"
done
python -m src.concurrency.aggregate
python -m src.concurrency.uncertainty
```

每次运行由 P1 自带审计检查依赖、资源互斥和流动时间。check 模块使用原版 Simulator 回放全历史，重算所有流动时间与吞吐率，核对活动曲线、动作、奖励、时间均值和权重摘要。另用 510007 将第 50 刻及以后的订单推迟 999 刻，核对两种资源组的 FCFS 和动态 HEFT 在第 50 刻前的观测与动作保持一致。
