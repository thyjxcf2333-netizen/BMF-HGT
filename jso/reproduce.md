# JSO-PPO 小规模复现记录

本次执行日期为 2026-12-21。训练使用 Linux x86_64、Python 3.12.14、PyTorch 2.7.1+cpu、NumPy 2.4.6，CPU 单线程。精确搜索用 4 个进程，补充搜索通过 Python 3.10.12 运行。作图使用系统 Python 3.10.12、Matplotlib 3.5.1 和 Noto Sans CJK JP。应用模块位于 jso，未导入 P1。输入论文留在本机，复跑模拟不需要读取 PDF。

## Git 检查点

|版本|内容|
|---|---|
|ae5615f4b3097a44a10976848e1e1e877e29974b|原项目稳定起点|
|40be5762a9eb61966b3192592e794be69fdf7206|交接包预检、文献与配置|
|48f417ad85dbf248e938aa475d3e7662d47bb847|环境与基线、测试和冻结实例|
|5bc9e0be211e75a2e4bf6731d1cedc3a728d55ee|冒烟训练执行代码|
|04e434d8b58f25f24b8ada8e2e02d144859c6108|已通过冒烟，试训练执行版本|
|c1d4de9abb31863ae7ff1c9b1494fc153980a4e1|末轮权重归档，测试执行版本|
|13ff82d794a233d5852fcaf4f1c9d97db0d1ed69|首次配对测试及未解记录|
|99f853ffa818eb9c78248a864bceb89634994efd|补充成本最优性验证执行版本|
|333b1be624984cf8addbca19b05e3c5367c294d4|全部最终结果、测试及曲线|
|jso-ppo-pilot-v1|本轮验收报告和校验清单，仅表示试验归档|

执行记录中的 commit 指运行开始时的 HEAD，新增文件在以下一次提交归档。实例生成脚本随 48f417a 归档。模型权重与源码之间的 SHA-256 对应关系见 [pilot/pass.json](records/pilot/pass.json)。每个规模独立按 44401 初始化，实例种子如下。冒烟单独使用 410000–410004，正式训练重新初始化。

|任务数|训练|固定验证|一次性测试|
|---|---|---|---|
|10|100000–100063|200000–200004|300000–300009|
|15|101000–101063|201000–201004|301000–301009|

## 重跑

从仓库根目录运行，下列步骤不会覆盖原始输出。新环境将 BMF_PYTHON 指向装有上述 PyTorch 依赖的 Python。不可启用 Python 的 -O 模式，验收使用断言。

```bash
set -euo pipefail
sha256sum --quiet -c jso/SHA256SUMS
PYTHON="${BMF_PYTHON:-$HOME/VLM_MEC_Research/79E2A_phase0_fix/.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JSO_OUTPUT="$(mktemp -d)"
echo "$JSO_OUTPUT"
"$PYTHON" -B -m unittest discover -s jso/tests -t . -v
"$PYTHON" -B -m jso.common
"$PYTHON" -B -m jso.train smoke
"$PYTHON" -B -m jso.train pilot
"$PYTHON" -B -m jso.evaluate
/usr/bin/python3 -B -m jso.certify
"$PYTHON" -B -m jso.review
/usr/bin/python3 -B -m jso.figure
cmp jso/records/review/cases.csv "$JSO_OUTPUT/review/cases.csv"
cmp jso/records/review/paired.csv "$JSO_OUTPUT/review/paired.csv"
```

训练代码只接受已通过且配置与核心源码哈希一致的冒烟记录。测试前检查模型、配置和冻结实例。审查目录用所有可核验的精确解汇总，首次搜索的空白项保留在 evaluation。随机策略由实例编号和固定偏移确定。记录中的运行时间、HEAD、序列化文件的字节摘要可能随重跑环境变化。恢复本机备份可用 `git bundle verify runs/jso_backups/jso-ppo-pilot-v1.bundle`，再向空目录执行 `git clone -b phase-jso-ppo-reproduction runs/jso_backups/jso-ppo-pilot-v1.bundle 恢复目录`。
