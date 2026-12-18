# 阶段 4.4

使用原 P1 的正式模式。数据、模型与日志按阶段存放在 runs/phase44，独立归档在 runs/phase44_backups。阶段编号 441 至 448 与版本表对应。所有场景为合成输入。Python 3.10、PyTorch 2.10、NumPy，CPU 单线程每进程。主程序均从仓库根目录以 python -B -m src.phase44.模块 运行。

## 复核归档

当前运行目录已封存。先按 [VERSION_HISTORY.md](../../VERSION_HISTORY.md) 在单独的恢复目录展开备份，避免覆盖历史结果。只校验已有输出时，可在当前项目根目录运行以下只读命令。

```bash
set -e
for d in runs/phase44/44{1..8}; do (cd "$d" && sha256sum --quiet -c SHA256SUMS); done
(cd runs/phase44 && sha256sum --quiet -c ../../reports/phase44/weights.sha256)
python3 -B -m src.phase44.replay
```

## 从头复现

使用独立的项目副本，确保 runs/phase44 尚不存在。历史核验和首次分歧需要本机原始 P3-001 文件，另需原 V2.1 资料包和 P0 至 P2 历史运行记录。主代码位于 [src/phase44](../../src/phase44)。使用本地 Python 3.10.12、NumPy、PyTorch 2.10.0+cu128，只使用 CPU。可用 BMF_PYTHON 指定解释器。绘图另需 Matplotlib、NumPy 与 Noto Sans CJK 字体。运行产生的逐动作 JSON、逐步奖励和每单时间保留在 runs/phase44，汇总表输出到 reports/phase44。

```bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${BMF_PYTHON:-python3}"
test ! -e runs/phase44
"$py" -B -m unittest discover -v
"$py" -B -m src.phase44.audit
"$py" -B -m src.phase44.history
for part in parity first stress; do "$py" -B -m src.phase44.matrix "$part"; done
"$py" -B -m src.phase44.matrix focus --workers 12
"$py" -B -m src.phase44.aggregate
"$py" -B -m src.phase44.longterm
"$py" -B -m src.phase44.network
"$py" -B -m src.phase44.labels
"$py" -B -m src.phase44.supervised
"$py" -B -m src.phase44.evaluate 444
"$py" -B -m src.phase44.reinforce ppo
"$py" -B -m src.phase44.evaluate 445
"$py" -B -m src.phase44.check_rl ppo
"$py" -B -m src.phase44.reinforce ddqn
"$py" -B -m src.phase44.evaluate 446
"$py" -B -m src.phase44.check_rl ddqn
"$py" -B -m src.phase44.search
for part in verify main mechanism stress; do "$py" -B -m src.phase44.online "$part"; done
"$py" -B -m src.phase44.results
"$py" -B -m src.phase44.profile
"$py" -B -m src.phase44.replay
python3 -B -m src.phase44.figure
```

原始三份实验配置为 [scenarios.json](scenarios.json)、[learning.json](learning.json)、[search.json](search.json)，大规模验证方法和并行度见 [large.json](large.json)。进程数与系统负载影响计时。每个已有大规模回合按场景、方法和种子独立保存，可在同代码、配置、权重的未封存副本中恢复中断的回合组。修改配置后务必另建输出副本，避免误用缓存。

原实验各阶段的源码摘要按运行时文件集记录，src.phase44.provenance 专用于原始档案的版本映射。复现实验的文件集合可能多出后续阶段脚本。训练使用单种子，不能通过改变种子挑选结果。精确复查原权重应使用备份与摘要，重新训练时的运行环境和序列化版本可能影响浮点末位及文件字节。
