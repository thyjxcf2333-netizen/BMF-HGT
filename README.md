# BMF-HGT 计算卸载与制造反馈研究

[研究进度](RESEARCH_PROGRESS.md) · [版本与恢复记录](VERSION_HISTORY.md) · [实验配置](configs/) · [算法源码](src/) · [实验报告](reports/)

在 GitHub 查看 `main` 获取最新完成阶段。点击 **Code → Download ZIP** 下载该分支的完整文件快照。需要查看修改内容时打开 **Commits**，需要历史版本时可切换阶段分支或标签。`master` 保留 P3 基线。

| 研究阶段 | 主要结果 |
|---|---|
| 可见订单前瞻 | [在线决策效率](reports/lookahead/在线决策效率分析报告.md) · [预算对比图](reports/lookahead/budget.png) · [复现实验](reports/lookahead/reproduce.md) |
| 动作价值与竞争反馈 | [反事实分析](reports/action_value/README.md) · [PDF](output/pdf/action-value.pdf) |
| HGT-PPO | [联合决策](reports/hgt_ppo/README.md) · [策略更新诊断](reports/ppo_diagnosis/策略更新机制诊断报告.md) |
| 高并发及阶段 4.4 | [高并发实验](reports/concurrency/高并发实验分析报告.md) · [机制验证](reports/phase44/阶段4.4实验分析报告.md) |

仓库保留已纳入 Git 的代码、配置、报告、数据和权重。下载的 ZIP 不含 Git 历史、本地 `runs/` 全量运行目录和被忽略的原始资料。复现实验前请核对相应报告中的依赖和权重说明。

### 阶段发布

本地完成实验、更新研究进度并提交后，运行 `bash scripts/push_stage.sh`。已有阶段标签可追加在命令后。脚本依赖已登录的 GitHub CLI 和具备推送权限的 Git 凭据，检查私有可见性后将当前阶段分支与 `main` 一起推送并核对提交。发生分歧时停止，保留两端历史。

## 正式仿真环境（P1）

在项目根目录运行，正式引擎仅依赖 Python 3.10 及以上版本的标准库。单元测试中的旧版对照另需 NumPy。运行命令如下。

```bash
python3 -B -m unittest discover -v
python3 -B -m src.env
```

默认读取 [configs/p1.json](configs/p1.json)，在 runs 下按时间新建目录。可传入 `--config 路径 --out 新目录`。已存在的输出目录不会被覆盖。每次运行保留配置、源码校验值与汇总表，按规模、工位数、负载和种子分别输出逐任务轨迹和决策日志。全部回合通过检查后生成 SUCCESS。验收结果见 [RESEARCH_PROGRESS.md](RESEARCH_PROGRESS.md)。

## 供策略和后续图模型调用

```python
from src.env import Simulator, synthetic, rollout, shortest
from src.env.audit import audit

env = Simulator(synthetic(30, 8, seed=17101, load=100))
obs = env.observe()
actions = tuple(obs.actions())
predicted_flow, predicted_tasks = rollout(obs, actions[0], shortest)
while not env.done:
    obs, reward, done = env.step(shortest(obs))
audit(env)
print(env.mean_flow, env.total_reward)
```

- 策略只接收不可变的 `obs`。它包含已到达订单、任务依赖、名义工作量、资源参数及已发生的时间戳。尚未发生的时间戳为 None。动作是（订单 ID，任务索引，计算节点 ID）。`obs.action_mask(candidates)` 按给定顺序返回布尔值。节点从 0 开始，先本地后边缘，制造设备和 AGV 各自独立编号。
- `Task.parents` 使用本订单内拓扑排序后的前驱索引。默认工艺为 C1 → 并行 M1 和 L1 → C2 → M2。支持多根、多终点及分支合并。每个订单关联一个工位。本地节点始终兼容，`edges` 指定候选边缘节点的相对索引。安全关键任务由建模者设置 `local_only=True`，默认合成路线只包含可卸载计算，不代表现场工艺。
- `Simulator.predict(obs)` 只重建已到达订单。默认按名义时长预测，已运行超过名义时长的任务至少再运行一刻。`rollout` 先执行给定动作，再调用同一后续策略，返回可见订单的预测平均流动时间与任务轨迹。需要随机预测时，可传入按 obs.orders 与任务索引排列的独立预测倍率表 `scale`，同一状态的所有动作共享该表。请勿将实际场景表或真实种子传入策略。
- `private_scenario.json` 是事后审计用的完整外生输入，包含未到达订单与实际时长扰动。不要将该文件或引擎内部事件队列作为特征。各方法使用同一份场景，扰动按任务绑定，不随动作顺序改变。

## 时间与资源约定

- 整数时间刻，区间左闭右开。每次先处理同一时刻全部到达、上传完成、执行完成和结果返回，再释放前驱已完成的任务，分派已排队的工作，最后提供计算决策。允许同刻连续分配，不主动等待。一个订单的所有任务返回后才计为完成。
- 只允许选择当前空闲且兼容的处理器。远端上下行各耗时为固定延迟加数据量除以固定速率向上取整。本地耗时为零。同一处理器可以有多个在途请求，链路独立，不模拟带宽竞争。上传不预占 CPU，上传完成后按完成时刻、订单 ID、任务索引排队。处理器只在 start 至 end 被占用，下载期间可继续服务。名义执行时间为准备开销加工作量除以速度向上取整。实际服务时长按千分倍率四舍五入，至少一刻。
- 制造与物流按就绪时刻、订单 ID、任务索引排序，AGV 优先选空闲最久的车辆，再按编号。不可抢占。旧模式 `Simulator(legacy(reference))` 复用事件引擎，但按首个计算结果时刻排序并将边缘通信合并进占用时间。正式与旧版数据分开统计。
- 任务记录依次为 ready 就绪、assigned 分配、uploaded 上传结束、start 开始执行、end 释放资源、done 结果可用。制造和物流的 assigned 与 uploaded 等于 start。主指标是所有订单从到达至完成的平均时间，奖励是活跃订单数对时间积分的负值。首个动作前的成本计入首次返回，最后一次分配后模拟至全部完成。纯物理任务可在初始化时完成，此时读取 total_reward。
- 默认合成到达时刻独立均匀抽取后向下取整，窗口长度为订单数乘 100 再除以 load。45、100、250 表示平均每刻约 0.45、1、2.5 单。jitter=150 表示实际服务时长的倍率从 850 至 1150 千分数均匀抽取。每工位一台本地 CPU 和一台制造设备，默认边缘 CPU 数和车辆数各为工位数除以 4 向下取整且至少 1。可在 parameters 中配置 edges 和 agvs。不同规模资源数量也在变化。

## 独立核对旧版轨迹

单元测试直接核对 probe4343 的动作、决策时刻和任务完成时刻。另有独立检查使用历史 Numba 引擎 probe4351。以下命令使用本机 P0 环境，也可用已安装 NumPy、pandas、Numba 的 Python 直接运行最后一行。

```bash
source runs/legacy_20261217_01/env.sh
"$PYTHON" -B -m tests.compare_legacy
```

## P2 异构图模型

在项目根目录运行以下命令。使用 Python 3.10 以上、PyTorch 2.x 和 NumPy。本机脚本优先用 BMF_PYTHON 指定的解释器，然后检查系统 Python，最后尝试 P0 运行环境。仅运行 P1 可继续使用原来的标准库接口。

```bash
bash p2.sh test
bash p2.sh
```

第二条命令按 [P2 配置](configs/p2.json) 在新的 runs/p2_时间戳 目录内生成小批量诊断和三个完整回合。可用 `--config 路径 --out 新目录 --device cuda` 指定参数。使用 CUDA 时请将 BMF_PYTHON 设为可见 GPU 的 PyTorch 解释器。默认 CPU 单线程。已有目录不会被覆盖。首次验收结果见 [研究记录](RESEARCH_PROGRESS.md#p2-001)。

### 模型接口

```python
import torch
from src.env import Simulator, synthetic
from src.graph import build, shortlist
from src.models import BMFHGT

obs = Simulator(synthetic(30, 8, 27201)).observe()
graph = build(obs, shortlist(obs, limit=8))
saved = torch.load("runs/p2_001/p2_smoke.pt", map_location="cpu", weights_only=True)
model = BMFHGT(**saved["config"]["model"]).eval()
model.load_state_dict(saved["model"])
with torch.inference_mode():
    output = model(graph)
    candidates = [graph.actions[i] for i in output.topk(2).tolist()]
print(candidates)
```

- `build(obs)` 保留所有合法动作。传入显式候选时保留其顺序，对不可行项保留位置并将 scores 和 logits 设为负无穷。禁止重复动作。没有合法候选时 topk 返回空索引，此时不要对整个 logits 做 softmax。验收用 shortlist 优先保留名义上传、执行和下载总时间最短的动作，平局按动作编号。单候选直接执行。
- `model([g1,g2])` 以互不连通的图做一次共享编码，按图返回输出。也可先调用 `h, = model.encode([graph])`，再调用 `model.score(graph,h)`。候选变化时仅在观测与节点编号完全一致的条件下复用 h。GPU 运行需将模型和图一并迁移到同一设备。
- `scores` 是未中心化的动作收益分数，越大越好。在同状态内减均值后与反事实相对收益对齐。`logits` 是独立策略头，`state_value` 是标量状态价值头。两者在 P2 仅检查了梯度和数值，未参与小批量价值拟合。P2 的样例权重不宜用于生产决策或正式算法比较。
- `direction` 支持 both、forward、reverse、none，控制动作残差的传播方向。none 保留查询与全图交叉注意力。`edge_features=false` 关闭关系注意力中的机制特征项，保留关系类型与节点、动作特征。消融效果需要后续按相同预算分别训练。

### 图和消息传播

计算任务、制造任务、物流任务及三类对应资源分别使用类型编码。节点特征共 16 维，含可见任务状态、名义工时、资源能力与排队信息。前向关系包含 9 种任务前序、3 种兼容和 3 种实际占用，反向边各有独立类型。共预留 30 种有向关系。共享资源以节点连接。8 维边特征包含名义通信和执行时间、等待差、队列或前驱状态。10 维动作特征含上传、执行、下载、排队、相对本地执行的局部启动收益、后续名义路径等。局部启动收益取直接后继中的最大值，仅为近似特征。

共享编码器按节点类型投影 Q/K/V、按关系与头映射键和值，使用稀疏边索引按目标节点归一化，再经过类型输出投影、残差、归一化和前馈层。动作分支为每个候选仅向任务和 CPU 端点注入标记。注意力使用共享表示和动作残差，值投影只使用残差。正向、反向消息各自归一化，门控融合后累加。最后由动作查询对全图条件表示做交叉注意力读出。按图、按候选块处理，默认每块最多 8 个动作。

### 复核已保存的回合

```bash
source runs/legacy_20261217_01/env.sh
"$PYTHON" -B -m tests.check_p2 runs/p2_001
(cd runs/p2_001 && sha256sum -c SHA256SUMS)
```

使用 CUDA 版解释器执行 `python -m tests.check_p2 runs/p2_001 --cuda` 可追加 CPU/GPU 对照。回放核对每步合法候选、排序、已记录的前瞻成本所对应的决策、奖励及任务轨迹。各回合从有多个候选的决策中取首、中、末各一个状态重新评分。

## P3 反事实训练与强化学习对照

本轮结果见 [P3-001 验证报告](reports/P3-001.md)、[性能图](reports/p3_001/validation.png) 和 [进度记录](RESEARCH_PROGRESS.md#p3-001)。原始数据、训练日志、验证轨迹和权重保存在本机 `runs/p3_001/`。测试集只登记实例编号。

### 查看和核验已有结果

在项目根目录执行。报告脚本仅需 Python 3.10+ 标准库。绘图使用 Matplotlib 和 Noto Sans CJK，可用 `--font` 指定其他中文字体文件。回放需要 PyTorch 和 NumPy。

```bash
python3 scripts/p3_report.py runs/p3_001
python3 scripts/p3_plot.py runs/p3_001/report
(cd runs/p3_001 && sha256sum -c ../../reports/p3_001/checkpoints.sha256)
python3 -B -m tests.check_p3 runs/p3_001
```

- `report/summary.csv` 给出完整回合平均流动时间，越低越好。增益百分比以同类规则为基准，正值表示耗时降低。置信区间按实例重采样，单位为时间刻。种子间波动另列。
- `by_seed.csv` 和 `paired.csv` 可分别查看每个训练种子和每个验证实例的结果。`ranking.csv` 是 L0 验证集选轮后的离线排序表现，`first_difference.csv` 记录两个 Top-2 策略首次分歧时的预测收益和最终整回合收益。
- `rl_progress.csv`、`rl_budget.csv` 给出强化学习的验证曲线、环境交互、模型生成经验、更新次数与计时。`data.csv` 汇总数据覆盖范围。原始曲线见每个方法目录的 `curve.jsonl`。
- 训练期间可在所有 L0 回合验证完成后指定 `--partial` 查看已完成的强化学习分支，结果只写入 `interim/`，各方法种子数可能不同。
- 回放检查在 CPU 上读取每个方法的最佳和最后权重，重放验证动作、奖励与完成时间，从每个模型回合中抽查首、中、末多候选状态的分数。单元测试继续使用 `bash p2.sh test`。

### 复现实验

使用已安装 PyTorch、NumPy 的 Python 解释器。下例按原始 [数据划分](configs/p3_data.json) 和 [训练配置](configs/p3.json) 在新目录顺序运行，L0 批大小 32，强化学习批大小 64。Linux 监控程序在启动时检查 6 GiB 可用内存余量，运行时若低于 3 GiB 仅停止该子进程。CUDA 限制每个训练进程的分配器使用设备总显存的 42%。无 GPU 可将设备改为 `cpu`。

```bash
set -e
PYTHON="${BMF_PYTHON:-python3}"
run="runs/p3_$(date +%Y%m%d_%H%M%S)"
device=cuda:0
seeds=(301 302 303 304 305)
mkdir "$run"
"$PYTHON" -B -m src.data.counterfactual --out "$run/data" --workers 8 > "$run/generate.log" 2>&1
"$PYTHON" -B -m src.memory_guard "$run/train_memory.csv" src.train --root "$run" --device "$device" > "$run/train.log" 2>&1
"$PYTHON" -B -m src.memory_guard "$run/eval_memory.csv" src.evaluate --root "$run" --device "$device" --seeds "${seeds[@]}" > "$run/eval.log" 2>&1
"$PYTHON" -B -m src.memory_guard "$run/rl_memory.csv" src.rl --root "$run" --device "$device" --seeds "${seeds[@]}" > "$run/rl.log" 2>&1
python3 scripts/p3_report.py "$run"
```

恢复时指向原运行目录，沿用原源码、配置、数据和设备，只重启中断的步骤。另取新的内存记录文件和日志名，给 `src.train` 或 `src.rl` 加 `--resume`，可用 `--seeds` 指定未完成种子。L0 每轮保存，强化学习在第 1、8、16 轮验证并保存，恢复时会重做上次检查点之后的训练。评估程序自动跳过已有汇总的回合组。已完成数据生成后请保留原始 `data/index.json`，重新生成会改变计时与文件摘要。
