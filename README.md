# BMF-HGT 正式仿真环境（P1）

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
