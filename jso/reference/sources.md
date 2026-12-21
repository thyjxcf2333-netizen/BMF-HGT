# 资料核查 · 2026-12-21

- 交接包 SHA-256 为 `6b6c8abf9d81849a5cdd364dca2c4f91834915be7a9550e48719aa6a79e343e8`。输入留在本机 `runs/jso_input/JSO-PPO_handoff`。已核对任务书、实现规格、配置、[预检记录](../records/preflight.log)和 [Wei 等论文](https://www.sciencedirect.com/science/article/abs/pii/S1570870525003592) PDF 第 3–12 页。第 13 页声明数据可按请求提供。按论文题名、JSO-PPO、Wei 和文章编号组合检索 ScienceDirect、网页索引中的 GitHub、Zenodo 和 Mendeley Data，未核实到本论文的官方代码和数据，未联系作者。
- [文献 22](https://ieeexplore.ieee.org/abstract/document/9627763) 的 [DRLTO 工程](https://github.com/linkpark/RLTaskOffloading) 采用 TensorFlow 1.x。不能从这份仓库推定 JSO-PPO 作者所用图参数。[文献 31](https://doi.org/10.1007/s11227-025-07009-z) 是车辆通信卸载，检索题名与 PPO-CO、GitHub 未确认原文第 6.2 节所述改写版。两者均未作为已复现基线。
- 原库 src/rl.py 的 gae 未折扣，src/hgt_ppo/experiment.py 采用 P1 缩放、联合分类与 clip。仅沿用轨迹存储和掩码复用思路，不导入旧环境、算法或权重。
- 表 4 已逐行核对。图 3 的低中高负载依次为 (UE,ES,每用户任务数)=(4,3,15)、(12,3,25)、(20,2,35)，横轴至 1000 episodes。图 4–5 与表 4 同任务数，图 6–8 固定 3 ES、25 任务，UE 取 4/8/12/16/20，图 9–11 固定 12 UE、25 任务，ES 取 1 至 5。
- 预验收决定只运行约定的 10/15 诊断。全部任务在 1.2 GHz 单核串行时，按每任务至少 10⁸ cycles，Local 至少为 833.33/1250 ms，已高于表 4 的 602.62/877.87 ms。式 (2) 还给出 21.6 W 的本地运行功率。保留表 2 和表 4 原值。未解释冲突前不进入扩大实验。
