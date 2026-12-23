# G0–G1 审查记录 · M0 · 2026-12-23

## C1 范围与顺序

BMF-HGT GitHub main 与起点 codex/decision-information、decision-information-v1 均为 532a5e66dfd93e7e2e7f93ebfe339e9ca7a1bb97。工作树干净，无远端差异。预备完整 bundle 已验证。当前问题是任务和节点可否一起提前选对。上游最紧迫的证据缺口为 S02/S05，扩大候选集得到的事后收益未证明可通过公开信息实现。先核验实现、再回放旧配对、最后独立验证。保留 P1、规则、奖励、历史算法数据及负结果。限 M0 与 M1，预算及门槛见[预登记](protocol.md)。不授权 M2/M3、RL 训练或 100 单实验。

## C2 实际材料与限制

|ID|版本与证据定位|审查结果与边界|
|---|---|---|
|E0|交接包 SHA-256 ee532fd7b7002a6cdcc457583bbb79583ed54bc4fe8d34d87d1129a9651d163e|按 00 执行入口、01 研究现状、02 执行方案及 V3.1 合订本 00–06 全文阅读。手册为项目规范。原包在本地解压，未将交接文件作为代码发布|
|E1|README、AGENTS、RESEARCH_PROGRESS 与 VERSION_HISTORY 最新条目、git log、origin/main|仿真目标与历史版本明确。缺现场订单、部署 SLA、真实数据校准、已确认创新差距和目标期刊。当前结论限于合成机制，不作原创性判定|
|E2|src/env/model.py Plant.nodes/timing，engine.py Observation.actions、_event、_dispatch、step、_advance、predict，audit.py audit|非抢占事件驱动。分配时 CPU 必须空闲，上传不预占，按到达计算端的时刻排队。传输可重叠。设备绑定工位，物流自动分配。无权改模型|
|E3|src/phase44/common.py scene(C4)、src/concurrency/scenario.py generate、dispatch.py Dispatch、eft_study/base.py plan|先按 ready、订单到达、订单号、任务号确定可执行任务，再按上传、此前排队、标称计算和下载的预计完成时刻选节点，平局取节点编号。8 本地、2 异构边缘、8 设备、2 AGV，4 计算、2 制造、1 运输。中间两次变换边缘资格不同|
|E4|reports/action_value/README，eft_study/README，arrival_cf/README 与 decision_info/README、protocol、records/{gate.json,replay.log,space.csv,opportunities.csv,joint.csv.gz}|旧动作价值预测未稳定改善，EFT 全量可见前瞻有收益，选择触发未通过。历史到达使收益 MAE 增 9.8%。上阶段 G4 对 G2 误差增 1.18%，闭环慢 0.73%。旧 43 例只供探索|
|E5|jso_node/README、records/summary.csv，jso_p1_v1/README，jso_p1_v2/loss.py terms、README 与 records/summary.csv|V1-C 固定本地优先退化。V2-B 配对完整回报从 36.6660 降至 35.7383，FCFS＋EFT 为 35.2461。历史单训练种子、不同实例，不拼接成新对照。未重训或重算模型权重|
|E6|decision_info、arrival_cf、eft_study、jso_node、jso_p1_v2 的 SHA256SUMS|原始资料与本地校验值一致。只核对与本次问题相关的报告、实现、摘要及证据，无外部文献检索或正式 RL 验证|

## C3 分项审查

|项|结论及证据|下游影响、优先级与处置|
|---|---|---|
|S01 工程问题|合成范围通过，现场待验证 E1–3|P1 仅研究平均订单流动时间，部署需现场补证|
|S02 工程机制|待验证 E2–4|P1 区分排队传导和候选数量，需 E11 干预|
|S03 科学问题|可证伪性通过，文献差距待验证 E0/1|P1 只问公开信息可否提前兑现收益，不主张创新|
|S04 数学模型|代码口径通过 E2/3|P0 检查任务父节点全部结束、节点资格、非重叠与时间积分，E10 不一致即停止|
|S05 RL 适用性|待验证 E4/5|P1 在线增量空间不明，先做 E12–13，不启动 RL|
|S06 基础算法|历史对照保留 E3/5|P2 离散组合、部分可观测、变步长。已有掩码和强规则，未证明更换算法必要|
|S07 机制设计|原信息增强未通过 E4|P1 停止原路线，仅复用可见规则作探针|
|S08 代码|静态审查通过 E2/3，动态复核列为前置|P0 E10 检查精确基线、掩码和回报，失败停止|
|S09 实验设计|旧数据只探索 E4|P0 新划分、匹配成本和额外候选数，签名重复停止|
|S10 结果|旧回放与门槛可查 E4/6|P1 768 状态不独立，按完整编号配对验证|
|S11 历史优化|保留负结果 E4/5|P2 不重复反事实优势、模拟未来或堆叠特征|
|S12 创新证据|尚未开展 E1|P1 未获工程和独立在线支持前冻结主张|

G0 材料足以进行限定诊断。G1 未见已确认基础错误，允许先做 E10，动态复核必须通过才进入其余 M1。技术库为候选，不因存在关联自动选型。G2 待下表独立检验，G3–G5 未启动。
