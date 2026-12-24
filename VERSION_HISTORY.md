# 版本与恢复记录

基线分支 master 保留在 p3-training-v1，提交 5fc39089660e67cc709e285e54dce4d41caf2ba4。本轮独立分支 phase-4.4-large-scale。既有标签 baseline-v2.1、p1-simulator-v1、p2-hgt-v1、p3-training-v1 均保留。代码从对应阶段标签新建恢复分支，运行记录见下表。归档在同机独立目录，未做异地推送。先验证 tar 文件摘要，在空目录解包，进入对应阶段目录运行 sha256sum -c SHA256SUMS。每个归档所列 HEAD 是封存前的版本，若运行时有未提交源码则以下文的阶段标签及运行清单为准。

| 阶段 | 封存前 HEAD | 运行目录 | 本地备份 | SHA-256 |
|---|---|---|---|---|
| 441 | `5fc39089660e67cc709e285e54dce4d41caf2ba4` | [原始数据](runs/phase44/441) | `runs/phase44_backups/441-v1.tar` | `4a11c260cdd625c709fb3b848fb209bc0b61d91d2e4a1d858ef8ce16528b259b` |
| 442 | `4d66e1f0e35ffa66e74253982c9b930bdbecc50f` | [原始数据](runs/phase44/442) | `runs/phase44_backups/442-v1.tar` | `f0f957f5dbd8a994e15773b44c90ec85de8c5a3d947ba052a7f1e154c743fe31` |
| 443 | `d7aad498f3afd66643fa70157664ec547147bc6d` | [原始数据](runs/phase44/443) | `runs/phase44_backups/443-v1.tar` | `aaad3b4a9832a7abde9d1ba5373b51110068377a7e8f96b68cbf2941589df1d2` |
| 444 | `74d670dc38ac0b93c892bee2ceabeba31e4687c7` | [原始数据](runs/phase44/444) | `runs/phase44_backups/444-v1.tar` | `2cc5d682043ae583d2ef7212aca650f42f960fec3adbcbdf2797fe3edec3c0fc` |
| 445 | `48736de4c8e9570d6ab97da076e4376e173c1529` | [原始数据](runs/phase44/445) | `runs/phase44_backups/445-v1.tar` | `e5b53e54fd69fbc0dc4fe81373a8d3c27e09a9a544fb64c3cfb0ff0a671040b9` |
| 446 | `6a12d31df84b9fc122b9d88350e4f05a95b092dc` | [原始数据](runs/phase44/446) | `runs/phase44_backups/446-v1.tar` | `8f62134c210ce147ad9cd61b1da1eca6650f21494a1471bfafc35ea3223e56b3` |
| 447 | `abb0eff920622fda22e04794b6be563e07d2608a` | [原始数据](runs/phase44/447) | `runs/phase44_backups/447-v1.tar` | `625785a420c204ab20e3f891b11fd4a92fb29cabe52e31d6c053c9f55805d980` |
| 448 | `fb69044f97575f4ab503e99a35c219456ec66d0d` | [原始数据](runs/phase44/448) | `runs/phase44_backups/448-v1.tar` | `94ed43114f2393d0f997f74e3f9710dbba7aeb05c6760797af650d7e1d01a12c` |

## 实验与代码的对应关系

| 阶段 | 恢复标签 / 提交 | 主要内容 |
|---|---|---|
| 441 | phase-441-audit · 4d1d9d4eb6d8ab113de6c3846161e84bdf952414 | P1 核验和历史结果复算 |
| 442 | phase-442-complexity · d7aad498f3afd66643fa70157664ec547147bc6d | 场景代码检查点 4d66e1f，标签另含矩阵统计 |
| 443 | phase-443-longterm · 74d670dc38ac0b93c892bee2ceabeba31e4687c7 | 516 条分歧干预分支 |
| 444 | phase-444-hgt · 48736de4c8e9570d6ab97da076e4376e173c1529 | 四种网络及 BMF 叶值 |
| 445 | phase-445-ppo · 6a12d31df84b9fc122b9d88350e4f05a95b092dc | 预训练 PPO |
| 446 | phase-446-ddqn · abb0eff920622fda22e04794b6be563e07d2608a | 同交互量 DDQN |
| 447 | phase-447-mcts · 16ad5072aaf6742325bdbce6ba6cdee8258cf532 | 6 种搜索配置 |
| 448 | phase-448-final · 实测代码 fb69044f97575f4ab503e99a35c219456ec66d0d | 完整矩阵、复核与效率分析，最终标签另含综合报告和绘图脚本 |

数据与训练均按 [实验配置](configs/phase44/README.md) 和阶段标签恢复。权重及检查点逐文件对应 [models.csv](reports/phase44/models.csv) 和 [weights.sha256](reports/phase44/weights.sha256)。实验期间先记录 HEAD 和运行文件摘要，后提交结果，故部分 run 元数据中的 HEAD 是上一阶段。阶段 442 至 448 的运行文件摘要已逐项对照相应提交的 Git 对象，[复核日志](runs/phase44/448/provenance.log) 已归档。运行 `git rev-parse 'phase-448-final^{commit}'` 可解析含本清单的最终交付提交。

仅在本机保存。建议在另一存储介质上另存完整 Git 库、八份 tar、原始 P3-001 及历史资料，以便主机失效时恢复。项目未设置远程仓库，未向外传输。

最终复核命令为 `python3 -B -m src.phase44.verify_backups`。该命令独立读取八个 tar 归档中的校验表与全部 2,499 个数据文件，并同本机原始数据逐一比对，不覆盖任何运行结果。

## HC01 · phase-high-concurrency

基线为 phase-448-final（724da72f8109e77bb3c5dfa668cfd3eb7365e13b）。标定与五策略预实验在该基线上开发，脚本与结果同次入库。未改 P1、4.4 代码和权重。

- 188e3212213139c7411541353165c9abd564dd50 为标定检查点与固定组前 125 回合运行版本。原始回合与元数据见 reports/concurrency/fixed.tar.gz。
- 1c92c58ff1354dfc97e2abfd07e0861b875d0596 保存固定资源首批数据和全历史复核程序。为检验小幅差距的稳定性，追加种子 520011–520020，统一用于两组，不改模型、到达参数或判定口径。
- dc02baaff29ba6c767be2c9230fc305204bbe29a 是固定组后 10 对的运行版本。原始数据在 reports/concurrency/fixed_replication.tar.gz。
- 503818c13c33aad3ccc236e49449dc2bbfe77db7 保存固定组全部结果，为扩容组 175 回合的运行版本。原始数据见 reports/concurrency/expanded.tar.gz 和 expanded_replication.tar.gz。运行元数据中包含各自 SHA 与完整配置。五策略预验的元数据记录开发时的父提交，重放用 188e321 的代码。
- 57036aa2fff934f7eab6ab424260b774fd3f2b8f 保存全部 350 回合、标定数据、回放与统计。最终报告与本条记录同次提交，可用 `git log -1 --format=%H -- reports/concurrency/高并发实验分析报告.md` 定位。见[复现说明](reports/concurrency/README.md)、[数据包校验表](reports/concurrency/SHA256SUMS)和[分析报告](reports/concurrency/高并发实验分析报告.md)。

## phase-hgt-ppo · 2026-12-18

由 506c97b 建立。f53c34e 为观察范围及实验协议，9e4bfd7 为训练前实现，a6526bf 保存原型权重和轨迹，a78ece0 为初始分析。补充实验在 3aca3fdecb1e3bea8d8890be08955252c4bad8f0 训练两份仅删关系的权重，ad59a9899872acb53d6a711aff1ad5765e393b82 为权重和最终评估代码。单种子 44401。[结果、复核和恢复命令](reports/hgt_ppo/relations/README.md)与本条同次提交。百单分支 codex/phase-hgt-ppo-100 独立保留。

## HGT-PPO 更新机制诊断 · phase-hgt-ppo

基线 39c8ec6，训练 d03e4f3，验证 fc22105，首动作分歧和正向归因 daf3f28，反向复核 713a06e，汇总审计 08fd47b284fad88ed5da2a385e81fe61ed4ce7f3。见[完整复现记录](reports/ppo_diagnosis/reproduce.md)与[诊断报告](reports/ppo_diagnosis/策略更新机制诊断报告.md)。检查点位于 reports/ppo_diagnosis/train，未覆盖历史权重。报告与本条同次提交。

## codex/phase-action-value · 2026-12-20

基线 769db93，协议和生成 f95114f，训练 6110c8a，估值检验 fc8b0a0，闭环 8a47dc1，审计与拆分 37e26fa。代码、分支记录、三份新权重、原始轨迹和单独的闭环样本均已归档。完整 SHA 和命令见[复现记录](reports/action_value/reproduce.md)。[分析报告](reports/action_value/README.md)和版本记录同次提交。

## phase-lookahead-optimization · 2026-12-20

起点 6b76602。55306a6 固定预算与预实验，2510dbb 归档预实验与训练实现，f40a95e 保存分类头并执行主实验，8bd4688 保存 900 个主回合并启动到达诊断，6ec448a 保存反事实并启动复测，e22d539 保存单进程结果、分析代码和 BMF-HGT 权重副本，a06bb0f 保存配对结果、图和测试。历史权重与报告保持原样。[完整 SHA 和重跑命令](reports/lookahead/reproduce.md)及[分析报告](reports/lookahead/在线决策效率分析报告.md)与本记录同次提交。

## GitHub 私有仓库管理 · 2026-12-21

从前瞻实验提交 `bd379b53f702425526b7913ba22c6f46103e701f` 建立 `codex/github-sync`。本地保留开发分支与历史标签，远端 `main` 用于查看和下载最新完成阶段，`master` 保持 P3 基线。新增[阶段发布脚本](scripts/push_stage.sh)和[项目工作约定](AGENTS.md)。本地临时仓库测试覆盖非私有目标拦截、分支与标签推送、快进更新、分歧拒绝及远端 SHA 核验。实际同步须以 GitHub 远端 SHA 为准。

## phase-jso-ppo-reproduction · 2026-12-21

从 ae5615f4b3097a44a10976848e1e1e877e29974b 建立独立分支。JSO-PPO 的交接包及论文留在本地。公开远端与原私有推送约定不匹配，本轮保留本地 Git 备份。
- 40be5762a9eb61966b3192592e794be69fdf7206 固定资料、预算与假设。环境和实例清单单独提交，测试集只用于训练后的最终核验。
- 48f417ad85dbf248e938aa475d3e7662d47bb847 为独立 MEC 环境、基线、环境测试及数据冻结检查点。
- 5bc9e0be211e75a2e4bf6731d1cedc3a728d55ee 执行训练前测试和冒烟验收。
- 04e434d8b58f25f24b8ada8e2e02d144859c6108 为冒烟结果及双规模试训练执行版本。权重摘要与代码对应关系见 jso/records/pilot/pass.json。
- c1d4de9abb31863ae7ff1c9b1494fc153980a4e1 为冻结权重后执行配对测试的版本。原始搜索次数及未解实例保存在 jso/records/evaluation/search.csv。
- 13ff82d794a233d5852fcaf4f1c9d97db0d1ed69 封存首轮 134 条轨迹。99f853ffa818eb9c78248a864bceb89634994efd 用更紧的下界完成补充搜索，最优性证书与原始表分开存档。
- 333b1be624984cf8addbca19b05e3c5367c294d4 保存 JSO-PPO 最终核验结果。标签 jso-ppo-pilot-v1 对应[试验报告](jso/README.md)及[恢复方式](jso/reproduce.md)。本机 Git bundle 位于 runs/jso_backups/jso-ppo-pilot-v1.bundle，校验值存于同目录下的 .sha256 文件。

## codex/jso-parameter-audit · 2026-12-21

起点 d74901c3f07bced62f2e391e39a50c9285afb881。只读 jso、P1 和上阶段模型。外部输入和原论文留在本地 runs 目录，审查证据独立存档。
- 9d3a9e34c6c0a574730239c613fd6d312411af6f 登记审查方法。外部仓库固定到 ca2685da1e053bedc47d7425e69a3767f0abc9e5，未执行其代码或纳入其原始文件。
- 72da964c6627c24764cf141d83fce7ad973fa6c2 保存文献 [22] 数据复算、图级汇总和通信假设原始结果。
- 83b939ff30a93e52f4f04a12ec0bf3f98cbb2ff3 以原 JSO 引擎校验数值映射，保存历史轨迹、冻结验证方案回放及原图读数。
- 9ecdec812899c41c30c8b049aa0515784b52f801 保存输入区间、策略无关时延下限、固定顺序对照图与校验脚本。原模型沿用 d74901c 的 jso/SHA256SUMS。
- 审查报告与最终校验清单由标签 `jso-parameter-audit-v1` 定位。执行 `git rev-parse 'jso-parameter-audit-v1^{commit}'` 可取得报告提交。完整本地 Git 备份位于 runs/jso_backups/jso-parameter-audit-v1.bundle，旁置 .sha256。外部输入和复跑方法见 [审查报告](jso_audit/README.md)。

## codex/jso-mapping-timing · 2026-12-21

起点 d31635fb2ce8fa4ca7c09e476b408e844e04aa38，沿用 jso-parameter-audit-v1 的论文和外部图哈希。新结果置于 jso_mapping/。
- 64f9d609b4ca26e55491f849051ae9e8acd549d9 登记时序、计算与能量的核查条件。
- 3a291529315029538039ef97cb1787968f74f5ed 保存公开图字段关系、图 4/5 校准读数及两类必要条件。
- 69452a3b7033b23b757a57516287248f45212a79 归档 12 种模型解释、8,400 条逐图记录、两张图的逐任务回放及手算测试。
- `jso-mapping-timing-v1` 定位[最终报告](jso_mapping/README.md)、复跑脚本与 SHA256SUMS。执行 `git rev-parse 'jso-mapping-timing-v1^{commit}'` 可查看报告提交。完整历史备份位置为 runs/jso_backups/jso-mapping-timing-v1.bundle，附 .sha256。输入沿用前次审查的外部压缩包和论文，不打入 Git。

## phase-jso-approx-reproduction · 2026-12-21

基于 16cd076f334b9c995b27f5953f95eecace94cc5a，保留 jso、jso_audit、jso_mapping 和 P1。新增 jso_approx 目录。
- ef42a6f0b2f2589dca261e1e0fe83f4004cdcdf1 固定实验方案，训练前登记数据划分、训练与扩展条件。
- ee67cd391b14de7bc25810f54cafc499e204113e 数据清单、约束、旧测试复查与三项规则基准。清单标记的源版本为预先登记提交，实际生成脚本见此提交。
- bbadc63e761a031a928239eff26b853fe4108ff4 为 44401/44402/44403 的训练代码版本。各 seed 目录下 frozen.json 记录初始、16 轮及 58 轮权重的 SHA-256 和版本。
- 65a7105fa7d6b0bf1e7e8a2a0776bd380725c3cb 保存 9 份权重、训练日志与冻结评估程序。独立测试在本提交执行，原始记录见 jso_approx/records/test/。
- 11a2722392387127c35bfd355e2030ca65dbbb9f 保存 12,600 条独立测试回放、按图配对、分头贡献与区间。
- 最终报告与独立复跑比对由标签 `jso-approx-reproduction-v1` 定位，使用 `git rev-parse 'jso-approx-reproduction-v1^{commit}'` 查看提交。[复跑与数据字典](jso_approx/reproduction.md)列出上游数据和模型恢复方法。完整历史本地备份 runs/jso_backups/jso-approx-reproduction-v1.bundle，校验值见同名 .sha256。

## phase-jso-ppo-p1-v0 · 2026-12-21

从 71785498dc6affe1eeda8bac4530eec84ac61e00 独立建立 JSO-PPO-P1-V0，本轮新增文件位于 jso_p1_v0/。
- 8a305ccb537cb6412492311a488179240be5b76b 预登记协议与场景、奖励、更新、扩展条件。训练前对已有环境和复现依赖做哈希锁定。
- 78cd5ef408a0abeba3eac66c097b0b6d4a4284e1 为 44401 的 V0 和等预算普通 PPO 训练版本。各自初始及第 4/8/12/16 轮策略文件由 records/seed44401 下对应 frozen.json 绑定。
- a0fa6b8674d8ab951419069a084aac0b473ff37e 冻结首种子与不扩训决定。固定位置顺序对照仅取自验证集，Hfixed 和 Vfixed 是单种子诊断。
- 3aa76b23ce946ed34945aa3bccc876e75b7405bc 为独立测试版本，288 个逐步记录各自含场景签名、动作、奖励、单步时间与逐单流动时间。
- ad789abcce0b4af7fa5b70b26f1c763410d502e9 归档九组回放、配对结果与任务行旋转诊断。最终报告及复跑入口通过标签 `jso-ppo-p1-v0` 定位，查看提交可执行 `git rev-parse 'jso-ppo-p1-v0^{commit}'`。本地完整备份 runs/jso_backups/jso-ppo-p1-v0.bundle，附 .sha256。

## phase-jso-ppo-p1-v1 · 2026-12-21

起点 bdc5a014921a687aef783b94aa9ab49be5c4796c。此前探索归档在本地独立分支 codex/jso-ppo-p1-v1 的 13a6c24，不引入本轮提交历史。
- 091f1f90e46186e64e13c5a8ca1e3c7a741c382d 预先登记四组设计、单种子验收与新测试编号。
- 2bdaf4099f20348b232375fa59a903c06fb0822f 实现模型和掩码。首次启动在更新前因读取批量配置的路径错误中断。日志与初始权重存于本地 runs/jso_v1/startup_2bdaf40，后改为直接读锁定的 V0 配置，四组各执行一次独立批次接口测试后丢弃测试参数。
- 858cb60a550cab6661ca2927997a3e84111bf5b6 是 44401 全部四组的训练提交。每组五份模型权重由 records/44401_*_frozen.json 绑定，含 SHA-256 和参数量。
- acfa370eb98500ae7d54fc4494cef56df6271a77 为冻结单种子、门槛、20 份权重和测试入口的版本。新测试的逐单结果、逐步计时和动作保存在 jso_p1_v1/records/test 下，含 224 份 JSON。
- 9528d2e2fa296d79ae260c536ab431cddf4ac063 归档 224 回合测试和 256 回合优先序替换诊断。另在空目录加载冻结权重复算，八张确定性表逐字节一致。
- 最终版本以标签 `jso-ppo-p1-v1` 定位，执行 `git rev-parse 'jso-ppo-p1-v1^{commit}'` 获取报告提交。复跑入口 jso_p1_v1/reproduce.sh，内容校验 jso_p1_v1/SHA256SUMS，本地备份 runs/jso_backups/jso-ppo-p1-v1.bundle 及 .sha256。仅 44401，扩训门槛未通过。

## codex/jso-p1-node-diagnosis · 2026-12-22

- 基准 f0d0014117ed8f48dd9bc4c42d53c92bb30de532（jso-ppo-p1-v1）。所有诊断独立保存在 jso_node，原模拟器、训练实现与模型权重保持不变。
- 8fdc3eecb8e00260c9b85bba3c18211fb16878e6 预登记负载、配对方案和四条采样随机流。单个参考场景先行检查 152 条分支，纳入统一复跑，不重复计数。
- 1c0d40ff48e2520c9d11a33c36db610a73ac0743 运行 jso_node.experiment。原始输入签名、完整动作、各订单流动时间及多选分支绑定 records/run.json。
- 4f30ed4fefc673812e45c2bdf3a871436e998ec0 对应 jso_node.credit。记录 2,048 个历史动作及 6,836 个共同采样随机流分支。后续同状态分解和梯度投影只使用归档日志与原权重。
- b1ea10fd542f6aa7c1720f8a781291d5f58d435f 归档同状态干预、校准比较与首轮梯度审计。最终版本将相关系数统一输出至 12 位小数，复跑 15 份 CSV 一致。执行 `git rev-parse 'jso-p1-node-diagnosis^{commit}'` 定位报告及脚本，内容校验 jso_node/SHA256SUMS，完整本地备份 runs/jso_backups/jso-p1-node-diagnosis.bundle 及 .sha256。

## codex/jso-ppo-p1-v2 · 2026-12-22

- 基准 af1939f176bdbcc59f21d63a9b9081ca369d365e。P1、V0、V1、节点诊断归档校验通过。V2 仅在 jso_p1_v2 下独立开发，保留旧版本。
- 3b30250a665091f491481e7d810bb5ce9013ca58 登记方案与场景编号，records/lock.json 对应 176 个签名。训练入口独立收集原始回合，保留每轮分支数据及成本。
- 0b51b9fafb8ef4cdfb258eb0e9bdd878940d3a9b 为正式训练提交。records 下的 C/A/B_freeze.json 对应各自 5 份模型的 SHA-256，分支与时间开销单独记录。
- 3f06835bee0304c507db329eba9fd806a83a48e7 对应训练结果及独立验证与梯度审计入口。records/gate.json 固定 A 未通过、B 通过的工程判定。测试不参与判定。
- b8a761da16639326097a43712137b189ae82e93b 是预登记门槛已判定后的测试入口。records/evaluation.json、test/、sampling.csv 记录未用于调参的 792001–792032，后续仅作归档与描述性审计。
- 79da99e177646b7f646d944a58302063b32dc93e 归档测试和动作分层。最终报告由 `git rev-parse 'jso-ppo-p1-v2^{commit}'` 定位。校验清单 jso_p1_v2/SHA256SUMS，复跑入口 jso_p1_v2/reproduce.sh，完整备份 runs/jso_backups/jso-ppo-p1-v2.bundle 及 .sha256。独立加载冻结权重后 9 份表及 224 条轨迹复现。

## codex/eft-selective-lookahead · 2026-12-22

- 起点 1da8d9812ce6679af7a65e61f70a9304299e398d。P1 和 JSO-PPO 系列保持冻结。仅在 eft_study 中开发与归档，无新训练。
- ceee285a60bb3063f694e444075a126f873d1869 登记划分、目标、预算和门槛。补充 FCFS 标签使用原模拟器深拷贝，在线仅接收原观察。
- 5a5ef9d 首次启动在生成场景前发现配置校验缺少 json 导入，补齐后重新运行。
- f0734e26a61b54af07388d580a100d1477ede7c5 生成签名、历史回算及开发集标签。在线计划仅按当前可见订单和名义工时模拟，开发集校准随机触发预算。
- ad094f878823b962aa2c1ab73dbe7130d347a862 为风险筛选和开发集随机对照预算校准版本。records/freeze.json 记录决策源码、开发数据哈希、条件及概率。锁定后不再调整。
- fa990342ace5c8e5b7be7a589881dda0d24d8277 为测试运行及冻结规则版本。记录 test_labels、test_branches、test_history、episodes、trace 和 evaluation，原始计时来自单工作进程逐回合测量。
- 98217f739a4d57faaba8e77d7c03a40cfd18bff6 归档未调参的测试集闭环、置信区间与门槛判定。最终报告版本由 `git rev-parse 'eft-selective-lookahead-v1^{commit}'` 定位。校验 eft_study/SHA256SUMS，复跑入口 eft_study/reproduce.sh，本地完整备份 runs/jso_backups/eft-selective-lookahead-v1.bundle 及 .sha256。

## codex/arrival-counterfactual · 2026-12-23

- 基准 fefc5636acd1a09f914d928656cd8da25d3bf8cc。核对 GitHub 默认 main 最新提交、既有 runs/jso_backups/eft-selective-lookahead-v1.bundle 标签及 SHA-256，保留原始 P1 与全部历史结果。远端初查为 public，本阶段遵循私有仓库约束。
- a19d04db849aa05eea6cb1f24d65a57a927ade22 预登记。arrival_cf/records/manifest.json 绑定历史生成时的版本、开发数据及依赖摘要。
- a4918cc09c3f01536d247272af729e3160fc0063 为参数冻结集回放提交。records/freeze_run.json 记录代码 SHA-256，冻结阈值及原始表哈希见 records/frozen.json。
- 5a77756c2358e5cd551fe4720e5fe6a5a624758c 绑定独立测试运行与冻结阈值，逐候选成本和原始扰动种子索引见 records/test_candidates.csv 与 test_effort.csv。测试前后模拟器、历史库、预测模块摘要一致。
- 2aff99bf5d092dc683b5160647910f59a1f6890b 保存盲测结果及配对统计。最终标签 arrival-counterfactual-v1，分支 codex/arrival-counterfactual。验收未通过，未调整策略。运行 bash arrival_cf/reproduce.sh 可在新目录复验，阶段源码、报告和记录的校验值见 arrival_cf/SHA256SUMS。
- 本地完整版本包 runs/jso_backups/arrival-counterfactual-v1.bundle，阶段文件摘录 runs/jso_backups/arrival-counterfactual-v1.zip，均附同名 .sha256。恢复时可用 git clone -b codex/arrival-counterfactual runs/jso_backups/arrival-counterfactual-v1.bundle 新目录。远端公开时按 AGENTS.md 保留本地版本，禁止向公开仓库同步。

## 决策信息有效性验证 · 2026-12-23

- 基准 132316d5e4b1c9bce0d98a14d14ab1cba6262060，执行前完整备份 runs/jso_backups/pre-decision-info-132316d.bundle 与同名 .sha256 已验证。分支 codex/decision-information。
- 3057d526debff0e57837ec5a3596a15d8cbc8118 预登记特征分组、训练预算、独立离线与闭环数据、联合动作空间抽查及停止规则。
- 9d827e095dcb1fcbb3dfb15a6d009e2142b6c2c9 是训练时源码，decision_info/records/lock.json 记录 P1 与各模块哈希、场景清单及权重摘要。
- 60118afbc450be12c3b4573c35d7736d183aa7c1 为独立评估前权重与训练集冻结版本。离线与闭环两批原始数据和验收判断记录于 decision_info/records。
- ba8947e88d2e53e62f3280255e6abf94ba18a201 保存离线和闭环结果及未通过验收的判断。后续在同批离线状态进行联合机会审查，未改预测器。最终标签 decision-information-v1，复验命令 bash decision_info/reproduce.sh，校验清单 decision_info/SHA256SUMS。
- 完整备份 runs/jso_backups/decision-information-v1.bundle，报告与实验文件摘录 runs/jso_backups/decision-information-v1.zip，均附 .sha256。恢复可用 git clone -b codex/decision-information runs/jso_backups/decision-information-v1.bundle 新目录。按用户选择的公开方式上传本轮实验记录，不变更仓库可见性。

## 联合调度技术审查 · 2026-12-23

- 基准 532a5e66dfd93e7e2e7f93ebfe339e9ca7a1bb97，codex/decision-information，原工作树干净。执行前创建并验证 runs/jso_backups/pre-joint-532a5e6.bundle 及同名 .sha256。新分支 codex/joint-mechanism。
- 916b5bbe2ad9f3ca221c198b591b4d1c5c796977 冻结 M0 审查、H0–H3 与 E10–E13 预算、判定和停止条件。
- debbacbba03a09376e723e4faf9cdb00f798a8b7 首轮 E10 的 13 项 P1 测试通过，新诊断适配器误将 plan 输出的“节点编号:总成本”直接转整数，在公开输入小例报错，未开始历史及独立比较。只修正读值解析，按返回顺序保留完整动作键。
- 4358d8932867990887d3fff6b797f5e07dd07417 为 E10 完整复核代码，摘要见 joint_study/records/preflight.json。原 P1 校验无差异。
- aa9ea259ecd89219ce7b216469671e16e75fbc42 首次旧样本记录时，新导出器把 Trace 数据类当成元组，写出第一条轨迹前中断。修正为显式字段导出，复核已写的配对清单后继续。未接触独立测试。
- 59d89a895ba87e3301f5b9c9b1a5e1fff04f78bc 执行 E11、开发与冻结集。旧数据、开发、冻结分别验证 433、348、342 条完整事件表。
- 06f54d46c591272836adb6b22b7e38495aec649b 固定评分和统计脚本。b09d414e198081a0d205a61feb27df93933fee01 在测试前提交 sealed.json，E12 和 E13 使用同一冻结版本，各执行一次。
- dea322c9846a8681c33b64bb7c55cf44be06cbbd 保存独立候选、逐事件记录、预算和 G2 判定。最终分支 codex/joint-mechanism、标签 joint-mechanism-v1。阶段完整性检查 bash joint_study/reproduce.sh verify。
- 本地 runs/jso_backups/joint-mechanism-v1.bundle 与同名 .sha256、阶段资料 joint-mechanism-v1.zip 及 .sha256。完整恢复命令 git clone -b codex/joint-mechanism runs/jso_backups/joint-mechanism-v1.bundle 新目录。若需基准，在独立目录用 git clone -b codex/decision-information runs/jso_backups/pre-joint-532a5e6.bundle 基准目录。旧版本及原手册均未改动。

## 选择性联合调度 · 2026-12-24

- 原分支 codex/joint-mechanism 干净，GitHub main 与起点 b61aaac189521331d49273850a6703553ebee4fb 一致。备份标签 selective-joint-base-b61aaac，已验证 runs/jso_backups/pre-selective-joint-b61aaac.bundle 和 .sha256。独立分支 codex/selective-joint-diagnosis，不合并 main。
- 521b0ec9d4edfd24c59a98504d7606b2a36f4a2e 预登记与历史复算。6287877186db1fadcb93a6380f2787bfebab9d88 试跑版本，4 个独立场景共 34,636 步。原始复算脚本在试跑阶段补齐 sys 导入后通过，未更改决策、阈值或预算。
- 9379b7b7c82e9b73f7a068f1fb5f331ce858c895 试跑归档。封存入口同样补齐命令行 sys 导入，首次调用在生成摘要前终止，独立数据仍未运行。
- 30dc6b17cfff4b14b7cd237c797f3bdba655c1dc 冻结统计与复算脚本，3f21897a319c2b7b82434ee887da0dd817ae2679 封存摘要后执行一次独立验证，records/run.log 留存原始运行与复核计数。
- 5e5ad0217df1c8866900f23299cf00869ff6f221 原始数据与未通过记录。结果标签 selective-joint-diagnosis-v1。仅推送独立分支及结果标签。执行 bash selective_joint_study/reproduce.sh verify 可复核归档和统计。
- 本地 runs/jso_backups/selective-joint-diagnosis-v1.bundle、阶段资料 selective-joint-diagnosis-v1.zip 及同名 .sha256。恢复方式 git clone -b codex/selective-joint-diagnosis runs/jso_backups/selective-joint-diagnosis-v1.bundle 新目录。原始基准可从 pre-selective-joint-b61aaac.bundle 的 codex/joint-mechanism 恢复。
