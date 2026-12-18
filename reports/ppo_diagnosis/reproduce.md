# 策略更新诊断复现记录

## 输入与版本

2026-12-18，phase-hgt-ppo。起点 39c8ec6b7bb32e87d751f7014ca2ead3d1706c0a。P1、原算法和奖励函数均未修改。

| 运行内容 | Git SHA | 输出 |
|---|---|---|
| 训练插桩与协议 | d03e4f3104a9616ed933b25d6d4a3883747c61dc | [训练元数据](train/metadata.json)，train 下两组各九个 .pt 文件 |
| 固定轨迹探针和独立验证 | fc2210569424107228f915782d4bc38397a50625 | [验证元数据](validation/metadata.json)，validation 下逐例 JSON |
| 动作收益和正向替换 | daf3f28b47b781f4eb709d10db8c1c336d4a75e7 | [分支元数据](forks/metadata.json)，forks 下逐例 JSON |
| 反向替换敏感性复核 | 713a06e3c3c9c8906f7e8362b561349c726a5787 | [复核元数据](reverse/metadata.json)，reverse 下逐例 JSON 和 switches.csv |

环境为 Python 3.12.14，PyTorch 2.7.1+cpu，确定性算子，单进程单线程，验证和事后分支最多分别使用 10、12 个 CPU 进程。本机环境由 runs/legacy_20261217_01/env.sh 启用。绘图用系统 Python 3.10、Matplotlib 和 Noto Sans CJK。主配置为 [hgt_ppo.json](../../configs/hgt_ppo.json)，其中历史 test_ids 未被诊断程序用作验证集。新验证 ID 和采样随机流见 [common.py](../../src/ppo_diagnosis/common.py)。旧 PPO 和 BMF 的权重位于仓库外部版本化管理的 runs/phase44/445/ppo/last.pt 和 runs/phase44/444/bmf/last.pt，校验摘要见 inputs.sha256。初始完整和仅删制造关系权重已随原型入库。

## 回放已保存结果

在项目根目录运行，保留两个 4.4 对照权重。本次输出的 SHA256SUMS 覆盖快照、逐步数据、统计表和图。复核程序仅写分析结果，若希望保留原目录不动，可先按以下步骤复制到临时目录。

~~~bash
set -eo pipefail
source runs/legacy_20261217_01/env.sh
sha256sum -c reports/ppo_diagnosis/inputs.sha256
(cd reports/ppo_diagnosis && sha256sum -c --quiet SHA256SUMS)
export PPO_DIAG_OUT=$(mktemp -d)
cp -r reports/ppo_diagnosis/{train,validation,forks,reverse,switches.csv} "$PPO_DIAG_OUT/"
"$PYTHON" -B -m src.ppo_diagnosis.results
"$PYTHON" -B -m src.ppo_diagnosis.audit
for file in reports/ppo_diagnosis/*.csv reports/ppo_diagnosis/audit.json
do
  cmp "$file" "$PPO_DIAG_OUT/$(basename "$file")"
done
unset PPO_DIAG_OUT
"$PYTHON" -B -m unittest discover -s tests -v
~~~

## 从头复现

在本机同环境和项目根目录下执行。使用新的空目录隔离历史结果。检查点按初始化 0 和 1–8 轮命名，保存的是模型参数。若需重现某一轮的完整优化器状态，请按固定顺序从第 0 轮复跑。不同提交的元数据 SHA 会不同。

~~~bash
set -eo pipefail
source runs/legacy_20261217_01/env.sh
export PPO_DIAG_OUT=$(mktemp -d)
for stage in train validate forks reverse results audit
do
  "$PYTHON" -B -m "src.ppo_diagnosis.$stage" | tee "$PPO_DIAG_OUT/$stage.log"
done
/usr/bin/python3 -B -m src.ppo_diagnosis.figure
for file in reports/ppo_diagnosis/*.csv reports/ppo_diagnosis/audit.json
do
  cmp "$file" "$PPO_DIAG_OUT/$(basename "$file")"
done
echo "$PPO_DIAG_OUT"
~~~

## 数据口径

- train 中的 steps.csv 存逐步原始奖励缩放值、价值、TD 残差、GAE、无折扣后续回报、归一化优势和新旧策略选中概率。gradient.csv 中的梯度是每轮更新前对整批的探针，使用未裁剪的局部策略梯度及含价值系数的损失梯度。其余训练损失为实际更新过程中小批次平均值。
- validation 中 logs 的 steps 依次为时刻、订单、任务、计算节点、原始奖励、合法数。probes 在同一状态各轮共享动作顺序，动作表只在 joint 第 0 轮写一次。采样采用每例同一组按决策步索引的均匀随机数，不保证轨迹相同。归一化熵按各状态的合法动作数取自然对数作分母。
- forks 中 train 文件存条件动作收益估计。每例从首个多动作状态开始，每八个多动作状态采一次，两套续策随机数在同一状态的所有候选间共享。相对收益为旧分布加权的平均流动时间减去指定动作流动时间。近零判定阈值为 1e−9 刻。val 文件保存每处替换的后缀及首次动作交叉试验。reverse 采用相反替换顺序。前缀来自对应训练或验证轨迹。
- 对每个决策，策略只读活动订单的公开 P1 观测。事后评估沿用相同真实外生输入，后验工序时间和反事实结果均未回传给模型。所有回合验证 P1 合法动作、奖励、每单流动时间和资源互斥。单个验证实例包含多次相关观测和反事实，不能按动作数计算独立样本数。
