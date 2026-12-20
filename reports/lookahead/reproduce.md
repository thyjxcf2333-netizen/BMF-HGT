# 可见订单前瞻实验复现记录

分支 `phase-lookahead-optimization`。本轮在 Linux CPU 上完成，Python 3.12.14、PyTorch 2.7.1+cpu、NumPy 2.4.6，作图使用系统 Python 的 Matplotlib 3.5.1 和 Noto Sans CJK。旧版 P1、HGT-PPO 和 BMF-HGT 权重只读。检查点可用 `git show <SHA>` 查看，建议从包含本报告的分支版本复现全部步骤。

|阶段|Git SHA|
|---|---|
|上轮 action-value 结果|6b766024cf5b9318fea439e58a584c7a07df4454|
|预实验代码与配置|55306a641e9119b509b734c212bcd00674b7b9c5|
|预实验轨迹、分类头训练代码|2510dbb4ff75296c8ed637b7f705363feaeb7f0b|
|分类头权重、主实验执行版本|f40a95e7578bef62773420daeeaf6df245b9543a|
|主实验归档、到达干预执行版本|8bd4688b321a8899998ef0a093af61cff3eda220|
|反事实结果、单进程复测执行版本|6ec448a7d1d989cbe5f5c97092fbc1f74d5ac3b4|
|复测、权重副本、分析和作图代码|e22d539991bcb323d0d6aa722c38ede42fefb2aa|
|配对分析、图、回放和测试日志|a06bb0f636fd0b489e490e51d38cfc3967f87cef|

## 在仓库根目录复跑

每次新建独立目录。当前机器可直接加载既有环境脚本，其他环境将 PYTHON 指向装有上述依赖的解释器。旧 BMF-HGT 权重位于被 Git 忽略的 runs 目录，已另存原样副本。下面的命令仅在目标不存在时恢复它，并检查一致性。

```bash
set -eo pipefail
if test -f runs/legacy_20261217_01/env.sh; then
    source runs/legacy_20261217_01/env.sh
else
    PYTHON="${BMF_PYTHON:-python3}"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c reports/lookahead/SHA256SUMS
mkdir -p runs/phase44/444/bmf
cp -n reports/lookahead/weights/bmf_last.pt runs/phase44/444/bmf/last.pt
cmp reports/lookahead/weights/bmf_last.pt runs/phase44/444/bmf/last.pt
export LOOKAHEAD_OUT="$(mktemp -d "$PWD/runs/lookahead.XXXXXXXX")"
echo "$LOOKAHEAD_OUT"
"$PYTHON" -B -m src.lookahead.run pilot | tee "$LOOKAHEAD_OUT/pilot.log"
"$PYTHON" -B -m src.lookahead.student | tee "$LOOKAHEAD_OUT/train.log"
"$PYTHON" -B -m src.lookahead.run main | tee "$LOOKAHEAD_OUT/main.log"
for stage in diagnose serial analyze; do
    "$PYTHON" -B -m "src.lookahead.$stage" | tee "$LOOKAHEAD_OUT/$stage.log"
done
python3 -B -m src.lookahead.figure
"$PYTHON" -B -m unittest tests.test_lookahead -v
```

重跑比较每例的 scenario 签名、steps、flows 和分支数量。耗时、执行环境元数据和 Git SHA 可以变化。测试全库时使用 `"$PYTHON" -B -m unittest discover -s tests -v`。本次 [54 项测试](tests.log) 有 52 项通过，另 2 项依赖 CUDA 而跳过。历史留出样本只出现在原项目的回归检查里，未用于新训练或选参。

## 原始数据与口径

- [协议](protocol.md)与[配置](../../configs/lookahead.json)给出种子和预算。pilot 和 main 子目录按场景、种子保存 JSON，每个方法有逐步时间、动作、奖励、订单流动时间和整例摘要。前瞻还保存当时原选择、可改派节点、估计成本和分支数。无可比较动作或触发条件未满足时不模拟。
- [主实验逐例数据](main/cases.csv)和[汇总](main/summary.csv)含 15 种预设方法。[单进程复测](serial/cases.csv)含各负载前三例的全部复测和全部 60 例补充即时对照。配对表使用主实验耗时，只有即时对照使用单进程耗时，涉及该方法的耗时比应谨慎解读。汇总中的 all 是按场景实例计数的描述性均值。
- [配对表](paired.csv)中 delta 为 method 减 baseline，gain_pct 为相对基线缩短百分比。胜平负不使用四舍五入。模拟数节省比例仅在基线有模拟时计算。BMF-HGT Top-2 未单独计量内部推演步数及分项耗时。
- [分歧记录](diagnosis/switches.csv)与同目录逐例 JSON 记录事后反事实。利用 main 中 full 轨迹的 step 前缀和分支内的 steps 可还原完整执行。all 保留后续到达，stop 移除未到达订单，无后续订单时两者相同，仅记录一次。每个分支对按原选择、改派选择排列。[回放计数](diagnosis/metadata.json)共 1,824 条。
- [分类头训练](student/head.json)和[审计](audit.json)记录权重 SHA-256，原策略在 reports/hgt_ppo/pilot/train/full.pt，新增分类头在 student/head.pt。保存 [BMF-HGT 权重副本](weights/bmf_last.pt)。SHA256SUMS 从仓库根目录校验数据、权重、配置、代码、图和报告。
