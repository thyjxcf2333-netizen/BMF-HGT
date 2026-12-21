# 复跑、核验与数据字典

[报告](README.md) · [方案](protocol.md) · [独立复跑比对](rerun.log)

原始 DAG 使用[固定提交的 GitHub 归档](https://codeload.github.com/linkpark/RLTaskOffloading/zip/ca2685da1e053bedc47d7425e69a3767f0abc9e5)。原 ZIP 留在本机 runs/jso_audit/ref22.zip，不在本仓库重新分发。SHA-256 为 ae6e9ccc6ec0f55cf2b5853f1462e62e99c5c513721821557eec7b42ac575d7a。按内容读取 GV，未导入或执行压缩包代码。实验不需要论文 PDF。

本次使用 Linux、Python 3.12.14、PyTorch 2.7.1+cpu 单线程确定性模式。统计和绘图使用 /usr/bin/python3 3.10.12、NumPy 1.21.5、Matplotlib 3.5.1 和 Noto Sans CJK JP。不同字体和运行时可能影响字节比较。执行位置为仓库根目录。先将 PYTHON 设为安装了该 CPU 版 PyTorch 的 Python 解释器路径。本机也可先加载 runs/legacy_20261217_01/env.sh 并 export PYTHON。

```bash
export REF22_ZIP="$PWD/runs/jso_audit/ref22.zip"
# 首次取数时执行下面两行
mkdir -p runs/jso_audit
test -f "$REF22_ZIP" || curl -fLsS https://codeload.github.com/linkpark/RLTaskOffloading/zip/ca2685da1e053bedc47d7425e69a3767f0abc9e5 -o "$REF22_ZIP"
sha256sum --quiet -c jso_approx/SHA256SUMS
export APPROX_OUT="$(mktemp -d)"
bash jso_approx/reproduce.sh
"$PYTHON" -B -m jso_approx.compare "$APPROX_OUT"
```

复跑脚本拒绝非空输出目录，保留原始记录。复跑使用相同种子，不能算作新的训练样本。compare 比较所有 CSV、图和每个模型的参数张量，排除不同提交 SHA 等元数据。若重取的 ZIP 哈希不同需先核对上游归档版本，程序不会跳过校验。

- [输入清单](records/manifest.csv)记录图键 h、来源目录索引、原始文件摘要、别名、强制本地的 1 起始编号及转换后的实例摘要。old 表示旧测试目录，pool 表示训练目录。对照上游文件路径见 data.source。原始文件中任务编号从 1 开始。
- [输入锁](records/input_lock.json)的 commit 是登记方案时的 HEAD，数据生成器与规则验证另见 ee67cd3。初始化、先导末、扩展末的权重在 [44401](records/seed44401/)、[44402](records/seed44402/)、[44403](records/seed44403/) 下。每份 frozen.json 记录训练代码 bbadc63 和模型文件哈希。权重仅用于恢复策略，未含 Adam 状态。用 jso_approx.experiment.load_model(seed,58) 恢复末轮策略。
- seed 目录下 train.csv 为训练轨迹，updates.csv 为每个小批次更新，validation.csv 和 expanded.csv 分别记录先导与跨规模验证。draw=0 为贪心，1 和 2 为采样。门槛只有首种子执行一次，后两种子是按相同课程的重复验证。
- [test](records/test/) 下每行对应一个图、方法和种子。seed=0 表示确定性规则，仅计算一次。actions 为按顺序排列的 任务编号.位置，0 为 UE，1 为 ES。free 为非强制本地任务数，offload 为其中实际卸载数。all_remote 不计强制本地任务。remote_prob 是当前轨迹中可选位置的平均远端概率。gap 是未折扣奖励和加评估成本。
- JJ 为双头模型，HJ 为 HEFT 排序和学习节点，JH 为学习排序和 HEFT 节点，RJ 为编号排序和学习节点，JR 为学习排序和固定卸载。summary、seed_stats、contrasts 中 n=0 表示对全部规模汇总。对照代码冻结于 65a7105。纯规则补充核验使用 verify.py，验证时不训练、不重选模型。
