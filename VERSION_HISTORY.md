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
