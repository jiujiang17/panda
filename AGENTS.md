# Panda 项目交接与对话纪要

**交接日期为 2027 年 1 月 1 日。** 本文整理了用户与 Codex 的关键问答、已验证的结果和待办事项，保留部分原话。它是一次阶段性记录。后续进度以 Git 版本、各实验的日志和评估 CSV 为准。

## 新电脑先看这里

当前研究问题是，给经典 PPO 价值网络加一个残差分支后，量子电路相较于相同参数量的经典网络，能否改善 Panda 机械臂的到点表现？另有一项独立实验，研究积分补偿能否减小末端位置误差。

**本机 R 组种子 42 的 1000 万步正式训练和全部 10 次评估已完成。最终 R 成功率 9%，B 为 20%。Q3 本机仅完成短测。** 已有的 Q2 1000 万步训练已完成。遇到“看看效果”，先核对用户指的是哪一组及多少步，再检查对应日志和已完成的评估，避免把短测当成正式结果。

| 电脑 | 计划任务 | 正式模型和评估 | 正式日志 |
| --- | --- | --- | --- |
| 1，优先用 CPU 较快的机器 | Q3 量子残差 | `checkpoints/Q3/seed_42/` | `logs/Q3_seed_42.log` |
| 2 | R 经典残差 | `checkpoints/R/seed_42/` | `logs/R_seed_42.log` |

表中路径相对 [panda-quantum-study](panda-quantum-study/)。两台电脑各自克隆同一仓库。训练前在根目录核对 `git status -sb` 和 `git rev-parse HEAD`，然后进入量子子目录。使用 Python 3.12 和 uv。

```powershell
cd panda-quantum-study
uv sync --frozen --python 3.12
uv run --frozen train_residual.py --help
```

以下为两台电脑各自的启动命令。本机 R 已完成，请勿重复运行。

```powershell
# 电脑 1
uv run --frozen train_residual.py --group Q3 --steps 10000000 --seed 42

# 电脑 2
uv run --frozen train_residual.py --group R --steps 10000000 --seed 42
```

每累计 100 万步保存并评估一次。每次采集 2,048 步，实际步数向上取整。检查 `step_*.zip` 和配套的 `eval_*.csv`，日志会记录命中数。第一次运行从头开始。续训前确认原进程已停，用相同命令加 `--resume`，步数指累计目标。代码会检查配置和源码哈希，并按实际步数选择存档。完整运行说明见 [实验 README](panda-quantum-study/README.md)。

## 之前讨论了什么

### 机械臂、奖励和 PPO

**用户问**　“但是输出是关节位置，怎么能控制速度”

**讨论结论**　当前控制采用绝对关节位置。Actor 给出 7 维动作，裁剪到 [−1, 1] 后分别映射为七个关节的目标角。关节角速度由位置控制器和仿真动力学产生。环境每步推进 0.002 秒，最多 1500 步，即 3 秒。夹爪中心距真实目标第一次小于 5 mm 即成功，任务没有要求保持到达姿态。相关实现见 [reach_env.py](panda-quantum-study/reach_env.py) 和 [reach_reward.py](panda-quantum-study/reach_reward.py)。

**用户问**　“反向传播更新网络参数不是为了减小loss吗”，还问过每次采集 512 步会不会错过第 700 步附近的数据。

**讨论结论**　策略追求更高的期望折扣回报。PPO 实现中，Actor 最小化裁剪代理目标的负值，Critic 用均方误差拟合回报目标。当前总损失为策略损失加 0.5 倍价值损失，熵系数为零。4 个环境各采集 512 条，合计 2048 条。每轮打乱后分成 8 批，每批 256 条，重复 10 轮，通常共 80 次参数更新。一次采样结束后，未结束的回合会从原状态继续。不要把采集长度当作回合长度。

### 从经典基线到量子策略

**用户希望**　对比奖励函数和状态空间，考虑在论文中引入量子强化学习，先使用现有电路做适配并保留原项目。

| 项目或组别 | 主要区别及记录 |
| --- | --- |
| [panda-reach](panda-reach/) | 早期基线与仿真资源。整个 panda 根目录共用一个仓库 |
| [panda-reward-study](panda-reward-study/) | 测试进度奖励、距离代价、成功奖励及辅助惩罚。训练计划与已完成节点分开看 |
| [panda-control-study](panda-control-study/) | 绝对目标关节角和增量控制对比 |
| [panda-observation-study](panda-observation-study/) | A 为关节角和目标位置共 10 维。B 追加三维相对位移，合计 13 维。C 再加七个关节角速度，合计 20 维 |
| Q1、Q2 | 沿用 B 的观测、奖励和经典 Actor。Q1 读一个量子测量值，Q2 读四个。电路来自 [CleanQRL](panda-quantum-study/third_party/cleanqrl/README.md)，由 PennyLane 在 CPU 上模拟 |
| R、Q3 | 都保留 B 的完整 Critic，并行增加残差。R 使用两个无偏置的 4×4 线性层和 tanh，Q3 使用两层四量子比特电路。两个核心各 32 个参数 |

**用户问**　“残差 Critic 是什么意思”

**讨论结论**　最终价值为 `V = Vc + 0.1 × Vr`。经典主干和残差分支通过同一个价值损失联合更新。两组最后一层残差读出从零开始，初始预测与 B 相同。Actor 为 37,390 个参数，Critic 为 38,182 个参数。量子分支只参与训练中的价值估计，回放时直接用 Actor。见 [策略代码](panda-quantum-study/residual_policy.py) 和 [测试](panda-quantum-study/test_residual_policy.py)。

### 为什么接近了却不成功

**用户问**　“难道机械臂停在原地的意思吗”

**实测**　Q2 的 1000 万步策略在目标种子 10026 上，最后半秒离目标约 9.79 mm，夹爪累计移动仅约 0.00011 mm。在原 100 个目标中有 97 个进入 50 mm 范围，只有 3 个进入 5 mm。部分回合存在持续定位偏差。

**解决思路**　在 50 mm 范围内积累真实位置误差，增益每秒 4，修正 Actor 看到的目标坐标和相对位移，离开该范围后清零。仿真和成功判定始终使用真实目标。下表对比了同一训练种子 42 的 1000 万步模型，每个测试集各 100 个目标。表中的补偿指上限 100 mm。

| 测试目标种子 | B 原策略 | B 加补偿 | Q2 原策略 | Q2 加补偿 |
| --- | ---: | ---: | ---: | ---: |
| 10000–10099 | 20% | 80% | 3% | 87% |
| 52000–52099，留出集 | 9% | 90% | 1% | 80% |

详见 [积分补偿实验](panda-quantum-study/goal_feedback.md)、[B 的原始结果](panda-observation-study/checkpoints/observations/B/eval_10000000.csv) 和 [Q2 汇总](panda-quantum-study/checkpoints/formal/summary.csv)。两组都从补偿中受益，当前数据不足以证明量子优势。R、Q3 的正式训练和默认测试保持原有控制方式，积分补偿另做对照。

### 双机和文件同步

**用户问**　“现在是要训练两个模型吗，我有两台电脑，可以分别训练一个模型，用git创建分支训练另一个在合并就行吗”

**用户要求**　“模型和log都不用排除”，并希望换电脑、新开对话时能知道项目进展。

**约定**　两台电脑使用同一版 master。Git 管理模型、日志、CSV、配置、代码和依赖。虚拟环境、临时文件、论文和实验媒体留在本地。两台电脑分别提交各自组的文件，无需合并模型权重。训练期间可执行 `git fetch`，等进程停止再更新工作区。Git 只同步提交过并推送的文件，不能在另一台机器实时看到未提交的训练进度。详见 [同步操作](README.md)。

## 本次验证和下一步

短测每组 32,768 步，种子 42，测试种子 20000–20031。两组的 32 个目标坐标逐项一致。六项自动测试通过，包括梯度、保存载入和短程续训一致性。

| 组别 | 训练速率约为 | 成功数 | 最近距离中位数 | 记录 |
| --- | ---: | ---: | ---: | --- |
| R | 1917 步/秒 | 0/32 | 451.36 mm | [日志](panda-quantum-study/logs/R_pilot_seed_42.log) · [测试数据](panda-quantum-study/checkpoints/R/pilot_seed_42/eval_32768.csv) |
| Q3 | 243 步/秒 | 0/32 | 445.57 mm | [日志](panda-quantum-study/logs/Q3_pilot_seed_42.log) · [测试数据](panda-quantum-study/checkpoints/Q3/pilot_seed_42/eval_32768.csv) |

两组在同一台电脑并行短测。短测用于确认流程，不能据此判断最终性能。论文实验先比较 B、R、Q3 在相同步数和测试目标下的原始成功率、定位误差、动作饱和、路径长度和耗时，再比较加入补偿后的表现。后续可用配对训练种子 42、123、456 复测，视成本再加 789、1024。训练种子和测试目标种子要分别记录。

用户偏好中文讲解，结合项目代码、公式和数字举例。长训成本高，开始前先做短测并说明预计耗时。启动后给出日志和存档路径即可，用户会在需要时询问进度。每次有重要进展时，更新交接日期、完成节点、结果链接和待办事项。

### 2026 年 12 月 31 日 · Xeon Silver 4110 本机测速

双路 Xeon Silver 4110 上依次运行 R、Q3，沿用上面的短测配置。两个存档均为 32,768 步，32 个目标坐标逐项一致，均为 0/32。项目环境的两项残差策略测试通过。此次测速时尚未开始正式训练。

| 组别 | 训练步/秒 | 训练用时 | 保存及评估用时 | 最近距离中位数 | 预计 1000 万步含评估 | 记录 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| R | 1302.7 | 25.16 秒 | 33.45 秒 | 447.45 mm | 约 2 小时 25 分 | [日志](panda-quantum-study/logs/R_xeon4110_pilot_seed_42.log) · [评估](panda-quantum-study/checkpoints/R/xeon4110_pilot_seed_42/eval_32768.csv) |
| Q3 | 207.6 | 157.84 秒 | 35.77 秒 | 448.50 mm | 约 13 小时 42 分 | [日志](panda-quantum-study/logs/Q3_xeon4110_pilot_seed_42.log) · [评估](panda-quantum-study/checkpoints/Q3/xeon4110_pilot_seed_42/eval_32768.csv) |

按短测速度及 10 次各 100 个目标估算，本机依次运行约 16 小时 7 分。短测每回合均跑满 1500 步，正式评估若提前成功会缩短用时。本机未测并行速度。若沿用双机方案且另一台仍能达到此前短测速率，建议本机负责 R，另一台负责 Q3，本机现已按此分工启动 R。

### 2026 年 12 月 31 日 · RTX 3090 与同环境 CPU 测速

本机两张 RTX 3090 各 24 GB，实测使用物理编号 1 的单卡。驱动 550.127.05 无法运行锁文件中的 CUDA 13 版 PyTorch。另建临时环境使用 Python 3.11.18、PyTorch 2.6.0+cu124、SB3 2.7.0、Gymnasium 1.2.3、MuJoCo 4.2.0、PennyLane 0.45.1。正式依赖和训练入口保持原样。

[测速脚本](panda-quantum-study/benchmark_residual.py) 使用种子 42，4 环境，每轮 2048 步，批量 256，训练 16 轮。两个进程分别绑定不同 CPU 插槽，各用一个 Torch 线程，GPU 进程设置 CUDA_VISIBLE_DEVICES=1。计时包括采样及更新，排除保存与评估。Q3 在 GPU 显式准备相同的全零初态，批量 4 和 256 的核心输出及平均输出梯度与 CPU 核对通过。

| 组别 | [CPU 步/秒](panda-quantum-study/logs/benchmark_xeon3090_cpu.log) | 单卡步/秒 | 单卡吞吐量降幅 | 单卡 1000 万步纯训练估算 |
| --- | ---: | ---: | ---: | ---: |
| R | 1251.86 | [804.15](panda-quantum-study/logs/benchmark_xeon3090_cuda.log) | 35.8% | 3 小时 27 分 |
| Q3 | 178.40 | [124.72](panda-quantum-study/logs/benchmark_xeon3090_q3_cuda.log) | 30.1% | 22 小时 16 分 |

[Q3 显卡采样](panda-quantum-study/logs/benchmark_xeon3090_q3_gpu.csv) 60 次平均利用率 7.6%，峰值 12%。[四份测速模型](panda-quantum-study/checkpoints/benchmark/) 各 32,768 步，未做成功率评估，不用于正式续训。当前配置建议沿用原项目 CPU 训练，排期参考上节锁定环境测速。此次测速时尚未开始正式训练。

### 2026 年 12 月 31 日 · R 正式训练启动

本机 Xeon Silver 4110 使用项目锁定环境，从头训练 R，代码版本 `aeac752`。用户级服务 `panda-r-seed42.service` 在后台运行，可用 `systemctl --user status panda-r-seed42` 核对。已确认 [正式配置](panda-quantum-study/checkpoints/R/seed_42/config.json) 和首轮 2,048 步恢复存档可读。下一节点评估为累计 100 万步，测试种子 10000–10099，关闭积分补偿。后续以 [正式日志](panda-quantum-study/logs/R_seed_42.log) 和 [模型及评估目录](panda-quantum-study/checkpoints/R/seed_42/) 为准。Q3 留给另一台电脑。

### 2026 年 12 月 31 日 16:30 · R 已完成 400 万步评估

R 正式训练仍在运行。已核对[日志](panda-quantum-study/logs/R_seed_42.log)与四组存档及 CSV。100、200、300、400 万步分别成功 2、8、4、14 次（各 100 个目标），最近距离中位数依次为 23.46、16.66、18.34、10.47 mm。[400 万步 R](panda-quantum-study/checkpoints/R/seed_42/eval_4000000.csv) 有 47 个目标进入 10 mm，94 个进入 50 mm。[同一步数 Q2](panda-quantum-study/checkpoints/formal/Q2/eval_4000000.csv) 为 5/100，最近距离中位数 17.65 mm。两组目标坐标和实际步数逐项一致。下一步等 500 万步评估完成，与 [B 同步数结果](panda-observation-study/checkpoints/observations/B/eval_5000000.csv) 对照。不要用 Q2 代替 Q3 判断残差分支的量子优势。

### 2026 年 12 月 31 日 16:35 · R 与 B 的 500 万步对照

用户指出 R 应优先跟 B 比。B 与 R 检验增加经典残差的作用，R 与 Q3 检验参数量相同时替换为量子核心的作用。两组训练种子 42，实际均为 5,001,216 步，100 个目标坐标逐项相同。[B](panda-observation-study/checkpoints/observations/B/eval_5000000.csv) 和 [R](panda-quantum-study/checkpoints/R/seed_42/eval_5000000.csv) 各成功 13、15 次，其中共同成功 3 次。最近距离中位数各为 8.58、9.76 mm，路径长度中位数各为 0.754、1.637 m，平均动作饱和比例各为 17.61%、34.74%。R 多命中 2 个目标，尚不能认定有稳定改善。下一个两组共有的评估节点是 1000 万步。

### 2027 年 1 月 1 日 · R 正式训练完成

[日志](panda-quantum-study/logs/R_seed_42.log)显示训练于 2026 年 12 月 31 日 17:58 完成，耗时约 2 小时 39 分。10 个节点的模型及评估已核对。种子 42，未加积分补偿。[B](panda-observation-study/checkpoints/observations/B/eval_10000000.csv) 与 [R](panda-quantum-study/checkpoints/R/seed_42/eval_10000000.csv) 实际均为 10,000,384 步，100 个测试目标逐项一致。

| 指标 | B | R |
| --- | ---: | ---: |
| 进入 50 mm | 86 | 98 |
| 进入 10 mm | 39 | 23 |
| 进入 5 mm | 20 | 9 |
| 最近距离中位数 | 12.77 mm | 16.12 mm |
| 终止距离中位数 | 17.85 mm | 19.52 mm |
| 路径长度中位数 | 0.857 m | 0.893 m |
| 平均动作饱和比例 | 21.56% | 39.32% |

[逐目标配对](panda-quantum-study/checkpoints/R/seed_42/paired_B_R_10000000.csv)中仅 B 成功 16 个，仅 R 成功 5 个，均成功 4 个。R 在全部 100 个目标上的动作饱和比例都高于 B。R 最佳成功率为 [500 万步](panda-quantum-study/checkpoints/R/seed_42/eval_5000000.csv)的 15%，这 15 个成功目标与最终 9 个没有交集。本次未见残差改善最终成功率，原因待验证。下一步核对另一台机器的 Q3 正式结果，按相同步数和种子比较 B、R、Q3，另做留出集与积分补偿对照。
