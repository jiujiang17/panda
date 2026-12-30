# Panda 机械臂量子 Critic 对照实验

## Q2 正式对照

Q2 从头训练至累计 1000 万步，种子 42。它沿用 B 和 Q1 的 13 维观测、经典 Actor、绝对关节角控制、奖励函数与 PPO 配置。没有接入推理阶段的自适应限幅。新增 [variants.py](variants.py) 负责构建和加载 Q2，保留 Q1 存档依赖的原始文件。

Q2 的 Critic 使用 13 → 64 → 4 的经典编码层，通过 arctan 生成角度。两层 CleanQRL 电路输出四个比特各自的 Z 期望值，经过 4 → 64 → 1 的经典读出得到状态价值。调用电路时使用的 actor 参数只用于选择多比特测量，决策分支仍为经典网络。Critic 有 1,573 个参数，Actor 有 37,390 个，总计 38,963 个。

- 初次启动用 `.\.venv\Scripts\python.exe -u train_q2.py`。仅在原进程已停止后，用同一命令加 `--resume` 续训。无需在已有任务运行时重复启动。
- 进度见 [前 500 万步](logs/Q2_5M.log) 和 [续训至 1000 万步](logs/Q2_10M.log)，错误日志分别为 [前段](logs/Q2_5M.err.log) 和 [后段](logs/Q2_10M.err.log)。续训命令为 `.\.venv\Scripts\python.exe -u train_q2.py --resume --until 10`，正在训练或已安排自动续训时无需手动运行。[存档目录](checkpoints/formal/Q2) 每 100 万步保留一个模型和一份评估，过程存档 latest.zip 供中断恢复。PPO 实际步数按 2,048 向上取整。
- 每个节点都用目标种子 10000 到 10099。对比 Q1 时请用其 100 个目标的复测数据，避免与 pilot 的 32 个目标混用。达到 100 万步后可用 `.\.venv\Scripts\python.exe run.py --group Q2 --folder checkpoints/formal --steps 1000000 --random --seed 10032` 回放。
- [奖励核查脚本](audit_reward.py) 对 Q1 500 万步存档重放 100 个回合，[逐回合统计](logs/Q1_5M_reward_audit.csv) 中各分项是未折扣累计值，discounted 是从初始时刻计算的折扣回报。共核对 148,976 步，分项重算与环境输出一致。唯一成功的回合在第 476 步达到目标，成功奖励对初始回报的贡献为 20 × 0.99⁴⁷⁵ ≈ 0.169。该值不等于临近成功时的学习信号。建议另开实验单独检验折扣因子对到达精度的影响。

在此目录内分别运行 B 和 Q1。复用的是 CleanQRL 的量子电路，PPO 数据采集和更新沿用 Stable-Baselines3。仿真环境、奖励和模型资产来自 panda-observation-study。新目录内的实验从头训练，不读取旧模型。

## 两组的区别

| 项目 | B | Q1 |
|---|---|---|
| 观测 | 7 个关节角、目标坐标、目标相对夹爪的位移 | 相同 |
| Actor | 13 → 256 → 128 → 7，ReLU，另有 7 个可训练对数标准差 | 相同 |
| Critic | 13 → 256 → 128 → 1 | 13 → 4 → arctan → 4 比特、2 层量子电路 → 单个 Z 期望值 → 线性读出 |
| 可训练参数 | 73,999 | 37,480 |

Q1 的 Critic 共 90 个可训练参数。编码层 56 个，电路内输入缩放和旋转角各 16 个，最后的线性层 2 个。policy.py 在创建优化器时重新绑定实际参与训练的参数。相同种子下，Actor 初始权重逐项相同，训练中的优势估计由各自的 Critic 提供。评估时 policy.predict 只运行 Actor。

使用 PennyLane default.qubit 进行 CPU 状态向量仿真，通过 PyTorch 反向传播。没有调用量子硬件。输入缩放和旋转角的梯度可以在 test_quantum.py 中验证。电路的单个测量值在 [-1, 1] 内，最终价值范围还依赖线性读出的权重和偏置。长训时建议同时观察价值估计误差与成功率。

## 运行

PowerShell 先进入本目录。新机器可用 `uv sync --frozen --python 3.12` 恢复独立环境。建议顺序执行，避免多个进程同时加载 PyTorch、量子模拟器和 MuJoCo。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe test_quantum.py
.\.venv\Scripts\python.exe run.py --group Q1 --steps 32768 --random --seed 20000 --headless
```

去掉 `--headless` 可以打开 MuJoCo 窗口。默认查找 checkpoints/pilot。指定其他实验时用 `--folder` 选择包含组别子目录的路径。

从头复现实验可另选空目录。两个命令分别训练 32,768 步，各自评估同一批 32 个目标。

```powershell
.\.venv\Scripts\python.exe -u study.py --group Q1 --out checkpoints/repeat
.\.venv\Scripts\python.exe -u study.py --group B --out checkpoints/repeat
```

在已有短测上续训到累计 131,072 步的命令如下。命令仅供后续使用。

```powershell
.\.venv\Scripts\python.exe -u study.py --group Q1 --resume --steps 131072
```

- 每个环境采集 512 步，共 4 个环境，批内每次取 256 条，训练 10 轮。学习率 0.0002，默认训练种子 42。目标步数向上取整到 2,048 的整数倍。
- 每完成最多 32,768 步写一次存档，过程存档是 latest.zip，目标存档是 step_目标步数.zip。续训选择实际步数最多的存档。只用可信的本地存档续训。
- 短测目标种子 20000 至 20031。正式实验加 `--full`，默认使用 checkpoints/formal，目标种子 10000 至 10099。两个集合分开评估。每回合最多 1500 步，首次小于 5 mm 即成功。
- evaluate.py 复用原实验的逐回合指标。查看 checkpoints/pilot/summary.csv 和各组的 eval_32768.csv。若评估中断可运行 `.\.venv\Scripts\python.exe evaluate.py checkpoints/pilot` 补齐缺失数据。
- checkpoint.py 沿用原实验恢复仿真、优化器和随机数状态的方式。续训前检查配置和核心代码。新的实验参数或结构应换用新目录。

## 首次短测记录

同一台机器先运行 Q1，再运行 B。训练种子均为 42，同一批 32 个目标。下表训练计时包含 PPO 更新，不含评估。Q1 训练期间另一个测试进程曾因内存不足退出，因此耗时仅供本机规划参考。

| 组别 | 训练步数 | 训练秒数 | 步/秒 | 成功数 | 最近距离中位数 | 终止距离中位数 |
|---|---:|---:|---:|---:|---:|---:|
| B | 32,768 | 14.82 | 2,211.6 | 0/32 | 446.15 mm | 499.08 mm |
| Q1 | 32,768 | 214.83 | 152.5 | 0/32 | 411.58 mm | 596.35 mm |

每个模型使用 16 批采样数据，共执行 1,280 次优化器更新。Q1 的电路旋转角向量相对初始值的二范数变化为 0.7262。该变化说明电路参数参与了优化。两个模型都处于训练早期，数据不足以说明量子优势。若做正式比较，还应加入参数规模相近的经典 Critic 对照并重复多个随机种子。

- [汇总](checkpoints/pilot/summary.csv) · [Q1 训练日志](logs/Q1_32768.log) · [B 训练日志](logs/B_32768.log)
- [电路来源及许可](third_party/cleanqrl/README.md) · [量子层](quantum_layer.py) · [策略](policy.py)
