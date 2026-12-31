# Panda 机械臂量子 Critic 对照实验

## R 和 Q3 的配对实验

先读 [项目交接与对话纪要](../AGENTS.md)。两组都保留 B 的 Actor 和 Critic，在价值分支上加一个残差，最终价值为 `Vc + 0.1 × Vr`。训练和默认评估均关闭积分补偿。只在训练期间使用额外的价值分支，直接回放只需要经典 Actor。

| 部分 | R 经典残差 | Q3 量子残差 |
| --- | --- | --- |
| 编码 | 13 → 64 → 4，取 arctan | 相同 |
| 核心 | 两个无偏置 4 → 4 线性层，各接 tanh | 两层四量子比特电路，测量四个 Z 期望值 |
| 核心参数 | 32 | 32 |
| 读出 | 4 → 64 → 1，最后一层初始化为零 | 相同 |
| 总参数 | 75,572 | 75,572 |

Actor 为 37,390 个参数，Critic 为 38,182 个参数，含 1,573 个残差参数。同一训练种子下，两组从与 B 相同的初始策略和价值预测出发。PPO 使用 4 个环境、每环境 512 步，每次采集 2,048 条样本，随机分成 8 个大小为 256 的小批次，重复 10 轮。折扣系数为 0.99，学习率为 0.0002。实现见 [residual_policy.py](residual_policy.py) 和 [train_residual.py](train_residual.py)。

### 启动和续训

在本目录执行 `uv sync --frozen --python 3.12`。先核对两台电脑的 `git rev-parse HEAD`。每台电脑只运行分配给自己的命令。两组共用一个分支，各自从头训练，正式训练每到累计 100 万步以及命令指定的终点保存模型，并在同一批 100 个目标上评估。

```powershell
# 电脑 1
uv run --frozen train_residual.py --group Q3 --steps 10000000 --seed 42

# 电脑 2
uv run --frozen train_residual.py --group R --steps 10000000 --seed 42
```

| 内容 | Q3 | R |
| --- | --- | --- |
| 正式存档目录 | `checkpoints/Q3/seed_42/` | `checkpoints/R/seed_42/` |
| 正式日志 | `logs/Q3_seed_42.log` | `logs/R_seed_42.log` |
| 短测目录 | `checkpoints/Q3/pilot_seed_42/` | `checkpoints/R/pilot_seed_42/` |
| 短测日志 | [Q3 短测](logs/Q3_pilot_seed_42.log) | [R 短测](logs/R_pilot_seed_42.log) |

- `--steps` 指累计目标，实际步数按完整的 2,048 步采样批次向上取整。每个存档目录都有配置和源码指纹 `config.json`、阶段模型 `step_步数.zip` 与逐目标测试 `eval_步数.csv`。过程存档 `latest.zip` 可能早于阶段模型。续训会按内部实际步数选择最新的一份。
- 需要中断时等进度写入后停止进程。确认两台电脑都没有在运行同一组同一种子后，给同一启动命令加 `--resume`。恢复使用已保存的模型、优化器、仿真及随机数状态。更换种子会创建独立目录。不要覆盖另一台电脑已写入的同名实验。
- 正式评估使用 10000–10099。短测用 `--pilot`，默认 32,768 步，目标为 20000–20031。已有短测模型可直接回放。需要复现短测时可选新种子。两个组的测试目标保持一致。
- 日志的 `actor_loss` 和 `critic_loss` 是最近一次 PPO 更新的策略损失和价值损失。 `mean_abs_correction` 是更新后在该批前 256 条观测上测得的平均绝对修正量，包含 0.1 系数。它表示残差输出大小，不能单独用来证明性能提升。

```powershell
# 只读查看正式日志。Ctrl+C 退出日志查看
Get-Content logs/Q3_seed_42.log -Tail 10 -Wait

# 回放已保存的短测模型。去掉 --headless 可打开仿真窗口
uv run --frozen run.py --group Q3 --folder checkpoints/Q3/pilot_seed_42 --steps 32768 --random --seed 20000 --headless

# 正式训练已有 100 万步存档后，按训练种子 42、测试种子 10032 回放
uv run --frozen run.py --group R --train-seed 42 --steps 1000000 --random --seed 10032 --headless

# 检查三代策略的梯度、初始条件和续训
uv run --frozen python -m unittest -v test_residual_policy test_quantum test_q2
```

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
