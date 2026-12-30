# Panda 机械臂奖励函数对照实验

本目录保存原奖励与候选奖励的实验代码和短测结果。长时间训练尚未开始。原项目位于同级的 `panda-reach` 文件夹，两份代码互相独立。

## 文件位置

| 文件或目录 | 用途 |
|---|---|
| [reach_reward.py](reach_reward.py) | 改进奖励，继承原环境 |
| [reach_env.py](reach_env.py) | 原始奖励、仿真控制和成功条件 |
| [reward_study.py](reward_study.py) | 两组训练、阶段保存、评估和恢复 |
| [evaluate_rewards.py](evaluate_rewards.py) | 固定目标对比和 CSV 汇总 |
| [reward_study.md](reward_study.md) | 短测结果、耗时估算、正式节点与命令 |
| [checkpoints/reward_pilot/progress](checkpoints/reward_pilot/progress) | 改进奖励的两份短测模型和评估明细 |
| [checkpoints/reward_pilot/original](checkpoints/reward_pilot/original) | 原奖励的两份短测模型和评估明细 |
| [summary.csv](checkpoints/reward_pilot/summary.csv) | 两组在 32 个相同目标上的比较 |
| [train.py](train.py)、[policy.py](policy.py)、[run.py](run.py) | 单组训练、网络配置和仿真演示 |
| [test_reward_study.py](test_reward_study.py) | 自动测试 |
| [model](model) | MuJoCo 场景、机械臂模型及模型许可 |

根目录的 `panda_ppo_reach_target.zip` 是原项目的默认预训练权重。两组短测均从头训练，未使用该权重。正式模型将保存在本目录的 `checkpoints/reward_full/`。

## 查看改进奖励的短测模型

在本目录打开 PowerShell。本机可直接复用原项目的解释器。

```powershell
..\panda-reach\.venv\Scripts\python.exe run.py --mode ppo --weights checkpoints/reward_pilot/progress/step_131072.zip --random --seed 42
```

若将本目录单独移到其他位置，先在本目录执行 `uv sync --locked --python 3.12`，再将上方命令中的解释器路径替换为 `.\.venv\Scripts\python.exe`。不指定权重和模式会运行默认的初版 PPO 与 IK 混合控制。

代码和模型沿用上游 mujoco-learning-main 的 Panda 到达任务，许可见 [LICENSE](LICENSE) 和 [model/LICENSE](model/LICENSE)。
