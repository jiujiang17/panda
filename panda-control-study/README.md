# Panda 关节控制对照实验

本目录保留两种纯 PPO 控制方式，评估和回放都按模型所在的组别选择执行器映射。两个模型结构相同，混用控制器会改变动作含义。

## 实验设计

| 项目 | 绝对角组 absolute | 增量角组 delta |
| --- | --- | --- |
| 目标角 | q_min + (a + 1) × (q_max − q_min) / 2 | clip(q_actual + 0.10 × a, q_min, q_max) |
| 实现 | [reach_env.py](reach_env.py) 中的 target_angles | [reach_reward.py](reach_reward.py) 中的 DeltaReachEnv.target_angles |
| 100 万步模型 | [absolute](checkpoints/control_full/absolute/step_1000000.zip) | [delta](checkpoints/control_full/delta/step_1000000.zip) |

动作 a 经逐关节裁剪，取值为 [−1, 1]。增量组以本步实测关节角为基准，0.10 rad 约为 5.73°，表示目标偏移上限。每步仿真推进 0.002 秒，实际运动量由动力学决定。两组的动作平滑惩罚都基于裁剪后的归一化动作。

- 随机种子 42，从头训练。10 维观测包括 7 个关节角和 3 个目标坐标。网络结构、初始化和 PPO 超参数相同。
- 各组用 4 个环境，每个环境每轮采集 512 步。批大小 256，每轮更新 10 遍，学习率 0.0002，折扣因子 0.99。
- 两组共用 [ProgressReachEnv 的奖励](reach_reward.py)，包含靠近奖励、距离成本、成功奖励及路径长度、近目标速度、动作变化、姿态、越限、接触、超时惩罚。
- 测试种子为 10000 至 10099。首次距离小于 5 mm 算成功，每回合最多 1500 步。纯 PPO 使用确定性动作，无 IK 辅助。每组仅有一个训练种子，结果用于初筛。
- 保存完整采样批次，模型名按计划步数标注，actual 列记录真实训练步数。每个里程碑模型包含优化器、随机数和仿真状态，可以续训。

## 查看结果

[两组汇总](checkpoints/control_full/summary.csv) · [逐目标对照](checkpoints/control_full/paired_1000000.csv) · [并排回放](../实验图与视频/04_增量角与绝对角_100万步_回放.mp4)

两组均在 1,001,472 步停止，未启动 500 万步训练。对照脚本核实了初始化参数、训练配置、实际步数和全部目标坐标一致。

| 指标 | 绝对角组 | 增量角组 |
| --- | ---: | ---: |
| 成功回合 | 0/100 | 0/100 |
| 曾进入 80 mm 范围 | 51/100 | 0/100 |
| 最近距离中位数 | 78.25 mm | 227.43 mm |
| 终止距离中位数 | 161.40 mm | 341.22 mm |
| 末端路程中位数 | 1.087 m | 0.665 m |
| 归一化动作饱和比例 | 24.45% | 15.22% |
| 首步动作向量种类数 | 100 | 100 |

100 个目标上，增量组的运动路程均较短，最近距离和结束距离均较大。两组在第 300 步时都比起点更接近目标。当前设置降低了动作饱和比例，但没有改善到达精度。两组都未复现原 1 亿步模型首步动作完全相同的现象，因此本次短测无法判断长期训练时能否避免该问题。

视频左列为增量角组，右列为绝对角组。上下两排沿用先前回放的种子 10059 和 10003，统计结果取自全部 100 个目标。

- median_min_mm 表示每回合最近距离的中位数，median_final_mm 表示各回合结束距离的中位数。min_improvement_mm 为绝对角组最近距离减去增量角组最近距离，正值表示增量组更近。
- closer300 统计第 300 步时比起点更接近目标的回合数。提前成功则使用终止状态。median_path_m 为末端累计运动路程中位数。
- mean_sat_pct 先按回合统计 7 个动作分量中达到 ±1 的比例，再对 100 回合取平均。该指标衡量归一化动作饱和，不能直接换算成实际关节触及机械限位的比例。distinct_first 为裁剪后首步动作的不同向量数。

## 运行

以下 PowerShell 命令从本目录执行。示例复用同级 panda-reach 的 Python 环境。

```powershell
$py = "..\panda-reach\.venv\Scripts\python.exe"
& $py -B run.py --control delta --random --seed 10059
& $py -B run.py --control absolute --random --seed 10059
```

给回放命令增加 `--headless` 可无窗口打印结果。使用 `--steps` 选择其他里程碑，默认 1000000。

```powershell
& $py -B -m unittest -v test_control
& $py -B evaluate_rewards.py checkpoints/control_full
& $py -B compare.py --steps 1000000
```

## 复现与续训

在新目录从头训练两组至 100 万步，在已有目录续训至累计 500 万步，分别使用下面两条独立命令。第二条会消耗额外训练时间。

```powershell
& $py -B -u reward_study.py --full --control both --seed 42 --envs 4 --until 1 --out checkpoints/repeat_1m
& $py -B -u reward_study.py --full --control both --seed 42 --envs 4 --until 5 --resume
```

每次只训练至指定节点，完成后运行 `compare.py --steps 5000000` 可比较两组的 500 万步结果。续训前会校验源文件与配置，原始长训练在同级 panda-reward-study 内独立保留。

原实验暂停在 116,025,344 步。若需继续原计划，从本目录执行以下命令。该命令会继续至原计划终点 4 亿步。

```powershell
Push-Location ..\panda-reward-study
& ..\panda-reach\.venv\Scripts\python.exe -B -u reward_study.py --full --reward progress --seed 42 --envs 4 --resume
Pop-Location
```
