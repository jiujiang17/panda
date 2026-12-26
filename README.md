# Panda 机械臂到达指定位置

在 MuJoCo 中让 Panda 七轴机械臂的夹爪中心 `ee_center_body` 靠近指定的世界坐标。蓝球标出目标，**末端距球心小于 5 毫米**即暂停。只判断位置，不要求保持、指定朝向或避障。仅用于仿真。

## 第一次运行

用 VS Code 打开包含本文件的 panda-reach 文件夹，在终端运行以下命令。项目使用 Python 3.12 和 uv，模型和权重已附带，无需训练。

```powershell
uv sync --locked --python 3.12
uv run run.py --goal 0.50 0.30 0.25
```

三个数字依次为 X、Y、Z，单位是米。看完关闭仿真窗口即可退出。要改变目标只改三个数字，省略参数默认使用上面的坐标。

| 想做什么 | 命令 |
|---|---|
| 更换目标，不打开窗口 | `uv run run.py --goal 0.60 -0.25 0.24 --headless` |
| 按原任务分布随机抽一个目标 | `uv run run.py --random --seed 42` |
| 只用原版 PPO 初版权重，试一个已验证的点 | `uv run run.py --mode ppo --random --seed 5` |
| 对照原脚本的 v3 权重 | `uv run run.py --mode ppo --weights panda_ppo_reach_target_v3.zip` |
| 只用逆运动学 | `uv run run.py --mode ik` |

程序报告最近距离和步数。若 1500 步内没有到达，返回未到达，退出码为 1。这可能是控制器没有收敛，不能仅凭超时断定目标在机械臂工作范围外。

## 阅读顺序

1. 打开 [run.py](run.py) 的 `reach()`。调用 `reset(options={"goal": [x, y, z]})` 设置目标，再反复计算动作、调用 `env.step(action)`，直到到达或超时。
2. 打开 [reach_env.py](reach_env.py) 的 `reset()`。前 7 个关节回到初始姿态。观察是 7 个实际关节角加 3 个目标坐标，形状为 `(10,)`。
3. 看 `step()`。PPO 输出 7 个范围在 [−1, 1] 的数，分别映射到每个关节的**绝对目标角**，写入 `data.ctrl[:7]`。推进物理仿真后刷新末端位置，再用欧氏距离判断是否到达。
4. [policy.py](policy.py) 按原网络结构读取压缩包中的网络权重，跳过旧 gym 环境的序列化对象。[train.py](train.py) 负责 PPO 训练，训练过程中由框架调用环境。

## 为什么默认使用 hybrid

原项目的 [Panda 模型](model/panda.xml) 和两个原版检查点均保留。本机测试中，原脚本默认的 v3 对多个目标收敛到了相近的错误位置。初版 PPO 能接近目标，但也会停在 5 毫米以外。

默认模式先用初版 PPO。当距离小于 8 厘米或已执行 200 步时，切换到新增的阻尼最小二乘逆运动学。它用末端位置误差和雅可比矩阵计算关节修正量，通过同一组执行器移动机械臂。**评估网络本身时请使用 `--mode ppo`**，混合模式的成功率包含了逆运动学的贡献。

## 自己训练（可选）

```powershell
uv run train.py --steps 200000 --out trained.zip
uv run run.py --mode ppo --weights trained.zip --random --seed 5
```

从已有网络权重开始可给训练命令加 `--init panda_ppo_reach_target.zip`。此时重新建立优化器。默认一个环境，每轮采样 512 步，实际训练按完整轮次结束。可用 `--envs 4` 增加环境数。短训练只适合验证流程，不能保证达到原模型效果。输出路径必须是尚不存在的 zip 文件。

## 来源与调整

提取自 mujoco-learning-main 的 `rl_panda_reach_target_high_profile.py`、`assets/model/rl_reach_target_checkpoint` 和 `model/franka_emika_panda`。模型只包含 scene.xml、panda.xml 及引用的网格。代码保留 [MIT 许可](LICENSE)，Panda 模型保留 [Apache 2.0 许可](model/LICENSE)。

适配 Gymnasium 和 Windows，移除了 /tmp 标记文件及强制 fork。新增固定目标、无窗口运行和逆运动学控制。训练沿用距离、直线偏差、姿态、接触和动作平滑等奖励项，改用末端局部 Z 轴计算朝下夹角，每回合重置历史量，用固定步数替代墙钟超时。新版训练过程与原脚本存在差异。
