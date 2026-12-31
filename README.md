# Panda 机械臂强化学习

**换电脑或新开对话时，先读 [AGENTS.md 项目交接与对话纪要](AGENTS.md)。** 当前实验为 R 和 Q3，具体参数、断点续训和回放见 [量子实验说明](panda-quantum-study/README.md)。

整个 `panda` 目录共用一个 Git 仓库。每台电脑各克隆一份，可以在同一版本上同时训练不同模型。用 VS Code 打开最外层的 `panda`，在所选实验目录中运行命令。

| 目录 | 用途 |
| --- | --- |
| [panda-reach](panda-reach/) | 基础环境与 PPO 基线 |
| [panda-reward-study](panda-reward-study/) | 奖励函数对比 |
| [panda-control-study](panda-control-study/) | 绝对位置与增量控制对比 |
| [panda-observation-study](panda-observation-study/) | A、B、C 三组观测对比 |
| [panda-quantum-study](panda-quantum-study/) | 经典与量子混合网络实验 |

## 第二台电脑首次训练

安装 Git 和 uv。在准备存放工程的父目录打开终端。已有仓库时跳过克隆步骤。

```powershell
git clone https://github.com/jiujiang17/panda.git panda
cd panda
git rev-parse --short HEAD
cd panda-quantum-study
uv sync --frozen --python 3.12
uv run --frozen train_residual.py --help
```

计划由电脑 1 训练 Q3，电脑 2 训练 R。确认两台电脑代码版本相同后，在各自的终端中只运行分配给自己的那一组。以下为电脑 2 的正式训练命令。

```powershell
uv run --frozen train_residual.py --group R --steps 10000000 --seed 42
```

电脑 1 在同一子目录下使用以下命令。

```powershell
uv run --frozen train_residual.py --group Q3 --steps 10000000 --seed 42
```

换实验时进入对应目录，按该目录的说明重新建立虚拟环境。量子实验另有 PennyLane 依赖。

## 两台电脑如何同步

1. 开始新实验前，在工程根目录执行 `git status`。工作区干净时执行 `git pull --ff-only`。需要对比实验时，两台电脑用 `git rev-parse --short HEAD` 确认代码版本一致，另记实验组、随机种子和训练步数。
2. 训练过程中可以用 `git fetch origin` 查看远程更新。等训练停止再切换版本或拉取代码。续训前核对原实验的代码和配置，部分脚本会校验源文件内容。
3. 修改代码后，在修改的电脑上用 `git add -- 文件路径` 选中改动，用 `git diff --cached --stat` 检查，再执行 `git commit -m "说明本次修改"` 和 `git push`。另一台电脑执行 `git pull --ff-only` 后才能看到改动。若两边都有独立提交，先合并分支，避免强制推送。

Git 可跟踪源码、依赖、仿真资源、模型、日志和评估数据。虚拟环境、缓存、论文、实验媒体和写入中的临时文件留在本机。只有已提交、推送并由另一台机器拉取的文件才会同步。跨机续训时保留同组的完整目录和代码版本，只加载可信来源的模型。

例如，电脑 2 的 R 组停止后，在仓库根目录执行以下命令。电脑 1 将两处 `R` 换成 `Q3`。若远程已经有另一台电脑的新提交，先提交本机结果，再用 `git pull --rebase` 整合并检查，遇到冲突先核查两边的文件。

```powershell
git add -- panda-quantum-study/checkpoints/R/seed_42 panda-quantum-study/logs/R_seed_42.log
git diff --cached --stat
git commit -m "保存 R 组 seed 42 模型、日志和评估"
git pull --rebase
git push
```
