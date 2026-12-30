# Panda 机械臂强化学习

整个 `panda` 目录共用一个 Git 仓库。每台电脑各克隆一份，可以在同一版本上同时训练不同模型。用 VS Code 打开最外层的 `panda`，在所选实验目录中运行命令。

| 目录 | 用途 |
| --- | --- |
| [panda-reach](panda-reach/) | 基础环境与 PPO 基线 |
| [panda-reward-study](panda-reward-study/) | 奖励函数对比 |
| [panda-control-study](panda-control-study/) | 绝对位置与增量控制对比 |
| [panda-observation-study](panda-observation-study/) | A、B、C 三组观测对比 |
| [panda-quantum-study](panda-quantum-study/) | 经典与量子混合网络实验 |

## 第二台电脑首次训练

安装 Git 和 uv。在准备存放工程的父目录打开终端，将下方的 `<仓库地址>` 换成新仓库的克隆地址。假设第一台电脑正在训练 Q2，第二台电脑可以独立训练 C 组。

```powershell
git clone <仓库地址> panda
cd panda
git rev-parse --short HEAD
cd panda-observation-study
uv sync --frozen --python 3.12
uv run --frozen study.py --help
```

确认环境正常后，以下命令从头训练到累计 500 万步，分别在 100 万和 500 万步保存并评估。

```powershell
uv run --frozen study.py --full --group C --until 5
```

模型保存在本机的 `panda-observation-study/checkpoints/observations/C/`。如需接着训练到累计 1000 万步，等上一个进程结束后，在同一目录执行以下命令。

```powershell
uv run --frozen study.py --full --group C --until 10 --resume
```

换实验时进入对应目录，按该目录的说明重新建立虚拟环境。量子实验另有 PennyLane 依赖。

## 两台电脑如何同步

1. 开始新实验前，在工程根目录执行 `git status`。工作区干净时执行 `git pull --ff-only`。需要对比实验时，两台电脑用 `git rev-parse --short HEAD` 确认代码版本一致，另记实验组、随机种子和训练步数。
2. 训练过程中可以用 `git fetch origin` 查看远程更新。等训练停止再切换版本或拉取代码。续训前核对原实验的代码和配置，部分脚本会校验源文件内容。
3. 修改代码后，在修改的电脑上用 `git add -- 文件路径` 选中改动，用 `git diff --cached --stat` 检查，再执行 `git commit -m "说明本次修改"` 和 `git push`。另一台电脑执行 `git pull --ff-only` 后才能看到改动。若两边都有独立提交，先合并分支，避免强制推送。

Git 同步源码、依赖锁文件、实验说明和 MuJoCo 仿真资源。各机的虚拟环境、训练日志、`checkpoints/`、新模型压缩包、论文和实验媒体默认留在本机。基础目录已有的两个已跟踪模型仍随仓库分发。若需跨机续训，请单独复制对应实验的完整存档目录和配置，并保留原代码版本。
