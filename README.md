# E2E Driving Platform

面向端到端自动驾驶研究的可扩展实验平台。当前阶段以“统一数据契约、可替换规划器、可复现实验”为核心，逐步接入 NAVSIM、生成式规划、闭环评测和部署鲁棒性测试。

## 当前状态

- 仓库、PR、CI和实验清单体系已经建立。
- NAVSIM mini数据检查、DiffusionDrive官方推理与PDM评测已经跑通。
- 固定seed的10场景重复评测已实现完全一致。
- `M1：NAVSIM基线`已经完成；`M2`已建立`BaseEncoder V1`、`BasePlanner V1`与
  `TrajectorySet V1`接口，以及RegressionPlanner训练、checkpoint和CPU tiny-overfit链路。
- 新成员入口见 [`docs/getting_started.md`](docs/getting_started.md)。
- 当前执行计划见 [`docs/roadmap.md`](docs/roadmap.md)。
- 可执行任务见 [`docs/backlog.md`](docs/backlog.md)。
- 各目录和重要文件的职责见 [`docs/repository_structure.md`](docs/repository_structure.md)。
- Git与GitHub新手操作见 [`docs/git_quickstart.md`](docs/git_quickstart.md)。

## 设计原则

1. 数据集统一输出 `DrivingBatch`。
2. 场景编码器统一输出 `SceneRepresentation`。
3. 规划器统一输出 `TrajectorySet`。
4. benchmark 与外部框架只通过 `integrations/` 接入。
5. `main` 分支始终保持可安装、可测试。

## 快速开始

仓库为公开仓库，无需GitHub授权即可通过HTTPS克隆。第一次使用前请安装
[Git](https://git-scm.com/downloads)。普通电脑开发需要Python 3.9或更高版本；
课题组GPU服务器使用Conda 24.x管理固定的`e2e-platform`环境。

### 1. 克隆仓库

```bash
git clone https://github.com/Kryponitee/e2e-driving-platform.git
cd e2e-driving-platform
```

`git clone` 会把 GitHub 上的代码和版本历史复制到本机；`cd` 表示进入刚下载的仓库目录。
数据集、checkpoint 和服务器实验输出不会被下载，因为这些大文件不存放在 Git 中。

### 2. 创建并安装开发环境

先按使用位置选择一种方式，不需要同时创建Conda和`.venv`。

#### A. 课题组GPU服务器：使用Conda（推荐）

在仓库根目录运行一个入口：

```bash
bash tools/setup/bootstrap.sh
```

脚本会实时显示进度。发现已有`e2e-platform`时只读复用并检查，不安装、不覆盖；全新服务器
缺少环境时会先询问，再创建Python 3.10、PyTorch 2.5.1和CUDA 12.1环境。它随后自动识别
可见GPU并运行仓库测试。无人值守创建必须显式增加`--yes`。精确环境版本、手工等价命令和原因见
[`docs/environment_baseline.md`](docs/environment_baseline.md)。

#### B. 普通电脑：使用`.venv`

Linux/macOS：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

`.venv` 是仓库专用的轻量Python环境；`pip install -e ".[dev]"` 会以可编辑方式安装平台代码、
测试工具和可视化依赖。它适合不运行GPU基线的普通电脑开发。

### 3. 验证仓库

```bash
# Conda服务器环境（bootstrap已经自动执行）
bash tools/setup/bootstrap.sh

# 已激活.venv的普通电脑
python -m pytest
```

看到全部测试通过，说明本机已经可以参与平台核心代码开发。这套快速开始不会下载数据集、
checkpoint，也不会运行 DiffusionDrive 或占用 GPU。NAVSIM 数据检查、真实
`DrivingBatch` 检查、DiffusionDrive 评测和轨迹可视化命令见
[`docs/getting_started.md`](docs/getting_started.md)。

### 4. 在服务器CPU验收训练链

安装PyTorch的`e2e-platform`环境可以运行8样本tiny-overfit，验证loss下降、checkpoint和重载：

```bash
PYTHONPATH=src CONDA_SOLVER=classic conda run --no-capture-output -n e2e-platform \
  python tools/training/run_tiny_overfit.py \
  --checkpoint-dir /mnt/datasets/liuxiaobo/e2e-platform/checkpoints/regression-planner/manual_tiny_s7 \
  --output /mnt/datasets/liuxiaobo/e2e-platform/experiments/manual_tiny_s7/report.json \
  --device cpu
```

完整说明见[`docs/runbooks/tiny_overfit.md`](docs/runbooks/tiny_overfit.md)。该命令不读取NAVSIM，
生成的合成权重也不能用于论文、评测或实车。

### 5. 用一个真实NAVSIM场景进入研究流程

第四步通过后，不直接扩大训练。先在CPU上读取一个真实NAVSIM mini场景，验收
`DrivingBatch → Encoder → Planner → TrajectorySet → PNG/JSON`：

```bash
bash tools/setup/bootstrap_navsim.sh

export NAVSIM_DATA_ROOT=/mnt/datasets/navsim_mini
export NUPLAN_MAP_ROOT=/mnt/datasets/nuplan_maps/nuplan-maps-v1.0
export E2E_RESEARCH_QUICKSTART_OUTPUT=/mnt/datasets/liuxiaobo/e2e-platform/experiments/newcomer_navsim_s2

conda run --no-capture-output -n e2e-navsim \
  python tools/navsim/run_research_quickstart.py
```

`bootstrap_navsim.sh`会创建或只读复用独立的`e2e-navsim`环境，不依赖个人的
`diffusiondrive`环境。数据路径示例对应课题组10×3090服务器；其他机器必须改成真实路径。
该入口不占GPU、不读取学习权重；其中参考Encoder和ConstantVelocity Planner只验证接口，
不是论文baseline。环境边界见[`docs/navsim_environment.md`](docs/navsim_environment.md)，完整产物和验收方法见
[`docs/runbooks/newcomer_research_quickstart.md`](docs/runbooks/newcomer_research_quickstart.md)。

## 目录导航

```text
configs/       可提交的公共配置和不提交的机器本地配置
src/e2e/       与具体benchmark解耦的平台核心代码
integrations/  NAVSIM、Bench2Drive、CARLA、ROS2适配层
tools/         面向使用者的检查、训练、评测和导出入口
tests/         单元、契约、集成和冒烟测试
experiments/   小型实验清单与结果摘要
third_party/   外部仓库的版本、许可证和修改记录
docs/          架构、路线图、仓库导航、规范和决策记录
```

完整说明见 [`docs/repository_structure.md`](docs/repository_structure.md)。

## 数据与模型文件

原始数据、实车日志、缓存特征和大型 checkpoint 不提交到 Git。仓库只保存配置、版本标识、校验信息和外部存储地址。
