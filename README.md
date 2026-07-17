# E2E Driving Platform

面向端到端自动驾驶研究的可扩展实验平台。当前阶段以“统一数据契约、可替换规划器、可复现实验”为核心，逐步接入 NAVSIM、生成式规划、闭环评测和部署鲁棒性测试。

## 当前状态

- 仓库、PR、CI和实验清单体系已经建立。
- NAVSIM mini数据检查、DiffusionDrive官方推理与PDM评测已经跑通。
- 固定seed的10场景重复评测已实现完全一致。
- `M1：NAVSIM基线`已经完成；`M2`已建立`BaseEncoder V1`、`BasePlanner V1`与
  `TrajectorySet V1`接口。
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

仓库目前是私有仓库。第一次使用前，请先确认自己的 GitHub 账号已经获得仓库访问权限，
并在电脑上安装 [Git](https://git-scm.com/downloads) 和 Python 3.9 或更高版本。

### 1. 克隆仓库

```bash
git clone https://github.com/Kryponitee/e2e-driving-platform.git
cd e2e-driving-platform
```

`git clone` 会把 GitHub 上的代码和版本历史复制到本机；`cd` 表示进入刚下载的仓库目录。
数据集、checkpoint 和服务器实验输出不会被下载，因为这些大文件不存放在 Git 中。

### 2. 创建并安装开发环境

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

`.venv` 是仓库专用的 Python 环境；`pip install -e ".[dev]"` 会以可编辑方式安装平台代码、
测试工具和可视化依赖。

### 3. 验证仓库

```bash
pytest
```

看到全部测试通过，说明本机已经可以参与平台核心代码开发。这套快速开始不会下载数据集、
checkpoint，也不会运行 DiffusionDrive 或占用 GPU。NAVSIM 数据检查、真实
`DrivingBatch` 检查、DiffusionDrive 评测和轨迹可视化命令见
[`docs/getting_started.md`](docs/getting_started.md)。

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
