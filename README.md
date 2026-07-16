# E2E Driving Platform

面向端到端自动驾驶研究的可扩展实验平台。当前阶段以“统一数据契约、可替换规划器、可复现实验”为核心，逐步接入 NAVSIM、生成式规划、闭环评测和部署鲁棒性测试。

## 当前状态

- 仓库、PR、CI和实验清单体系已经建立。
- NAVSIM mini数据检查、DiffusionDrive官方推理与PDM评测已经跑通。
- 固定seed的10场景重复评测已实现完全一致。
- 当前正在推进`M1：NAVSIM基线`后半段：DrivingBatch适配和轨迹可视化。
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

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
```

这一步只安装平台核心开发环境，不下载数据集或checkpoint。NAVSIM数据检查、真实
`DrivingBatch`检查和DiffusionDrive评测命令见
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
