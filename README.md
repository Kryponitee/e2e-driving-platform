# E2E Driving Platform

面向端到端自动驾驶研究的可扩展实验平台。当前阶段以“统一数据契约、可替换规划器、可复现实验”为核心，逐步接入 NAVSIM、生成式规划、闭环评测和部署鲁棒性测试。

## 当前状态

- 仓库骨架与公共数据契约已建立。
- 算法与 benchmark 尚未接入。
- 当前执行计划见 [`docs/roadmap.md`](docs/roadmap.md)。
- 可执行任务见 [`docs/backlog.md`](docs/backlog.md)。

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

训练、评测和仿真命令将在相应模块接入后补充。

## 目录导航

```text
configs/       系统组件与实验配置
src/e2e/       平台核心代码
integrations/  NAVSIM、Bench2Drive、CARLA、ROS2适配
tools/         训练、评测、回放、导出入口
tests/         单元、契约、集成、冒烟测试
experiments/   小型实验清单与结果摘要
docs/          架构、路线图、规范与决策记录
```

## 数据与模型文件

原始数据、实车日志、缓存特征和大型 checkpoint 不提交到 Git。仓库只保存配置、版本标识、校验信息和外部存储地址。

