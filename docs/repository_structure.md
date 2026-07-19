# 仓库目录与文件职责

本文回答两个问题：

1. 一个文件应该放在哪里？
2. 哪些内容进入GitHub，哪些只留在服务器？

## 顶层目录

| 路径 | 职责 | 应该放什么 | 不应该放什么 |
|---|---|---|---|
| `configs/` | 描述一次运行如何组装 | 数据集、模型、评测和实验配置 | 密码、私钥、大型数据 |
| `src/e2e/` | 平台自身的稳定核心代码 | 公共数据契约、模型接口、训练和评测抽象 | NAVSIM整套源码、临时脚本 |
| `integrations/` | 隔离外部框架差异 | NAVSIM、Bench2Drive、CARLA、ROS2适配器 | 平台通用核心逻辑 |
| `tools/` | 提供可直接执行的入口 | 环境检查、数据检查、训练、推理、评测脚本 | 只能手工修改才能运行的代码 |
| `tests/` | 自动验证代码行为 | 单元、契约、集成和冒烟测试 | 正式训练输出 |
| `experiments/` | 记录实验如何运行及结果摘要 | 配置引用、commit、指标、硬件和产物地址 | checkpoint、完整日志、视频 |
| `third_party/` | 管理外部项目来源 | 仓库地址、固定commit、许可证和本地patch说明 | 直接复制的大型第三方源码 |
| `docs/` | 保存长期有效的项目知识 | 架构、路线图、教程、决策记录 | 无法复现的零散聊天记录 |
| `.github/` | GitHub协作和自动检查 | Issue模板、PR模板、CI工作流 | 服务器训练任务和秘密 |

## 关键文件

| 文件 | 职责 |
|---|---|
| `README.md` | 新成员进入仓库后首先阅读的项目入口 |
| `docs/roadmap.md` | 定义M0到M5各阶段目标和验收条件 |
| `docs/backlog.md` | 记录当前可执行任务及状态 |
| `docs/data_contract.md` | 定义`DrivingBatch`输入数据约定 |
| `docs/encoder_interface.md` | 定义无GT泄漏的Encoder输入、场景特征和调用门禁 |
| `docs/trajectory_contract.md` | 定义所有Planner统一输出的`TrajectorySet V1`约定 |
| `docs/planner_interface.md` | 定义无GT泄漏的Planner输入、调用和运行门禁 |
| `docs/trajectory_loss.md` | 定义Regression Planner位置、周期航向和mask损失 |
| `docs/training_loop.md` | 定义Planner训练、验证、日志和数据迭代边界 |
| `docs/checkpointing.md` | 定义Planner权重保存、恢复、best/last和安全轮换 |
| `docs/runbooks/tiny_overfit.md` | 新手可执行的CPU训练、checkpoint和重载验收 |
| `docs/runbooks/newcomer_research_quickstart.md` | 第四步后真实NAVSIM单场景研究入口与产物说明 |
| `tools/setup/bootstrap.sh` | Linux服务器一键环境复用/创建、硬件检查与测试入口 |
| `docs/navsim_environment.md` | 独立`e2e-navsim`环境的边界、安装、检查和真实场景入口 |
| `tools/setup/bootstrap_navsim.sh` | NAVSIM环境与固定上游checkout的一键创建/复用/检查入口 |
| `docs/storage_layout.md` | 定义双服务器数据、实验产物、checkpoint、权限、备份和命名规范 |
| `docs/git_quickstart.md` | 面向Git新手解释日常操作 |
| `CHANGELOG.md` | 记录对使用者有影响的版本变化 |
| `CONTRIBUTING.md` | 说明分支、提交、测试和PR协作规则 |
| `pyproject.toml` | Python包信息、依赖及测试/格式工具配置 |
| `.gitignore` | 明确哪些本地文件不能进入Git |

## `configs/`的层次

```text
configs/
├── dataset/       数据集结构和环境变量约定
├── environment/   Python、PyTorch与CUDA runtime共同基线
├── experiment/    一次实验使用哪些组件和参数
├── machines/      可公开的机器配置示例
└── local/         真实机器路径；默认不提交
```

公共配置不得写死某位成员的目录。公共配置引用环境变量或逻辑名称，真实服务器路径写入
`configs/local/*.yaml`。

其中`configs/local/storage.yaml`由`configs/local/storage.example.yaml`复制而来，并由`tools/setup/check_storage.py`验收；该真实配置不进入Git。

## `src/e2e/`与`integrations/`的边界

```text
NAVSIM sample
    ↓ integrations/navsim/
DrivingBatch
    ↓ src/e2e/
SceneRepresentation → Planner → TrajectorySet
    ↓ integrations/navsim/
NAVSIM submission / metrics
```

如果一段代码只对NAVSIM有效，优先放在`integrations/navsim/`。如果它对NAVSIM、
Bench2Drive和实车都应该有效，才放进`src/e2e/`。

## 第三方仓库如何放置

DiffusionDrive等外部源码集中放在平台内部的本地checkout目录：

```text
e2e-driving-platform/
└── third_party/
    ├── manifests/
    │   └── diffusiondrive.yaml
    └── checkouts/
        └── DiffusionDrive-official/
```

`manifests/`进入GitHub，记录准确版本；`checkouts/`被Git忽略，只存在于实际运行服务器。
平台通过`integrations/`和`tools/`调用第三方代码，不把它复制进`src/e2e/`。

使用独立名称`DiffusionDrive-official`，是为了避免与同一工作区中其他论文使用的
`DiffusionDrive/`目录混淆。同步脚本只操作manifest指定的checkout，不扫描其他目录。

## GitHub与服务器的内容边界

提交到GitHub：

- 源代码、测试和小型配置；
- 安装与运行说明；
- 外部仓库的commit和许可证信息；
- 实验参数、指标摘要和产物索引。

只保留在服务器：

- NAVSIM、nuScenes、Bench2Drive等原始数据；
- checkpoint、缓存、完整日志和视频；
- 机器本地路径、密码、token和SSH私钥。

密码和密钥不应出现在Git历史中，因为即使后续删除文件，旧提交仍可能保留它们。
