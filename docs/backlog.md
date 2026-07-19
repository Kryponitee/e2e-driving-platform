# Backlog

这里是尚未迁移到GitHub Issues的可执行任务清单。任务开始后应补充负责人、分支、验收条件和关联实验。

状态约定：`TODO`、`DOING`、`BLOCKED`、`DONE`。

## P0：立即处理

| ID | 状态 | 任务 | 验收条件 |
|---|---|---|---|
| E2E-001 | DONE | 确认开发机软硬件环境 | 记录OS、GPU、驱动、CUDA、Python和磁盘空间 |
| E2E-002 | DONE | 以10×3090和8×4090为基准选择并固定PyTorch/CUDA版本 | 两台机器的CPU、单卡GPU与最小多卡通信测试通过 |
| E2E-003 | DONE | 确定数据与checkpoint存储位置 | 双服务器路径、权限、备份、命名与检查工具均已验收 |
| E2E-004 | DONE | 固定NAVSIM与DiffusionDrive上游commit | `third_party`清单记录仓库、commit、许可证 |
| E2E-005 | DONE | 冻结坐标和轨迹约定 | `docs/data_contract.md`中待办全部确认 |
| E2E-006 | DONE | 新手一键环境与验收入口 | 自动复用/创建环境、识别硬件、实时输出并在双服务器通过 |
| E2E-007 | DONE | 研究新手真实单场景入口 | CPU只读串联NAVSIM、Encoder、Planner与PNG/JSON，并在真实数据通过 |

## P1：NAVSIM最小链路

| ID | 状态 | 任务 | 验收条件 |
|---|---|---|---|
| E2E-101 | DOING | 建立独立NAVSIM环境与一键安装检查 | 新环境可创建/复用，固定上游导入与真实单场景验收通过 |
| E2E-102 | DONE | 编写数据完整性检查工具 | 能报告缺失文件和样本数量 |
| E2E-103 | DONE | 实现NAVSIM数据适配器 | 契约测试验证输出`DrivingBatch` |
| E2E-104 | DONE | 跑通小规模官方推理 | 保存配置、commit、日志和指标 |
| E2E-105 | DONE | 建立轨迹可视化 | 能显示GT与预测轨迹及关键元数据 |
| E2E-106 | DONE | 固定随机种子并验证10场景稳定性 | 重复运行一致，10场景生成指标与资源报告 |

## P2：平台基线

| ID | 状态 | 任务 | 验收条件 |
|---|---|---|---|
| E2E-200 | DONE | 冻结`TrajectorySet V1`契约 | 数据类、验证器、文档和真实预测验收通过 |
| E2E-201 | DONE | 定义BaseEncoder接口 | 两种参考encoder通过契约测试并在真实NAVSIM图像上验收 |
| E2E-202 | DONE | 定义BasePlanner接口 | Planner输出统一`TrajectorySet` |
| E2E-203 | DOING | 实现回归式Planner | 可训练、保存、加载和评测 |
| E2E-204 | TODO | 实现Anchor Planner | 与回归Planner使用同一运行入口 |
| E2E-205 | TODO | 接入Diffusion Planner | 不修改数据与评测模块即可切换 |

### E2E-203子任务

| ID | 状态 | 任务 | 验收条件 |
|---|---|---|---|
| E2E-203A | DONE | 最小可训练RegressionPlanner | 双服务器CPU/CUDA梯度与`TrajectorySet`验收通过 |
| E2E-203B | DONE | 轨迹损失与mask | 对位置、航向和无效GT点计算稳定损失 |
| E2E-203C | DONE | 训练与验证循环 | 记录epoch、step、loss、学习率和验证指标 |
| E2E-203D | DONE | checkpoint管理 | 保存/加载`best`、`last`和最近3个epoch |
| E2E-203E | DONE | tiny overfit | 少量样本loss明显下降且可重复 |
| E2E-203F | TODO | 真实NAVSIM单卡训练 | 单GPU完成训练、验证和预测产物输出 |
| E2E-203G | TODO | 双卡DDP冒烟 | 两进程通信、梯度同步和checkpoint通过 |
| E2E-203H | TODO | 统一评测与可视化 | 输出ADE/FDE、航向误差、延迟和轨迹图片 |

## 管理规则

- `roadmap.md`回答“阶段上要完成什么”。
- 本文件回答“接下来具体做什么”。
- GitHub Issue回答“谁在什么时候做，讨论和阻塞是什么”。
- `experiments/manifests/`回答“某次实验到底怎样运行、结果怎样”。
- 代码中的`TODO`只用于紧邻代码的小问题，不承担项目管理。
