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

## P1：NAVSIM最小链路

| ID | 状态 | 任务 | 验收条件 |
|---|---|---|---|
| E2E-101 | TODO | 编写NAVSIM环境安装说明 | 新环境按说明可完成导入 |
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
| E2E-203 | TODO | 实现回归式Planner | 可训练、保存、加载和评测 |
| E2E-204 | TODO | 实现Anchor Planner | 与回归Planner使用同一运行入口 |
| E2E-205 | TODO | 接入Diffusion Planner | 不修改数据与评测模块即可切换 |

## 管理规则

- `roadmap.md`回答“阶段上要完成什么”。
- 本文件回答“接下来具体做什么”。
- GitHub Issue回答“谁在什么时候做，讨论和阻塞是什么”。
- `experiments/manifests/`回答“某次实验到底怎样运行、结果怎样”。
- 代码中的`TODO`只用于紧邻代码的小问题，不承担项目管理。
