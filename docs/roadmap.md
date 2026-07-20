# Roadmap

这里记录阶段目标、顺序和验收标准；日常执行任务应转成 `docs/backlog.md` 条目或 GitHub Issue。

## M0：仓库基础

目标：形成可安装、可测试、可协作的最小仓库。

- [x] 建立分层目录。
- [x] 定义初始公共数据契约。
- [x] 建立测试、Issue、PR和CI模板。
- [x] 确认Python、PyTorch和CUDA版本。
- [x] 建立数据与checkpoint外部存储规范。
- [x] 建立平台核心环境与独立NAVSIM公共环境的一键创建、复用和检查入口。

验收：新环境可以安装项目并运行 `pytest`；公共NAVSIM环境能够核对固定上游版本并读取真实场景。

## M1：NAVSIM基线

- [x] 固定NAVSIM上游版本和许可证信息。
- [x] 完成数据完整性检查。
- [x] 实现NAVSIM到`DrivingBatch`的适配。
- [x] 跑通官方基线推理与PDM评测。
- [x] 复现官方评测流程并记录差异。
- [x] 建立场景和轨迹可视化。
- [x] 固定随机种子并验证10场景重复评测一致性。
- [x] 建立真实NAVSIM单场景研究入口，串联`DrivingBatch → Encoder → Planner → TrajectorySet → PNG/JSON`。

验收：一个稳定命令能够完成小规模NAVSIM推理和评测；真实单场景入口能够在CPU上生成统一契约和可检查产物。

## M2：规划器基准平台

- [x] 冻结第一版`TrajectorySet`契约。
- [x] 建立无GT泄漏的`BaseEncoder`统一输入、输出与验证门禁。
- [x] 建立无GT泄漏的`BasePlanner`统一调用与验证门禁。
- [x] 实现最小可训练Regression Planner。
- [x] 实现位置、周期航向与mask轨迹损失。
- [x] 建立训练与验证循环，以及step、epoch、loss和学习率日志。
- [x] 建立`best`、`last`与最近epoch的checkpoint保存、加载和安全轮换。
- [x] 完成固定合成样本CPU tiny-overfit和跨服务器可重复性验收。
- [ ] 完成Regression Planner真实NAVSIM单卡训练、验证和预测产物输出。
- [ ] 建立统一ADE/FDE、航向误差、延迟、失败报告与轨迹可视化。
- [ ] 完成Regression Planner双卡DDP冒烟与checkpoint验收。
- [ ] 实现Anchor Planner，并复用相同训练、推理和评测入口。
- [ ] 接入Diffusion Planner，不修改数据适配和通用评测模块即可切换。
- [ ] 支持通过公共实验配置切换至少三种Planner。

验收：Regression、Anchor和Diffusion三类Planner遵守相同输入输出契约，并可通过配置切换、训练和统一评测。

## M3：闭环链路

- [ ] 接入Bench2Drive/CARLA。
- [ ] 实现基础横纵向控制器。
- [ ] 建立场景调度、恢复和日志系统。
- [ ] 自动保存失败案例与视频索引。

验收：可批量运行闭环场景并生成统一报告。

## M4：部署鲁棒性

- [ ] 注入丢帧、图像延迟和重复帧。
- [ ] 注入ego状态噪声与定位漂移。
- [ ] 注入推理与执行延迟。
- [ ] 建立失败分类和延迟分位数报告。

验收：同一模型可在标准和扰动条件下自动对比。

## M5：原创生成式规划

- [ ] 明确论文问题和两项以内核心创新。
- [ ] 建立物理可行性指标。
- [ ] 实现少步Diffusion或Flow基线。
- [ ] 实现部署延迟感知方法。
- [ ] 完成主结果、消融和失败分析。

验收：实验结论在多个随机种子和闭环场景下成立。
