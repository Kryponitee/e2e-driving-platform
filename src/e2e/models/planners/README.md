# Planners

规划器通过[`BasePlanner V1`](../../../../docs/planner_interface.md)由统一`run_planner`入口
调用，并返回通过 `e2e.core.validate_trajectory_set` 验证的 `TrajectorySet V1`。输出约定见
[`docs/trajectory_contract.md`](../../../../docs/trajectory_contract.md)。

当前提供不需要训练的`ConstantVelocityPlanner`用于管线冒烟。后续依次建立 regression、
anchor、diffusion 和 flow；当前目录不能引入 NAVSIM、CARLA 或其他 benchmark 私有类型。

`RegressionPlanner`是第一个可训练基线：它对`scene.tokens`执行有效token平均池化，再把场景
特征、最新ego状态和每个未来时间戳送入共享MLP。训练调用`forward()`得到保留梯度的
Torch张量`[B, F, 3]`；推理调用`predict()`得到单候选`TrajectorySet`。该模块需要
`docs/environment_baseline.md`规定的PyTorch环境，轻量核心在未安装PyTorch时仍可导入。
