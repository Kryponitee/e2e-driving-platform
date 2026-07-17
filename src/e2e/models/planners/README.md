# Planners

规划器通过[`BasePlanner V1`](../../../../docs/planner_interface.md)由统一`run_planner`入口
调用，并返回通过 `e2e.core.validate_trajectory_set` 验证的 `TrajectorySet V1`。输出约定见
[`docs/trajectory_contract.md`](../../../../docs/trajectory_contract.md)。

当前提供不需要训练的`ConstantVelocityPlanner`用于管线冒烟。后续依次建立 regression、
anchor、diffusion 和 flow；当前目录不能引入 NAVSIM、CARLA 或其他 benchmark 私有类型。
