# Planners

规划器返回通过 `e2e.core.validate_trajectory_set` 验证的 `TrajectorySet V1`。完整输出约定见
[`docs/trajectory_contract.md`](../../../../docs/trajectory_contract.md)。

计划依次建立 regression、anchor、diffusion 和 flow 四类实现。Planner 接口本身将在
`E2E-202` 定义；当前目录不能引入 NAVSIM、CARLA 或其他 benchmark 私有类型。
