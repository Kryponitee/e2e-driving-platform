# Architecture

## Dependency direction

```text
core
 ↑
data / models / control
 ↑
training / evaluation / deployment
 ↑
tools / integrations
```

## Main runtime flow

```text
Dataset or Sensor Adapter
        ↓
DrivingBatch
        ↓
Scene Encoder
        ↓
SceneRepresentation
        ↓
Planner → TrajectorySet
        ↓
Critic / Safety Filter
        ↓
Controller → ControlCommand
        ↓
EvaluationReport
```

## Boundaries

- `core`不得依赖具体benchmark或深度学习框架。
- `models`不得导入NAVSIM、CARLA、Bench2Drive或ROS2类型。
- 外部系统只通过`integrations`适配。
- Planner不得隐藏车辆控制逻辑。
- 训练、评测和部署共享模型契约，但不共享运行逻辑。

