# TrajectorySet V1 规划输出契约

`TrajectorySet` 是所有 Planner、候选轨迹选择器、评测器和可视化工具之间的统一接口。
Regression、Anchor、Diffusion、Flow 或其他方法都必须先转换为该对象，平台下游模块不得依赖
某个模型的私有输出类型。

当前契约版本为 `1.0`。代码定义位于 `src/e2e/core/contracts.py`，自动验证位于
`src/e2e/core/validation.py`。

## 坐标与状态

- 原点：预测时刻 ego 后轴中心；
- `x`：车辆前方为正，单位为米；
- `y`：车辆左侧为正，单位为米；
- `yaw`：从 `x` 轴向 `y` 轴逆时针为正，单位为弧度；
- 轨迹状态顺序固定为 `(x_m, y_m, yaw_rad)`；
- 所有时间戳都是相对预测时刻的未来秒数。

该坐标系与 `DrivingBatch.target_trajectory` 一致，因此预测与 GT 可以直接进入相同评测与
可视化流程。

## 数组约定

| 字段 | V1形状 | dtype | 含义 |
|---|---|---|---|
| `trajectories` | `[B, K, F, 3]` | `float32` | 所有候选未来轨迹 |
| `scores` | `[B, K]` | `float32` | 候选分数，数值越大越优 |
| `selected_index` | `[B]` | `int64` | 每个 batch item 最终选择的候选下标 |
| `timestamps` | `[B, F]` | `float32` | 严格递增且大于0的未来时间 |
| `valid_mask` | `[B, K, F]` | `bool` | 每个候选轨迹点是否有效 |
| `metadata` | 长度为 `B` | Python字典 | 每个样本的契约和 Planner 信息 |
| `diagnostics` | Python字典 | 任意可诊断值 | batch级调试信息，不参与契约数值语义 |

符号含义：

- `B`：batch size；
- `K`：候选数量；
- `F`：未来时间步数；
- `3`：`x, y, yaw`。

单轨迹回归方法使用 `K=1`。Anchor、Diffusion 和 Flow 可以使用 `K>1`。`F` 和采样间隔由
Planner 配置决定，不是全平台常量。

## mask与候选规则

- 每个候选必须至少包含一个有效点；
- 有效点必须构成从第一个未来时刻开始的连续前缀，例如 `True, True, False` 合法，
  `True, False, True` 非法；
- 只有 `valid_mask=True` 的轨迹点必须是有限数；
- `selected_index` 必须位于 `[0, K)`；
- `selected_index` 不强制等于 `argmax(scores)`，因为安全过滤器可以覆盖原始最高分选择，
  但覆盖原因应写入 `diagnostics`。

## score语义

平台只规定“越大越优”，不规定必须是概率。它可以是：

- `probability`；
- `logit`；
- `negative_cost`；
- `critic_score`；
- `single_candidate`。

每个 `metadata` 必须通过 `score_type` 声明实际语义。平台不会默认分数之和为1，也不会在
契约层自动执行 softmax。

## metadata必填项

每个 batch item 至少包含：

```python
{
    "contract_version": "1.0",
    "planner_name": "example_planner",
    "coordinate_frame": "current_ego_rear_axle",
    "score_type": "logit",
}
```

可以追加模型 commit、checkpoint、seed、场景 token 或安全过滤器名称，但不得改变必填字段
语义。

## 示例

```python
import numpy as np

from e2e.core import TrajectorySet, validate_trajectory_set

output = TrajectorySet(
    trajectories=np.zeros((1, 1, 8, 3), dtype=np.float32),
    scores=np.ones((1, 1), dtype=np.float32),
    selected_index=np.zeros((1,), dtype=np.int64),
    timestamps=np.arange(1, 9, dtype=np.float32)[None] * 0.5,
    valid_mask=np.ones((1, 1, 8), dtype=np.bool_),
    metadata=[
        {
            "contract_version": "1.0",
            "planner_name": "single_trajectory_example",
            "coordinate_frame": "current_ego_rear_axle",
            "score_type": "single_candidate",
        }
    ],
)
validate_trajectory_set(output)
```

## 版本变更规则

以下变化必须提升契约版本并新增 ADR：

- 坐标原点、轴方向或单位变化；
- 轨迹状态维度变化；
- scores 的排序方向变化；
- mask 或时间戳语义变化；
- 必填 metadata 语义变化。

仅增加可选 metadata 或 diagnostics 键、不破坏现有字段时，可以保持 V1。
