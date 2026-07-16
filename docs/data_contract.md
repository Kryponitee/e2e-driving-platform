# DrivingBatch V1 数据契约

`DrivingBatch` 是所有数据集、日志回放和实车运行时进入平台的统一入口。NAVSIM、
Bench2Drive、CARLA 和实车适配器都必须先转换为该对象，模型不得直接依赖它们的原始类型。

当前契约版本为 `1.0`，代码定义位于 `src/e2e/core/contracts.py`，自动验证位于
`src/e2e/core/validation.py`。

## 坐标与单位

- 局部原点：当前时刻 ego 后轴中心。
- `x`：车辆前方为正。
- `y`：车辆左侧为正。
- `yaw`：从 `x` 轴朝 `y` 轴逆时针为正，使用弧度。
- 距离：米。
- 时间：秒。
- 速度：米/秒。
- 加速度：米/秒²。
- 最新历史 ego pose 必须为 `(0, 0, 0)`。
- 连续数组默认使用 `float32`；原始 RGB 图像可使用 `uint8`。

全局地图坐标不直接进入轨迹接口。适配器如需保留全局坐标，必须在 `metadata` 中记录数据集、
地图名称和坐标参考，不得假设不同 benchmark 的全局坐标可以直接比较。

## 数组约定

所有密集数组都有 batch 维。首版 NAVSIM 适配器一次转换一个场景，因此输出 `B=1`，后续由
collate 层组合为更大的 batch。

| 字段 | V1形状 | 含义 |
|---|---|---|
| `images` | `[B][T][C]`嵌套容器 | 每项为HWC原始RGB图像或`None` |
| `camera_mask` | `[B, T, C]` | 对应图像是否真实存在 |
| `intrinsics` | `[B, T, C, 3, 3]` | 相机内参 |
| `extrinsics` | `[B, T, C, 4, 4]` | 相机坐标到当前ego坐标的齐次变换 |
| `ego_history` | `[B, T, 7]` | `(x, y, yaw, vx, vy, ax, ay)` |
| `ego_history_mask` | `[B, T]` | 历史状态是否有效 |
| `timestamps` | `[B, T]` | 相对当前时刻的历史秒数，最后一个值为0 |
| `target_trajectory` | `[B, F, 3]` | 未来GT `(x, y, yaw)` |
| `target_mask` | `[B, F]` | 未来GT是否有效 |
| `target_timestamps` | `[B, F]` | 严格递增的未来秒数 |

`T`、`F` 和采样间隔由数据集配置决定，不是全平台常量。NAVSIM mini 当前使用：

- `T=4`；
- `F=10`；
- 历史与未来采样间隔均约为 `0.5s`；
- 数据目标覆盖未来 `5.0s`。

具体 Planner 可以只消费其中一部分。例如当前 DiffusionDrive 配置使用前8个点，对应4秒规划
时域；这种裁剪属于模型配置，不应修改数据契约。

## 缺帧与同步

- 不允许用上一帧静默替代缺失图像。
- 缺失图像保存为 `None`，同时设置 `camera_mask=False`。
- 缺失标定参数使用 `NaN`，并由相同位置的 `camera_mask` 判断有效性。
- 历史或未来状态缺失时，对应 mask 必须为 `False`。
- 每个适配器必须在 `metadata.sensor_alignment` 中记录同步来源或策略。
- NAVSIM v1 使用日志中的 frame bundle 对齐，不额外推测单传感器时间戳。

原始图像不在数据适配阶段强制堆叠，因为不同数据集和实车相机可能具有不同分辨率。模型自己的
预处理/collate 层负责 resize、normalize、padding，并最终生成密集 tensor。

## 路线、可变长传感器与元数据

- `route`：每个 batch item 对应一个 roadblock ID 列表。
- 点云等不可直接堆叠的对象放在 `sensors`，并保持 `[batch][time]` 的嵌套顺序。
- `metadata` 必须每个 batch item 一项，至少包含：
  - `contract_version`；
  - 数据集名称；
  - 场景/样本 token；
  - 地图名称；
  - 坐标系；
  - 历史和未来采样间隔。

## Planner score约定

`TrajectorySet.scores` 的数值越大表示候选轨迹越优。它可以是 logit、未归一化能量的相反数或
概率，但 Planner 必须在 `diagnostics` 中声明 score 类型；平台不默认它们之和为1。

## 版本变更规则

以下变化必须提升契约版本并新增 ADR：

- 坐标轴或原点变化；
- 状态维度或单位变化；
- mask 语义变化；
- 时间基准变化；
- score 排序方向变化。

仅增加可选 metadata 或 sensors 键、不破坏既有字段时，可以保持 V1。
