# NAVSIM Adapter

这里隔离NAVSIM官方类型与平台核心类型之间的差异。

- `adapter.py`：将一个NAVSIM `Scene`转换为`DrivingBatch V1`；
- 平台核心不得直接导入NAVSIM；
- NAVSIM依赖只在运行真实适配或官方评测时由固定的第三方checkout提供；
- 后续在这里实现`TrajectorySet`到NAVSIM评测输入的反向转换。
