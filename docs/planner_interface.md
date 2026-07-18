# BasePlanner V1 调用接口

`BasePlanner V1` 规定平台如何安全、统一地调用轨迹规划器。它与具体神经网络框架无关，
Regression、Anchor、Diffusion、Flow 和外部模型 wrapper 都使用同一入口。

## 运行链路

```text
DrivingBatch + SceneRepresentation
              ↓ build_planner_input
         PlannerInput（不含未来GT）
              ↓ planner.predict
         TrajectorySet V1
              ↓ run_planner验证和计时
       评测、可视化与部署
```

## PlannerInput V1

Planner 只能接收推理时真实可获得的信息：

| 字段 | 形状或容器 | 含义 |
|---|---|---|
| `scene` | `SceneRepresentation` | Encoder产生的场景特征 |
| `ego_history` | `[B, T, 7] float32` | ego历史状态 |
| `ego_history_mask` | `[B, T] bool` | 历史状态有效性 |
| `history_timestamps` | `[B, T] float32` | 相对当前时刻的历史时间 |
| `route` | `[B][roadblock]` | 导航路线 |
| `future_timestamps` | `[B, F] float32` | 请求Planner预测的未来时刻 |
| `metadata` | 长度为`B` | token、数据集、坐标系和契约版本 |

`PlannerInput` 故意不包含 `target_trajectory`、`target_mask` 或其他未来答案，防止训练和评测
代码意外产生 GT 泄漏。只能通过 `build_planner_input()` 从经过验证的 `DrivingBatch` 构造。

## BasePlanner Protocol

```python
class BasePlanner(Protocol):
    @property
    def name(self) -> str: ...

    def predict(self, inputs: PlannerInput) -> TrajectorySet: ...
```

这里使用结构化 `Protocol`，外部模型只要提供同名属性和方法即可，不必修改源码或继承平台
基类。训练、优化器、checkpoint 和设备迁移不进入 V1 推理接口，由训练层或 wrapper 管理。

## run_planner门禁

所有正式调用必须经过 `run_planner(planner, inputs)`，它负责：

1. 验证 `PlannerInput`；
2. 记录 `predict()` 延迟；
3. 强制返回 `TrajectorySet V1`；
4. 检查 batch size 和请求时间轴一致；
5. 检查输出 metadata 中的 Planner 名称；
6. 写入统一的 `planner_name` 和 `latency_ms` 诊断信息。

评测和部署代码不得绕过该入口直接调用某个模型的私有方法。

V1 的 `latency_ms` 是 `predict()` 调用的主机墙钟时间。GPU Planner wrapper 必须在需要精确
测量时自行完成设备同步；Encoder、数据传输和控制延迟不包含在该数字中，统一端到端延迟报告
将在 M2 后续任务中建立。

## ConstantVelocityPlanner

`ConstantVelocityPlanner` 使用当前 ego 坐标系中的最新速度，对请求时间进行线性外推。它不使用
图像、不训练、也不代表研究模型；它的作用是用容易人工核对的结果验证整条 Planner 管线。

真实 NAVSIM 场景冒烟命令：

```bash
conda run -n diffusiondrive python tools/navsim/run_constant_velocity.py \
  --upstream-root third_party/checkouts/DiffusionDrive-official \
  --data-root /mnt/datasets/navsim_mini \
  --map-root /mnt/datasets/nuplan_maps/nuplan-maps-v1.0 \
  --output-dir /mnt/datasets/liuxiaobo/e2e-platform/experiments/base_planner_smoke
```

输出包括预测 NPY、`TrajectorySet` 摘要 JSON、场景 PNG 和可视化数值 JSON。

## RegressionPlanner训练与推理边界

`RegressionPlanner`采用时间条件MLP，是平台第一个包含可训练参数的Planner。它当前要求
Encoder提供`scene.tokens [B, N, D]`和对应`valid_mask [B, N]`：

```text
有效token平均池化 + 最新ego状态 + 未来时间戳
                    ↓ shared MLP
           Torch轨迹 [B, F, 3]
```

- 训练入口`forward()`返回Torch Tensor，保留对Planner参数和上游token的梯度；
- 推理入口`predict()`在`torch.inference_mode()`下转换为单候选`TrajectorySet`；
- PlannerInput仍不包含GT，监督标签只允许由后续训练/损失层持有；
- 时间戳作为输入，因此同一个模型可以响应不同的请求帧数`F`；
- 当前只建立前向和推理契约，loss、优化器、checkpoint和真实训练属于E2E-203后续子任务。

这条双入口边界避免为了满足NumPy评测契约而在训练阶段提前`detach()`，同时不改变
`BasePlanner V1`对评测和部署的统一调用方式。

Torch专项测试默认使用CPU；服务器验收可在先选定空闲GPU后运行：

```bash
CUDA_VISIBLE_DEVICES=<物理卡号> E2E_TORCH_DEVICE=cuda \
  conda run -n e2e-platform python -m pytest \
  tests/torch/test_regression_planner.py
```
