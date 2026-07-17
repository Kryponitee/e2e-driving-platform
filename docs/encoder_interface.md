# BaseEncoder V1 调用接口

`BaseEncoder V1`是数据适配器与Planner之间的可替换边界。它不规定CNN、Transformer、
Mamba或多传感器融合模型内部怎样实现，只规定模型能看到的观测量和必须返回的场景特征。

```text
DrivingBatch
    ↓ build_encoder_input（剔除未来GT）
EncoderInput
    ↓ run_encoder（校验、调用、计时）
SceneRepresentation
    ↓ build_planner_input
Planner → TrajectorySet
```

## EncoderInput V1

| 字段 | 含义 |
|---|---|
| `images` | `[batch][history][camera]` HWC图像；为避免复制大图，只读传递原数组引用 |
| `camera_mask` | `[B,T,C]`相机帧有效性 |
| `intrinsics` / `extrinsics` | 可选相机标定，分别为`[B,T,C,3,3]`和`[B,T,C,4,4]` |
| `ego_history` | `[B,T,7]`历史自车状态 |
| `ego_history_mask` | `[B,T]`历史状态有效性 |
| `history_timestamps` | `[B,T]`历史时间，当前时刻为0 |
| `route` | 每个样本的路线roadblock ID |
| `sensors` | LiDAR、驾驶指令等尚未冻结为稠密字段的可观测传感器数据 |
| `metadata` | 数据来源、坐标系和接口版本 |

`EncoderInput`没有`target_trajectory`、`target_mask`或未来GT时间字段。训练代码可以从原始
`DrivingBatch`单独取得监督标签，但Encoder前向接口不能访问它们。

## BaseEncoder Protocol

```python
class BaseEncoder(Protocol):
    @property
    def name(self) -> str: ...

    def encode(self, inputs: EncoderInput) -> SceneRepresentation: ...
```

已有论文模型通常不需要修改内部网络，而是在`integrations/`或模型目录编写薄适配器：完成
图像预处理、设备搬运和输出包装，然后交给`run_encoder()`统一校验。

## SceneRepresentation V1

V1允许同时保留三种特征形态：

| 字段 | 形状 | 典型用途 |
|---|---|---|
| `tokens` | `[B,N,D]` | ViT、Mamba、跨模态或时序token |
| `valid_mask` | `[B,N]` | `tokens`的有效性；存在token时必填 |
| `bev_features` | `[B,C,H,W]` | BEV CNN、空间规划头 |
| `image_features` | `[B,T,C,D]` | 每相机/每时刻的池化视觉特征 |
| `metadata` | 每个batch一项 | Encoder名称、契约版本、特征坐标系和布局 |
| `auxiliary` | 字典 | 不作为通用依赖的模型专用附加信息 |
| `diagnostics` | 字典 | 运行耗时等诊断值 |

至少填一种特征。输出使用框架无关的`Any`载体，验证器只检查公共形状和元数据，因此
PyTorch Tensor可以保留设备、dtype和计算图，不会被平台核心强制转成NumPy。

不是所有Planner都能理解所有特征。例如纯BEV Planner可以要求`bev_features`，token
Planner可以要求`tokens`；模型配置和后续兼容性检查负责配对。可插拔的含义是统一装配和
运行边界，而不是任意Encoder与任意Planner天然语义兼容。

## 当前参考实现

- `EgoHistoryEncoder`：把历史自车状态作为token，用于验证非视觉/融合Encoder也能接入。
- `CameraStatisticsEncoder`：把每个相机帧的RGB均值与标准差作为token，验证真实图片、mask
  和切换机制；它不是可训练视觉骨干，也不是性能基线。

后续ResNet、ViT、BEVFormer、BEVMamba或自研Encoder应复用同一个`run_encoder()`入口。
