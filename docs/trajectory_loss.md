# Regression Planner轨迹损失

E2E-203B定义Regression Planner第一版监督损失。它只负责比较预测与GT，不读取NAVSIM、
不创建优化器，也不保存checkpoint。

## 输入边界

```text
predictions  [B, F, 3] float Torch Tensor
targets      [B, F, 3] float Torch Tensor
valid_mask   [B, F]    bool Torch Tensor
```

最后一维固定为`(x_m, y_m, yaw_rad)`。三个Tensor必须位于相同设备，预测和GT必须使用相同
浮点dtype。每个batch样本至少包含一个有效GT点。

GT与mask由训练层从`DrivingBatch.target_trajectory`和`target_mask`转换得到，禁止加入
`PlannerInput`。因此推理时Planner仍然无法读取未来答案。

## 位置损失

只选择mask为真的pose，对`x/y`计算Smooth L1平均值：

```text
L_position = SmoothL1(pred_xy[mask], target_xy[mask], beta=1.0 m)
```

无效padding不会先参与逐元素运算，所以被mask位置即使是NaN也不会污染loss。

## 航向损失

角度差先折回`[-π, π]`：

```text
delta = pred_yaw - target_yaw
wrapped_delta = atan2(sin(delta), cos(delta))
L_heading = SmoothL1(wrapped_delta, 0, beta=0.1 rad)
```

这样`179°`和`-179°`会按约`2°`处理，而不是`358°`。

## 总损失

```text
L_total = L_position + heading_weight * L_heading
```

默认`heading_weight=1.0`。返回的`TrajectoryLossResult`保留三个可反向传播的Torch标量，并
额外记录`valid_pose_count`用于日志核对。

## 当前能力边界

E2E-203B只证明损失数学、mask和梯度正确。它不代表模型已经训练，也不需要NAVSIM或GPU。
后续E2E-203C才会把Planner、loss、optimizer和epoch循环连接起来。
