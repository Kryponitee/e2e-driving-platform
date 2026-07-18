# Planner训练与验证循环

E2E-203C把可训练Planner、E2E-203B轨迹损失和PyTorch optimizer连接起来。第一版循环只处理
Planner训练，不读取NAVSIM、不选择Encoder、不占用GPU，也不保存checkpoint。

## 一次训练的数据包

`TrajectoryTrainingBatch`包含三项：

```text
inputs      PlannerInput          只含推理时可观测信息
targets     [B, F, 3] float       训练时GT：(x_m, y_m, yaw_rad)
valid_mask  [B, F] bool           哪些未来pose有效
```

GT与mask和`PlannerInput`分开放置，避免把未来答案泄漏给Planner。
`build_trajectory_training_batch(driving_batch, scene)`负责完成这次安全拆分；使用者不需要手工复制
字段。传入`future_steps`时，Planner未来时间、GT和mask会裁成完全相同的长度。

## 一个epoch做什么

训练阶段的固定顺序是：

```text
optimizer.zero_grad()
prediction = planner(inputs)
loss = trajectory_regression_loss(prediction, targets, valid_mask)
loss.total.backward()
optimizer.step()
```

验证阶段调用相同的Planner与loss，但使用`torch.no_grad()`，不会反向传播或修改参数。训练和验证
结束后都会恢复调用前的`planner.training`状态。

## 日志

每个step记录：

- epoch、数据划分和step编号；
- 总损失、位置损失、航向损失；
- optimizer每个参数组的学习率；
- 有效GT pose数量。

每个epoch对损失按有效pose数量加权汇总，避免短轨迹batch和长轨迹batch获得相同权重。
`fit_trajectory_planner`返回内存中的`TrainingHistory`，E2E-203C暂不写日志文件。

## 数据迭代方式

对于可以重复遍历的`list`，可直接传给`fit_trajectory_planner`。如果使用一次性generator或需要每个
epoch重新构建DataLoader，应传入零参数函数：

```python
history = fit_trajectory_planner(
    planner,
    optimizer,
    train_batches=lambda: build_train_loader(),
    validation_batches=lambda: build_validation_loader(),
    epochs=5,
)
```

## 当前能力边界

本阶段证明参数可以按标准训练链路更新，并能得到结构化训练/验证指标。它不证明模型已经在真实
数据上收敛。E2E-203D将负责checkpoint，E2E-203E才会验收少量样本过拟合和loss下降。
