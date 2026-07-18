# Training

公共训练损失、训练循环、优化器、checkpoint和回调。具体算法结构留在模型模块中。

当前提供`trajectory_regression_loss`：接收Torch预测轨迹`[B, F, 3]`、同形状GT和
`[B, F]`布尔mask，返回总损失、位置损失、周期安全的航向损失和有效pose数量。GT只进入
训练层，不进入`PlannerInput`或Planner推理接口。

完整数学与边界说明见[`docs/trajectory_loss.md`](../../../docs/trajectory_loss.md)。

`fit_trajectory_planner`把Planner、轨迹损失和optimizer组成多epoch训练/验证循环，返回包含
epoch、step、loss、学习率和有效pose数量的`TrainingHistory`。完整说明见
[`docs/training_loop.md`](../../../docs/training_loop.md)。

`CheckpointManager`在外部运行目录中原子保存`best.pt`、`last.pt`和最近3个普通epoch，
`load_checkpoint`恢复Planner、optimizer、epoch和global step。说明见
[`docs/checkpointing.md`](../../../docs/checkpointing.md)。

`run_tiny_overfit`与`tools/training/run_tiny_overfit.py`用8个固定合成样本验收loss下降、
checkpoint和重载一致性。它是训练系统冒烟测试，不是NAVSIM模型。运行说明见
[`docs/runbooks/tiny_overfit.md`](../../../docs/runbooks/tiny_overfit.md)。
