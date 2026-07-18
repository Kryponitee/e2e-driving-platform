# Planner checkpoint管理

E2E-203D为训练循环提供断点保存和恢复。checkpoint只写入外部产物区，不提交GitHub，也不放入
原始数据目录。

## 目录布局

每次实验使用独立目录：

```text
/mnt/datasets/liuxiaobo/e2e-platform/checkpoints/<planner>/<run_id>/
├── .e2e-checkpoint-run.json
├── best.pt
├── last.pt
├── epoch-0003.pt
├── epoch-0004.pt
├── epoch-0005.pt
└── metadata.yaml
```

- `best.pt`：当前验证损失最优的独立副本；
- `last.pt`：最近完成epoch的独立副本，用于断点续训；
- `epoch-XXXX.pt`：普通周期权重，默认只保留最近3个；
- `metadata.yaml`：JSON格式的YAML兼容索引，可直接用文本编辑器查看，不包含权重。

隐藏的`.e2e-checkpoint-run.json`是安全标记。管理器只接管自己创建或已经带有兼容标记的运行
目录；如果目录非空但没有标记，会拒绝启动，避免误把数据集或他人的普通目录当作checkpoint目录。

轮换器只删除严格匹配`epoch-<数字>.pt`的普通周期文件。它不会删除`best.pt`、`last.pt`、
`milestone.pt`、整个运行目录或其他文件。best即使来自已轮换的旧epoch，仍由独立副本保留。

## checkpoint内容

V1保存：

- schema版本；
- Planner参数；
- optimizer状态；
- 已完成epoch和global step；
- 当前验证指标和历史best指标；
- 仅含有限数值和JSON安全类型的小型metadata。

文件先写入同目录临时文件，完成刷新后再原子替换正式文件。加载使用
`torch.load(..., weights_only=True)`并检查schema与必需字段。

## 新训练

```python
from e2e.training import CheckpointManager, fit_trajectory_planner

manager = CheckpointManager(
    "/mnt/datasets/liuxiaobo/e2e-platform/checkpoints/regression-planner/<run_id>",
    keep_recent=3,
    mode="min",
)
history = fit_trajectory_planner(
    planner,
    optimizer,
    train_batches,
    validation_batches,
    epochs=5,
    checkpoint_manager=manager,
)
```

每个epoch验证完成后，训练循环使用验证总损失更新checkpoint。

## 断点续训

```python
from e2e.training import fit_trajectory_planner, load_checkpoint

state = load_checkpoint(run_directory, planner, optimizer)
history = fit_trajectory_planner(
    planner,
    optimizer,
    train_batches,
    validation_batches,
    epochs=3,
    start_epoch=state.epoch,
    global_step=state.global_step,
    checkpoint_manager=manager,
)
```

传入运行目录时默认加载`last.pt`。也可以显式传`best.pt`用于评测，但从best继续训练会回到best所对应
的epoch和optimizer状态。

## 当前能力边界

本阶段恢复模型、optimizer、epoch和global step。尚未保存DataLoader游标、分布式进程状态、混合
精度GradScaler或完整随机数状态，因此还不承诺bitwise完全一致的中断恢复；这些能力在真实训练和
DDP阶段按需扩展。
