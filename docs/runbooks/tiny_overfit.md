# RegressionPlanner tiny-overfit验收

tiny overfit让模型反复学习8个固定合成样本，用来确认数据、Planner、loss、optimizer和checkpoint
已经真正连通。它不是NAVSIM训练，也不代表自动驾驶能力。

## 前置条件

- 在仓库根目录执行；
- 使用已经安装PyTorch的`e2e-platform` Conda环境；
- checkpoint与报告写入平台外部产物区；
- 默认设备为CPU，不占GPU。

## 运行

先为本次运行设置唯一名称。下面的路径是课题组两台服务器的统一规范：

```bash
RUN_ID=manual_tiny_overfit_s7

PYTHONPATH=src CONDA_SOLVER=classic conda run --no-capture-output -n e2e-platform \
  python tools/training/run_tiny_overfit.py \
  --checkpoint-dir "/mnt/datasets/liuxiaobo/e2e-platform/checkpoints/regression-planner/${RUN_ID}" \
  --output "/mnt/datasets/liuxiaobo/e2e-platform/experiments/${RUN_ID}/tiny_overfit.json" \
  --device cpu \
  --seed 7 \
  --epochs 120
```

`--no-capture-output`让Conda实时转发输出。脚本在第1轮、每10轮和最后一轮打印验证loss；可用
`--progress-every 5`修改间隔。最终JSON仍写入`--output`指定路径并在完成时打印。

脚本会自动创建输出父目录。checkpoint目录可以是空目录、尚不存在的目录，或者之前由本平台
CheckpointManager创建的目录；它拒绝接管其他非空目录。

## 通过条件

JSON中的`status`必须为`passed`，同时满足：

- `samples == 8`；
- `loss_ratio <= 0.05`，即最终验证loss不超过初始值的5%；
- `reload_max_abs_error <= 1e-7`；
- `recent_epoch_files`只包含最后3个epoch；
- `best.pt`和`last.pt`存在。

`loss_ratio`比固定绝对loss更稳健，因为它衡量同一次初始化前后的相对下降。重载误差门禁证明
`last.pt`确实恢复了训练结束时的Planner，而不是只检查文件存在。

## 输出

```text
experiments/<run_id>/tiny_overfit.json       小型验收报告，可长期保留
checkpoints/regression-planner/<run_id>/     合成模型checkpoint，不上传GitHub
```

这些checkpoint只用于验证平台训练系统，不应用于NAVSIM评测、论文结果或实车。

## 常见失败

- loss几乎不下降：检查梯度、mask、学习率和目标对齐；
- 重载预测不一致：检查checkpoint保存时机和模型结构参数；
- 拒绝checkpoint目录：换一个新的run id，不要删除安全检查或指向数据集目录；
- 提示缺少PyTorch：切换到服务器`e2e-platform`环境，普通轻量`.venv`默认不安装PyTorch。
