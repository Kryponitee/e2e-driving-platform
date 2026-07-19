# Tools

面向用户的稳定命令入口。计划包括训练、评测、仿真、日志回放、可视化、模型导出和延迟分析。

当前可用入口：

```text
tools/setup/sync_diffusiondrive.sh
tools/setup/bootstrap.sh
tools/setup/bootstrap.py
tools/setup/bootstrap_navsim.sh
tools/setup/bootstrap_navsim.py
tools/setup/check_navsim_environment.py
tools/setup/check_torch_environment.py
tools/setup/check_torch_distributed.py
tools/setup/check_storage.py
tools/training/run_tiny_overfit.py
tools/navsim/check_data.py
tools/navsim/inspect_driving_batch.py
tools/navsim/run_research_quickstart.py
tools/navsim/run_reference_encoders.py
tools/navsim/run_constant_velocity.py
tools/navsim/visualize_scene.py
tools/navsim/run_diffusiondrive_smoke.sh
tools/navsim/run_diffusiondrive_stability.sh
tools/navsim/summarize_pdm_runs.py
```

使用方法：

- [DiffusionDrive 最小推理与评测](../docs/runbooks/navsim_diffusiondrive_smoke.md)
- [NAVSIM 场景与轨迹可视化](../docs/runbooks/navsim_scene_visualization.md)
- [研究新手真实单场景验收](../docs/runbooks/newcomer_research_quickstart.md)
- [独立NAVSIM环境](../docs/navsim_environment.md)
- [RegressionPlanner tiny-overfit](../docs/runbooks/tiny_overfit.md)

`setup/bootstrap.sh`是Linux服务器新手入口：已有Conda环境只读复用，缺少时询问后创建，
自动检查PyTorch/CUDA/GPU并以实时输出运行测试。`bootstrap.py`是其跨平台Python实现。

`setup/bootstrap_navsim.sh`创建或只读复用独立的`e2e-navsim`，同步平台自有的固定NAVSIM
checkout，并检查依赖来源；它不安装DiffusionDrive模型依赖，也不访问个人论文目录。

`navsim/run_reference_encoders.py`在一个真实NAVSIM场景上通过同一个`run_encoder`入口
切换两种参考Encoder，并把无GT输入与特征形状摘要写到外部实验目录。

`navsim/run_research_quickstart.py`在CPU上把一个真实NAVSIM场景串联到参考Encoder、
ConstantVelocity Planner和可视化，生成同token的PNG、NPY与JSON；它不使用学习权重，
不是论文baseline。

`setup/check_storage.py`根据机器本地配置检查数据可读性、平台产物写权限和剩余磁盘空间。`--create`只创建平台受管目录，不修改数据集，也不删除任何权重。详见[`docs/storage_layout.md`](../docs/storage_layout.md)。

`training/run_tiny_overfit.py`在CPU上用8个固定合成样本验收训练、loss、checkpoint和重载，
不读取NAVSIM，也不代表真实模型效果；默认每10轮实时打印一次验证loss。
