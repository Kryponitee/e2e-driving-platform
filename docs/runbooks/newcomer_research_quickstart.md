# 研究新手：真实 NAVSIM 单场景验收

完成 README 第 4 步 CPU tiny-overfit 后，使用本入口从“平台可以训练”进入“理解真实自动驾驶数据”。
它只读取一个 NAVSIM mini 场景，在 CPU 上依次验收：

```text
NAVSIM → DrivingBatch → 参考 Encoder → PlannerInput
       → ConstantVelocity Planner → TrajectorySet → PNG/JSON
```

本入口不运行 DiffusionDrive、不读取学习权重、不占 GPU，也不产生论文 baseline。参考 Encoder 和
ConstantVelocity Planner 只用于解释并验证可替换接口。

## 1. 准备独立环境与路径

先在平台仓库根目录创建或检查公共环境：

```bash
bash tools/setup/bootstrap_navsim.sh
```

该命令使用`e2e-navsim`，不依赖个人`diffusiondrive`环境。环境组成与检查报告见
[`docs/navsim_environment.md`](../navsim_environment.md)。

以下路径是 10×3090 课题组服务器的示例。新成员使用其他机器时应替换为该机器的真实路径：

```bash
export NAVSIM_DATA_ROOT=/mnt/datasets/navsim_mini
export NUPLAN_MAP_ROOT=/mnt/datasets/nuplan_maps/nuplan-maps-v1.0
export E2E_RESEARCH_QUICKSTART_OUTPUT=/mnt/datasets/liuxiaobo/e2e-platform/experiments/newcomer_navsim_s2
```

工具默认从平台自己的`third_party/checkouts/DiffusionDrive-official`读取固定版本的NAVSIM v1
加载代码，不会运行DiffusionDrive，也不会访问成员用于其他论文的独立工作目录。

每次运行应使用新的输出目录名。工具拒绝覆盖非空目录，防止误删或混合实验产物。

## 2. 运行

在平台仓库根目录执行：

```bash
conda run --no-capture-output -n e2e-navsim \
  python tools/navsim/run_research_quickstart.py
```

也可以不设置环境变量，改用显式参数：

```bash
conda run --no-capture-output -n e2e-navsim \
  python tools/navsim/run_research_quickstart.py \
  --data-root "$NAVSIM_DATA_ROOT" \
  --map-root "$NUPLAN_MAP_ROOT" \
  --output-dir "$E2E_RESEARCH_QUICKSTART_OUTPUT"
```

## 3. 产物

```text
<output-dir>/
├── data_report.json
├── driving_batch.json
├── encoder_report.json
├── summary.json
├── <token>.prediction.npy
├── <token>.trajectory_set.json
├── <token>.png
└── <token>.json
```

- `data_report.json`：数据、传感器目录和地图完整性；
- `driving_batch.json`：真实输入和 GT 的 shape、dtype、坐标系与 token；
- `encoder_report.json`：同一输入切换两个参考 Encoder 后的输出契约；
- `prediction.npy`：ConstantVelocity 参考轨迹；
- `trajectory_set.json`：Planner 输入和统一轨迹输出；
- `png/json`：三路相机、历史、GT、预测和绘图元数据；
- `summary.json`：本次验收结论和全部产物地址。

## 4. 通过条件

- 终端最后显示 `[research-quickstart] PASSED`；
- `summary.json.status == "passed"`；
- `scope.real_navsim_scene == true`；
- `scope.gpu_used == false`；
- `scope.learned_checkpoint_used == false`；
- PNG 中相机、历史轨迹、GT 和 ConstantVelocity 预测方向合理；
- 所有 JSON 和 NPY 使用同一个 token。

完成后先检查图像和 JSON，再进入学习模型 baseline。不要把参考 Planner 的输出作为论文指标。
