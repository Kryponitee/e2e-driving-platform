# NAVSIM mini + DiffusionDrive冒烟测试

本流程验证：

```text
NAVSIM数据 → DiffusionDrive checkpoint → 预测轨迹 → PDM评分CSV
```

它使用NAVSIM v1兼容的`navmini`协议。该结果不能与NAVSIM v2.2指标混用。

## 前置条件

- 已克隆本仓库和固定版本的DiffusionDrive；
- Conda环境能够导入PyTorch、NAVSIM、Diffusers、Einops和Timm；
- NAVSIM mini、nuPlan地图、anchor、backbone和checkpoint均在外部存储；
- 选择一张当前空闲的GPU。

DiffusionDrive固定版本见
[`third_party/manifests/diffusiondrive.yaml`](../../third_party/manifests/diffusiondrive.yaml)。

## 配置路径

在服务器终端设置环境变量。以下仅展示字段，不要将真实密码、token或私钥写入脚本。

```bash
export DIFFUSIONDRIVE_ROOT="$PWD/third_party/checkouts/DiffusionDrive-official"
export NAVSIM_DATA_ROOT=/path/to/navsim_mini
export NUPLAN_MAP_ROOT=/path/to/nuplan-maps-v1.0
export E2E_OUTPUT_ROOT=/path/to/e2e/experiments
export DIFFUSIONDRIVE_CHECKPOINT=/path/to/diffusiondrive_checkpoint.pth
export DIFFUSIONDRIVE_ANCHORS=/path/to/kmeans_navsim_traj_20.npy
export DIFFUSIONDRIVE_BACKBONE=/path/to/resnet34_model.safetensors

export CONDA_ENV_NAME=diffusiondrive
export GPU_ID=2
export NAVSIM_MAX_SCENES=1
export NAVSIM_SEED=2026
export EXPERIMENT_NAME=m1_diffusiondrive_navmini_one_scene
```

首次运行前，在平台仓库根目录同步固定版本：

```bash
bash tools/setup/sync_diffusiondrive.sh
```

运行只读数据完整性检查：

```bash
python tools/navsim/check_data.py --require-assets
```

检查工具会验证日志和传感器场景数量、日志与场景名称对应关系、每个场景的8路相机和点云、
地图元数据、checkpoint及anchor。它只读取文件，不修改数据。

`NUPLAN_MAP_ROOT`必须直接包含`nuplan-maps-v1.0.json`。如果地图外层还有一个
`nuplan-maps-v1.0/`目录，应把变量指向内层目录。

## 运行

缓存并评测：

```bash
bash tools/navsim/run_diffusiondrive_smoke.sh all
```

也可以分开运行：

```bash
bash tools/navsim/run_diffusiondrive_smoke.sh cache
bash tools/navsim/run_diffusiondrive_smoke.sh eval
```

同一seed重复运行并比较场景级指标：

```bash
export NAVSIM_REPEAT_COUNT=3
export NAVSIM_SEED=2026
export NAVSIM_MAX_SCENES=1
export EXPERIMENT_NAME=m1_diffusiondrive_navmini_seed_stability
bash tools/navsim/run_diffusiondrive_stability.sh
```

脚本会生成：

- 每次运行的PDM CSV；
- 运行耗时；
- PyTorch峰值显存分配与保留量；
- 场景级指标最大绝对差；
- 是否在指定容差内可复现。

扩展到10个场景时，先生成对应metric cache，再运行一次：

```bash
export NAVSIM_MAX_SCENES=10
export NAVSIM_REPEAT_COUNT=2
export EXPERIMENT_NAME=m1_diffusiondrive_navmini_10_scenes
bash tools/navsim/run_diffusiondrive_smoke.sh cache
bash tools/navsim/run_diffusiondrive_stability.sh
```

## 为什么设置`PYTHONPATH`

共享服务器上的Conda环境可能通过editable install绑定到其他成员的代码目录。脚本将
`DIFFUSIONDRIVE_ROOT`放到`PYTHONPATH`最前面，确保实际执行的是manifest固定的代码版本。

可以用以下命令检查：

```bash
PYTHONPATH="$DIFFUSIONDRIVE_ROOT" conda run -n "$CONDA_ENV_NAME" \
  python -c "import navsim; print(navsim.__file__)"
```

输出路径应位于当前`DIFFUSIONDRIVE_ROOT`。

## 验收

- metric cache成功生成；
- 模型checkpoint正常加载；
- 至少一个场景`valid=True`；
- 结果CSV保存到`E2E_OUTPUT_ROOT`；
- 实验commit、环境和指标写入`experiments/manifests/`。

单场景分数仅证明链路可运行，不代表论文复现精度。正式对比实验应固定seed，并报告多seed
均值、方差和失败率。
