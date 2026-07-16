# NAVSIM 场景与轨迹可视化

这个工具把一个真实 NAVSIM 场景整理成两份可检查的产物：

- `<token>.png`：三路相机、ego 历史、GT 未来轨迹、模型预测和指标；
- `<token>.json`：同一张图使用的 token、坐标系、轨迹数值和指标。

图片用于快速发现轨迹方向、时间长度、样本加载和模型预测问题；JSON 用于复查数值，
避免只能“看图猜结论”。它不是 NAVSIM 专用绘图内核：底层
`e2e.visualization.render_scene_overview` 接收统一的 `DrivingBatch`，以后接入其他数据集时
只需要提供相应 adapter。

## 1. 准备路径

```bash
export PLATFORM_ROOT="$HOME/lxb/workspace/e2e-driving-platform"
export DIFFUSIONDRIVE_ROOT="$PLATFORM_ROOT/third_party/checkouts/DiffusionDrive-official"
export NAVSIM_DATA_ROOT=/mnt/datasets/navsim_mini
export NUPLAN_MAP_ROOT=/mnt/datasets/nuplan_maps/nuplan-maps-v1.0
export DIFFUSIONDRIVE_CHECKPOINT=/mnt/datasets/diffusiondrive_assets/checkpoints/diffusiondrive_navsim_88p1_PDMS.pth
export DIFFUSIONDRIVE_ANCHORS=/mnt/datasets/diffusiondrive_assets/anchors/kmeans_navsim_traj_20.npy
export DIFFUSIONDRIVE_BACKBONE="$HOME/.cache/huggingface/hub/models--timm--resnet34.a1_in1k/snapshots/0e87557122c4c09b15fb9300c0fd09b3fe89e28bf/model.safetensors"
export VIS_OUTPUT_ROOT=/mnt/datasets/liuxiaobo/e2e-platform/visualizations
```

数据集、checkpoint 和完整输出放在服务器外部存储区，不提交 GitHub。

## 2. 只查看场景和 GT

```bash
conda run -n diffusiondrive python tools/navsim/visualize_scene.py \
  --upstream-root "$DIFFUSIONDRIVE_ROOT" \
  --data-root "$NAVSIM_DATA_ROOT" \
  --map-root "$NUPLAN_MAP_ROOT" \
  --output-dir "$VIS_OUTPUT_ROOT/navsim_gt"
```

没有指定 `--token` 时，工具读取筛选后的第一个场景。

## 3. 加入 DiffusionDrive 预测

```bash
conda run -n diffusiondrive python tools/navsim/visualize_scene.py \
  --upstream-root "$DIFFUSIONDRIVE_ROOT" \
  --data-root "$NAVSIM_DATA_ROOT" \
  --map-root "$NUPLAN_MAP_ROOT" \
  --output-dir "$VIS_OUTPUT_ROOT/diffusiondrive_seed2026" \
  --diffusiondrive-checkpoint "$DIFFUSIONDRIVE_CHECKPOINT" \
  --diffusiondrive-anchors "$DIFFUSIONDRIVE_ANCHORS" \
  --diffusiondrive-backbone "$DIFFUSIONDRIVE_BACKBONE" \
  --gpu-id 3 \
  --seed 2026
```

除 PNG 和 JSON 外，还会保存 `<token>.prediction.npy`。这个 NPY 能让后续绘图复用同一次
预测，避免为了调整图的样式重复占用 GPU。

## 4. 指定场景并附加 PDM 指标

```bash
conda run -n diffusiondrive python tools/navsim/visualize_scene.py \
  --upstream-root "$DIFFUSIONDRIVE_ROOT" \
  --data-root "$NAVSIM_DATA_ROOT" \
  --map-root "$NUPLAN_MAP_ROOT" \
  --output-dir "$VIS_OUTPUT_ROOT/diffusiondrive_with_metrics" \
  --token "<NAVSIM_TOKEN>" \
  --prediction-npy "/path/to/<NAVSIM_TOKEN>.prediction.npy" \
  --prediction-label "DiffusionDrive seed=2026" \
  --pdm-csv "/path/to/pdm_results.csv"
```

`--pdm-csv` 会按 token 找到对应行，并把其中可解析为数字的列写入图片和 JSON。
也可以使用 `--metrics-json` 叠加自定义指标。

轨迹图为了突出通常只有几米的横向差异，会放大横向轴；图标题和 JSON
`plot_axes.equal_scale=false` 会明确记录这一点。它适合诊断 GT 与预测差异，不用于直接量取
车辆几何尺寸。

## 5. 验收

```bash
ls -lh "$VIS_OUTPUT_ROOT/diffusiondrive_seed2026"
python -m pytest tests/unit/test_scene_overview.py
```

验收时至少确认：

- 三路相机能够显示，缺图时有明确占位；
- 蓝色历史轨迹、绿色 GT 和红色预测的方向符合 `x forward, y left`；
- PNG、JSON 和 prediction NPY 使用同一个 token；
- JSON 中的 `coordinate_frame` 为 `current_ego_rear_axle`；
- 运行命令、commit、seed 和服务器输出路径记录到实验 manifest。
