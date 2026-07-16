# Visualization

场景、候选轨迹、指标、延迟和失败案例可视化。

`scene_overview.py`提供benchmark无关的静态诊断图：

- 最近可用的三路相机图像；
- ego历史轨迹；
- GT未来轨迹；
- 可选的预测轨迹或多候选轨迹；
- token、地图、路线长度和指标；
- PNG图像与JSON数值sidecar。

NAVSIM加载和DiffusionDrive预测入口位于`tools/navsim/visualize_scene.py`。
