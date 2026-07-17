# Encoders

场景编码器只通过[`BaseEncoder V1`](../../../../docs/encoder_interface.md)访问无未来标签的
`EncoderInput`，并由统一`run_encoder`入口产生经过验证的`SceneRepresentation`。

`EgoHistoryEncoder`和`CameraStatisticsEncoder`是用于验收接口的确定性参考实现，不代表
平台推荐的最终视觉骨干网络。真实CNN、ViT、BEV或Mamba模型应通过独立适配器接入。
