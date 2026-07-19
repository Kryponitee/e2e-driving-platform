# Configurations

配置用于组装数据集、传感器、编码器、规划器、控制器和评测环境。实验配置应尽量只记录相对于组件默认值的差异。

配置组：

```text
dataset/ environment/ experiment/ machines/ local/
```

其中：

- `dataset/`保存可公开的数据集结构和环境变量约定。
- `environment/`保存平台公共Python/PyTorch/CUDA环境定义。
- `experiment/`保存可复现的实验参数。
- `machines/`保存不含密码和个人路径的机器配置示例。
- `local/`保存真实服务器路径，除示例文件外不进入Git。

存储路径模板见`local/storage.example.yaml`；复制为`local/storage.yaml`后填写机器真实路径。完整外部存储规范见`docs/storage_layout.md`。

公共配置不得包含密码、token或SSH私钥。

`environment/platform-cu121.yaml`定义平台核心环境；`environment/navsim-cu121.yaml`和
`environment/navsim-runtime.txt`定义独立的NAVSIM公共环境。论文复现环境不写入这些公共配置。
