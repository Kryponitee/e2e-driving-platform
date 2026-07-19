# 双服务器PyTorch/CUDA环境基线

本文记录平台新开发环境的共同基线。论文官方环境继续独立保留，例如DiffusionDrive仍使用
其上游要求的`diffusiondrive`环境，不因平台升级而被覆盖。

## 机器盘点（2026-07-17）

| 项目 | 10×3090 | 8×4090 |
|---|---|---|
| OS | Ubuntu 20.04.6 LTS | Ubuntu 20.04.6 LTS |
| Kernel | 5.4.0-216-generic | 5.4.0-216-generic |
| GPU | 10×RTX 3090 24GB | 8×RTX 4090 24GB |
| Compute capability | 8.6 | 8.9 |
| Driver | 535.247.01 | 535.247.01 |
| `nvidia-smi` CUDA上限 | 12.2 | 12.2 |
| 系统`nvcc` | 11.8.89 | 11.8.89 |
| CPU | 2×Xeon Platinum 8375C，128线程 | 2×Xeon Platinum 8350C，128线程 |
| RAM | 377GiB | 251GiB |
| 系统盘可用空间 | 约338GB | 约263GB |
| `/mnt/datasets`可用空间 | 约2.3TB | 约1.1TB |

盘点时两台机器均有其他任务占用GPU。后续只使用当时明确空闲的3090-5号卡与4090-0/1号卡
执行了小矩阵验收，没有终止或抢占其他进程。8×4090的`/mnt/tmpdata`接近满载，不应用作
新环境或平台输出位置。

## 冻结候选

| 组件 | 版本 |
|---|---|
| Conda | 24.x（3090验证24.1.2；4090验证24.11.3） |
| Conda环境名 | `e2e-platform` |
| Python | 3.10 |
| PyTorch | 2.5.1 |
| torchvision | 0.20.1 |
| PyTorch CUDA runtime | 12.1 |
| 安装源 | PyTorch官方cu121 wheel |

Conda只负责创建和隔离环境，因此冻结24.x主版本而不要求两台机器使用相同小版本。模型运行时
由后续各行和配置文件精确固定。创建环境统一设置`CONDA_SOLVER=classic`，以绕开8×4090
机器base环境已知的`conda-libmamba-solver QueryFormat`警告。

选择CUDA 12.1是因为两台机器的535驱动均满足CUDA 12.x最低驱动要求，同时4090现有
`lxb_edm1`环境已经能够加载`torch 2.5.1+cu121`并识别8张GPU。PyTorch官方提供该组合
的固定安装包：

- <https://docs.pytorch.org/get-started/previous-versions/#v251>
- <https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html>

平台不使用Conda版PyTorch：当前defaults channel会为该组合解析出MKL 2025.0，进而在
导入`torch`时触发`undefined symbol: iJIT_NotifyEvent`。该问题已在10×3090服务器复现。
官方cu121 wheel不依赖该Conda MKL组合，并已在8×4090服务器完成单卡验证。

候选版本只有在两台机器的CPU、单卡GPU和双卡NCCL检查全部通过后才转为正式基线。

## 验收进度（环境定义`40c0af7`，NCCL验收`e91d944`）

| 检查 | 10×3090 | 8×4090 |
|---|---|---|
| Python | 3.10.20 | 3.10.14 |
| `torch` | 2.5.1+cu121 | 2.5.1+cu121 |
| cuDNN | 9.1.0 | 9.1.0 |
| NCCL运行库 | 2.21.5 | 2.21.5 |
| 全卡识别与CPU计算 | 通过 | 通过 |
| 单卡GPU计算 | 通过（5号卡） | 通过（0号卡） |
| 平台测试 | 34 passed | 34 passed |
| Ruff | 通过 | 通过 |
| 双卡NCCL | 通过（物理卡5、2） | 通过（物理卡0、1） |

两台机器的两个进程均通过NCCL完成标量`all_reduce`，`world_size=2`且结果为3.0。因此
`E2E-002`已完成，当前组合转为平台正式环境基线。

## 创建独立环境

推荐在平台仓库根目录运行：

```bash
bash tools/setup/bootstrap.sh
```

如果`e2e-platform`已经存在，脚本只检查、不修改；如果不存在，交互终端会先询问是否创建。
无人值守的新机器需要明确运行`bash tools/setup/bootstrap.sh --yes`。脚本实时转发Conda、pip、
环境检查和pytest输出，不会再出现长时间无提示。

以下是仅用于排障的手工等价命令：

```bash
CONDA_SOLVER=classic conda env create \
  --file configs/environment/platform-cu121.yaml
conda run -n e2e-platform python -m pip install \
  --requirement configs/environment/torch-cu121.txt
conda run -n e2e-platform python -m pip install -e ".[dev]"
```

如果环境已经存在，应先检查并讨论，不要覆盖或删除。新环境不得修改`diffusiondrive`、
`lxb_edm1`等论文环境。

## 验收命令

默认使用自动识别模式，不需要新手填写GPU数量或型号，也不执行GPU矩阵计算：

```bash
conda run --no-capture-output -n e2e-platform \
  python tools/setup/check_torch_environment.py --skip-gpu-math
```

需要严格验收指定机器时，仍可显式提供期望值，例如10×3090：

```bash
conda run --no-capture-output -n e2e-platform \
  python tools/setup/check_torch_environment.py \
  --expected-gpus 10 --expected-gpu-name "RTX 3090" --skip-gpu-math
```

双卡NCCL测试只占用明确选中的两张空闲GPU：

```bash
CUDA_VISIBLE_DEVICES=0,1 conda run -n e2e-platform \
  torchrun --standalone --nproc-per-node=2 \
  tools/setup/check_torch_distributed.py
```

如果GPU忙，只允许增加`--skip-gpu-math`做CPU与环境信息检查；不得为了验收终止他人进程。
