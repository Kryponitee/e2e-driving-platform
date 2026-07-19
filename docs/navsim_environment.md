# 独立 NAVSIM 环境

`e2e-navsim`是平台的公共NAVSIM数据、地图、训练与评测环境。它解决两个问题：

1. 新成员不再依赖某位成员预先配置的`diffusiondrive`环境；
2. NAVSIM公共工具不会链接或修改个人论文复现目录。

## 三个环境的边界

| 环境 | 用途 | 是否包含DiffusionDrive模型依赖 |
|---|---|---|
| `e2e-platform` | 平台核心接口、单元测试、tiny-overfit | 否 |
| `e2e-navsim` | NAVSIM数据读取、地图、公共训练和评测 | 否 |
| `diffusiondrive` | 官方DiffusionDrive论文复现 | 是 |

`e2e-navsim`使用双服务器共同验证的Python 3.10、PyTorch 2.5.1与CUDA 12.1基准。
NAVSIM源码来自平台仓库内部的固定checkout：

```text
third_party/checkouts/DiffusionDrive-official
```

该目录由manifest固定到commit `9b52ed0ec06b073d82d6f392ab084c7b301c8681`。同步脚本只操作
这个平台自有checkout，不扫描或修改`~/lxb/workspace/DiffusionDrive`等个人论文目录。
同步时先尝试限时Git克隆；课题组网络无法访问Git smart-HTTP时，自动切换到具有固定
SHA-256的GitHub官方归档。两种模式都由环境检查器核对commit和NAVSIM模块来源。

## 一键创建或检查

在平台仓库根目录执行：

```bash
bash tools/setup/bootstrap_navsim.sh
```

脚本实时显示六个阶段：

1. 检查Conda；
2. 获取或核对固定的NAVSIM源码checkout；
3. 创建或只读复用`e2e-navsim`；
4. 安装平台PyTorch/CUDA基准；
5. 安装NAVSIM公共依赖；
6. 验证Python、PyTorch、CUDA、上游commit、模块来源和常用依赖导入。

首次创建时会询问确认。无人值守机器必须明确授权：

```bash
bash tools/setup/bootstrap_navsim.sh --yes
```

如果环境已经存在，脚本不会执行`pip install`，只做检查。这样可以避免一次检查意外改变共享环境。
需要GPU也必须可见时增加`--require-gpu`；默认检查CUDA wheel版本，但允许CPU-only的数据读取机器通过。

如果首次安装被断网或手动中止，环境目录可能已经创建但依赖不完整。此时明确运行：

```bash
bash tools/setup/bootstrap_navsim.sh --repair
```

`--repair`只续装`e2e-navsim`的固定依赖，不删除环境，也不修改`e2e-platform`、`diffusiondrive`
或个人论文目录。普通复查不要添加该参数。

成功结尾为：

```text
[navsim-bootstrap] PASSED: e2e-navsim is independent, importable, and ready for NAVSIM work
```

## 只重新检查，不安装

```bash
conda run --no-capture-output -n e2e-navsim \
  python tools/setup/check_navsim_environment.py \
  --upstream-root third_party/checkouts/DiffusionDrive-official
```

检查报告中的`navsim_module`必须位于`third_party/checkouts/DiffusionDrive-official`，
`member_paper_checkout_linked`必须为`false`。如果它指向个人`DiffusionDrive`目录，验收失败。

## 在课题组10×3090服务器读取真实场景

数据集不由环境脚本下载。课题组服务器已有数据时，在仓库根目录执行：

```bash
export NAVSIM_DATA_ROOT=/mnt/datasets/navsim_mini
export NUPLAN_MAP_ROOT=/mnt/datasets/nuplan_maps/nuplan-maps-v1.0
export E2E_RESEARCH_QUICKSTART_OUTPUT=/mnt/datasets/liuxiaobo/e2e-platform/experiments/newcomer_navsim_s2

conda run --no-capture-output -n e2e-navsim \
  python tools/navsim/run_research_quickstart.py
```

每次使用新的输出目录名，例如把`s2`改成`s3`。公共用户需要把三个变量改成自己机器上的真实路径；
示例中的`/mnt/datasets/...`不是自动下载地址。

## 配置来源

- `configs/environment/navsim-cu121.yaml`：Python、pip和基础构建工具；
- `configs/environment/torch-cu121.txt`：PyTorch 2.5.1与torchvision 0.20.1官方CUDA 12.1 wheel；
- `configs/environment/navsim-runtime.txt`：NAVSIM v1公共数据、地图、训练与评测依赖；
- `third_party/manifests/diffusiondrive.yaml`：NAVSIM兼容上游仓库和固定commit。

`diffusers`、DiffusionDrive Agent和论文checkpoint不属于`e2e-navsim`。复现论文时仍使用单独的
`diffusiondrive`环境，避免论文依赖反向污染平台公共环境。
