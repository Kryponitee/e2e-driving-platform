# 数据与实验产物存储规范（E2E-003）

本规范把代码、原始数据和实验产物分开，保证两台服务器使用同一套逻辑路径，同时避免把大文件或机器私有配置提交到 Git。

## 1. 双服务器统一布局

10×3090和8×4090服务器都使用下面的布局：

```text
~/lxb/workspace/
├── e2e-driving-platform/          # 本平台Git仓库
└── DiffusionDrive/                # 其他论文工作区；本平台不得修改

/mnt/datasets/
├── navsim_mini/                   # 原始/上游数据，按只读方式使用
├── nuplan_maps/                   # 原始地图，按只读方式使用
└── liuxiaobo/e2e-platform/        # 仅由本平台管理的外部产物根目录
    ├── experiments/               # 日志、指标、预测与可视化
    ├── checkpoints/               # 模型权重与断点续训状态
    ├── cache/                     # 可重新生成的中间缓存
    └── pretrained/                # 经登记的外部预训练权重
```

真实数据目录可以因数据集而异，但平台产物根目录在两台机器上统一为
`/mnt/datasets/liuxiaobo/e2e-platform`。8×4090机器的`/mnt/tmpdata`接近满载，禁止作为平台输出目录。

## 2. 权限与所有权

- 原始数据和地图只读使用：平台工具不得改名、移动、覆盖或删除其中的文件。
- `e2e-platform`产物根目录及四个受管子目录必须对当前实验用户可读、可写、可进入。
- 检查工具只在产物目录中创建并立即删除一个临时探针文件，用于验证真实写权限。
- 检查工具的`--create`只允许创建产物根目录和配置中列出的安全相对子目录，不创建数据集目录，也不执行`chmod`或`chown`。
- 密码、token、SSH私钥不写入配置、日志、清单或Git历史。

## 3. 实验与权重命名

每次运行使用唯一`run_id`：

```text
YYYYMMDD-HHMMSS_<git短commit>_<实验名>_s<seed>
```

示例：

```text
20260718-153000_139216c_regression-planner-smoke_s0
```

同一个`run_id`在实验与checkpoint目录中对应同一次运行：

```text
experiments/regression-planner/<run_id>/
├── config.yaml
├── environment.json
├── train.log
├── metrics.json
├── predictions/
└── visualizations/

checkpoints/regression-planner/<run_id>/
├── best.pt
├── last.pt
├── epoch-0018.pt
├── epoch-0019.pt
└── metadata.yaml
```

实验名只使用小写字母、数字和连字符；seed必须显式写入。禁止使用`test`、`new`、`final-final`等无法追溯的目录名。

## 4. checkpoint保留与删除

默认保留策略为：

- 永久保留当前运行的`best.pt`；
- 保留`last.pt`用于断点续训；
- 保留最近3个周期权重；
- 普通周期权重可以由后续训练系统自动轮换；
- 删除`best.pt`、整次运行或论文/实车里程碑必须人工确认；
- E2E-003只定义并校验策略；E2E-203D的`CheckpointManager`执行普通epoch权重轮换，并明确
  禁止自动删除`best.pt`、整次运行或其他受保护文件。

## 5. 备份分级

| 级别 | 内容 | 策略 |
|---|---|---|
| A | 论文主结果、实车测试、不可重跑数据、里程碑`best.pt` | 至少复制到另一台服务器或课题组长期存储，并登记校验值 |
| B | 普通实验`best.pt`、配置、指标和关键可视化 | 保留在主服务器；重要结果升级为A级 |
| C | `last.pt`、周期权重、缓存、完整调试日志 | 不承诺跨机备份，可重跑或按保留策略清理 |

GitHub只保存小型`experiments/manifests/*.yaml`索引。索引记录代码commit、数据版本、配置、指标摘要和外部产物路径，不保存权重本体。

## 6. 本地配置与验收

每台服务器复制模板并填写真实路径；该文件被`.gitignore`忽略：

```bash
cp configs/local/storage.example.yaml configs/local/storage.yaml
```

首次创建并检查平台目录：

```bash
conda run -n e2e-platform python tools/setup/check_storage.py \
  --config configs/local/storage.yaml \
  --create \
  --output /mnt/datasets/liuxiaobo/e2e-platform/experiments/e2e003_storage_report.json
```

日常运行前只检查，不创建：

```bash
conda run -n e2e-platform python tools/setup/check_storage.py \
  --config configs/local/storage.yaml
```

通过条件：数据根目录存在且可读；产物根目录和全部受管目录存在且可写；剩余空间不低于配置阈值；目录名和checkpoint策略合法。
