# 新成员使用指南

这份指南面向第一次接触本仓库、Git 或 E2E 自动驾驶平台的成员。

## 先判断你想做什么

| 目标 | 需要做的事 |
|---|---|
| 了解项目进度 | 阅读 `README.md`、`docs/roadmap.md` 和 `docs/backlog.md` |
| 在本机参与开发 | 克隆仓库、安装开发依赖、运行 `pytest` |
| 检查服务器数据 | 运行 `tools/navsim/check_data.py` |
| 复现DiffusionDrive评测 | 按 `docs/runbooks/navsim_diffusiondrive_smoke.md` 设置环境变量 |
| 查看场景、GT和预测轨迹 | 按 `docs/runbooks/navsim_scene_visualization.md` 生成 PNG 和 JSON |
| 验证平台训练链 | 在服务器CPU运行 `tools/training/run_tiny_overfit.py` |
| 建立独立NAVSIM环境 | 运行 `tools/setup/bootstrap_navsim.sh` |
| 从真实场景开始研究 | 运行 `tools/navsim/run_research_quickstart.py` 生成一套单场景产物 |
| 增加新模型 | 先遵守 `DrivingBatch`，再实现 Encoder/Planner 接口 |

## 1. 获取仓库

仓库为公开仓库，通过HTTPS克隆不需要GitHub账号、Token或SSH密钥。

```bash
git clone https://github.com/Kryponitee/e2e-driving-platform.git
cd e2e-driving-platform
```

`clone` 会把 GitHub 上的代码和版本历史复制到本机。数据集、checkpoint 和服务器实验输出不会
被下载，因为这些大文件不进入 Git。

## 2. 建立本地开发环境

需要 Python 3.9 或更高版本。CI 当前同时验证 Python 3.9 和 3.10，以兼容官方
DiffusionDrive 环境与平台本地开发环境。

普通电脑使用本节的`.venv`；课题组GPU服务器已经提供固定的Conda环境，直接跳到第4节。
不要在同一个仓库里同时创建两套平台开发环境。

Linux/macOS：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
```

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
```

`pip install -e` 表示可编辑安装：修改 `src/e2e/` 后不需要重新复制代码。`pytest` 全部通过，
说明本机具备参与平台核心开发的基本环境。

## 3. 理解代码和大文件放在哪里

```text
GitHub仓库
├── 平台代码、配置、测试和文档
├── 上游仓库版本号
└── 小型实验结果摘要

服务器外部存储
├── NAVSIM等数据集
├── checkpoint和模型资产
├── metric cache
└── 完整日志、CSV、视频和运行时报告
```

密码、token、SSH 私钥、数据集和 checkpoint 禁止提交到 GitHub。

## 4. 在服务器使用稳定主线

进入课题组为你分配的平台目录后：

```bash
git switch main
git pull --ff-only
git status --short --branch
```

- `switch main`：回到稳定主线；
- `pull --ff-only`：只接受安全的快进更新，不自动制造合并提交；
- `status`：确认目录没有未提交修改。

两台服务器的正式环境名为`e2e-platform`。只需在仓库根目录执行：

```bash
bash tools/setup/bootstrap.sh
```

该入口会实时报告“检查Conda、复用或创建环境、检查PyTorch/CUDA/GPU、运行测试”四个阶段。
已有环境只读复用，不会执行`pip install`或覆盖；缺少环境时会询问是否创建。已经验证的Conda
版本分别为24.1.2（10×3090）
和24.11.3（8×4090），因此平台要求Conda 24.x，不固定小版本；真正冻结的运行时是
Python 3.10、PyTorch 2.5.1和CUDA 12.1。

不要在现有服务器上手工执行`conda env create`或修改共享环境。如果是在全新的独立服务器上，
bootstrap会先询问再创建；无人值守时必须明确传入`--yes`。手工等价步骤见
`docs/environment_baseline.md`。数据路径由
机器本地的`configs/local/*.yaml`提供；不要在其他成员的论文目录中执行平台同步脚本。

## 5. 先验收平台训练链

在接触数据集前，建议先按`docs/runbooks/tiny_overfit.md`运行8样本CPU训练验收。它不需要
NAVSIM或GPU，可以确认Planner、loss、optimizer和checkpoint正常工作。

## 6. 用一个真实场景进入研究流程

tiny-overfit通过后，先创建或检查公共NAVSIM环境：

```bash
bash tools/setup/bootstrap_navsim.sh
```

该入口使用独立的`e2e-navsim`，不会链接个人论文目录，详见`docs/navsim_environment.md`。
随后按`docs/runbooks/newcomer_research_quickstart.md`运行一个CPU单场景验收。
它把真实NAVSIM图像、历史与GT转换为`DrivingBatch`，切换两个参考Encoder，通过统一Planner
接口生成ConstantVelocity轨迹，并保存PNG、NPY和JSON。该步骤不占GPU、不使用学习权重，
用于理解数据和接口，不是论文baseline。

新手在继续之前应能从产物中回答：输入相机和历史帧是什么、GT轨迹使用什么坐标系、
Encoder与Planner分别接收和输出什么、某次运行的token和产物保存在哪里。

## 7. 检查 NAVSIM 数据

设置本机或服务器实际路径：

```bash
export NAVSIM_DATA_ROOT=/path/to/navsim_mini
export NUPLAN_MAP_ROOT=/path/to/nuplan-maps-v1.0
export DIFFUSIONDRIVE_CHECKPOINT=/path/to/checkpoint.pth
export DIFFUSIONDRIVE_ANCHORS=/path/to/anchors.npy
```

然后执行只读检查：

```bash
python tools/navsim/check_data.py \
  --data-root "$NAVSIM_DATA_ROOT" \
  --map-root "$NUPLAN_MAP_ROOT" \
  --checkpoint "$DIFFUSIONDRIVE_CHECKPOINT" \
  --anchors "$DIFFUSIONDRIVE_ANCHORS" \
  --require-assets
```

这一步只检查文件数量、目录结构和资产是否存在，不会运行模型。

## 8. 检查一个真实 DrivingBatch

固定的 NAVSIM/DiffusionDrive checkout 准备好后：

```bash
python tools/navsim/inspect_driving_batch.py \
  --upstream-root third_party/checkouts/DiffusionDrive-official \
  --data-root "$NAVSIM_DATA_ROOT" \
  --map-root "$NUPLAN_MAP_ROOT" \
  --camera-history current
```

输出只包含形状、dtype、token 和坐标约定，不会把图像或点云写入 Git。

## 9. 复现官方基线

完整环境变量和命令见：

- `docs/runbooks/navsim_diffusiondrive_smoke.md`
- `experiments/manifests/m1_navsim_seed_stability_20260717.yaml`

建议新成员先运行一个场景，确认成功后再扩大场景数。当前固定 seed 的 10 场景重复评测已经
验证为场景级指标完全一致。

## 10. 开始一个开发任务

```bash
git switch main
git pull --ff-only
git switch -c feature/short-task-name
```

修改后依次执行：

```bash
git status
git diff
pytest
git add <相关文件>
git commit -m "feat: describe the change"
git push -u origin feature/short-task-name
```

然后创建 Pull Request，等待 CI 通过再合并。更详细的 Git 解释见
`docs/git_quickstart.md`。

## 当前能力边界

已经具备：

- NAVSIM mini 数据完整性检查；
- 固定版本 DiffusionDrive 官方推理和 PDM 评测；
- 固定随机种子、重复运行比较、耗时和显存记录；
- DrivingBatch V1 数据契约和 NAVSIM 单场景适配。
- RegressionPlanner合成训练、验证、checkpoint、恢复和tiny-overfit入口。

尚未具备：

- 平台自有NAVSIM真实训练入口；
- 可切换的 Regression/Anchor/Diffusion/Flow Planner；
- 闭环 CARLA/Bench2Drive；
- 实车运行时。

因此，新成员目前可以可靠复现实验和参与数据/接口开发，但不能把本仓库理解为已经完成的整车
自动驾驶软件。
