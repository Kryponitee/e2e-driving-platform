# Git与GitHub新手指南

## Git和GitHub分别是什么

- **Git**：在本地记录文件版本的工具。
- **GitHub**：保存Git仓库远端副本并支持协作的网站。
- **仓库（repository）**：一个由Git管理的项目目录。
- **提交（commit）**：带说明文字的一次版本快照。
- **分支（branch）**：从某个版本开始独立修改的一条开发线。
- **远端（remote）**：GitHub上的仓库副本，本项目名为`origin`。
- **PR（Pull Request）**：请求把一个分支的修改合并进`main`。
- **CI**：GitHub自动执行格式检查和测试。

## 本项目的日常流程

```text
更新main
  → 创建任务分支
  → 修改文件
  → 查看status和diff
  → 运行测试
  → commit
  → push
  → 创建PR
  → CI通过后合并
```

### 1. 查看当前状态

```bash
git status
```

它回答：当前在哪个分支、修改了哪些文件、哪些修改还没有提交。

### 2. 创建任务分支

```bash
git switch -c m1-navsim-mini-smoke
```

`-c`表示创建并切换。分支让当前任务与稳定的`main`隔离。

### 3. 查看具体修改

```bash
git diff
```

红色行表示删除，绿色行表示新增。提交前必须检查是否误改文件或加入敏感信息。

### 4. 选择要提交的文件

```bash
git add README.md docs/
```

`git add`不是上传，它只是把选中的修改放进“下一次提交候选区”，这个区域叫暂存区。

### 5. 创建本地提交

```bash
git commit -m "docs: explain repository structure and Git workflow"
```

提交只产生本地版本快照，不会自动上传GitHub。

### 6. 推送到GitHub

```bash
git push -u origin m1-navsim-mini-smoke
```

`push`才会把本地提交上传到GitHub。第一次推送时，`-u`建立本地分支和远端分支的对应关系。

### 7. 创建PR

PR让修改在进入`main`前可以被查看、讨论，并触发CI。合并后，`main`获得这些改动。

## 常用安全检查

```bash
git status --short --branch
git diff
git diff --staged
```

- `git diff`：尚未暂存的修改。
- `git diff --staged`：已经进入下一次提交候选区的修改。
- 不确定时先检查，不使用强制推送或破坏性恢复命令。

## 本项目禁止提交

- 密码、token、SSH私钥；
- `configs/local/*.yaml`真实路径配置；
- 数据集、checkpoint、缓存、日志和视频；
- 带个人凭证的shell历史或配置文件。

如果敏感信息已经进入commit，仅删除当前文件不够，需要立即停止推送并处理Git历史。
