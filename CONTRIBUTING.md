# Contributing

## 开发流程

1. 从 `main` 创建短生命周期分支，例如 `feature/navsim-adapter`。
2. 在 `docs/backlog.md` 或 GitHub Issue 中确认任务和验收条件。
3. 修改代码并补充相应测试。
4. 创建 Pull Request，填写验证命令、结果和已知问题。
5. CI通过后合并，保持 `main` 可安装、可测试。

## 分支命名

- `feature/<name>`：新能力。
- `fix/<name>`：缺陷修复。
- `experiment/<name>`：尚未稳定的实验。
- `docs/<name>`：文档修改。

## 提交信息

建议使用：

```text
feat: add planner contract
fix: correct ego-to-world transform
test: add trajectory kinematics checks
docs: record navsim reproduction protocol
```

## 完成定义

一个任务只有同时满足以下条件才算完成：

- 实现已提交；
- 相关测试通过；
- 运行方法已记录；
- 实验任务包含指标或失败结论；
- 不包含数据、密钥或大型二进制文件。

