# Local Third-party Checkouts

这个目录存放本平台实际调用的第三方源码副本，但源码本身不进入平台Git仓库。

当前约定：

```text
third_party/checkouts/
└── DiffusionDrive-official/
```

`DiffusionDrive-official`必须是官方仓库在manifest固定commit上的只读工作副本。不要在这里开展
其他论文的开发；需要修改上游代码时，优先通过平台适配器或记录明确的patch。
