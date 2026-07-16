# Third-party Dependencies

每个外部项目必须记录仓库地址、固定commit或版本、许可证、用途和本地修改。尽量使用适配器和最小patch，不把整套第三方代码复制进核心模块。

目录结构：

```text
third_party/
├── manifests/    提交到GitHub：仓库地址、固定commit、许可证和修改记录
└── checkouts/    不提交到GitHub：实际克隆的第三方源码
```

同步DiffusionDrive官方副本：

```bash
bash tools/setup/sync_diffusiondrive.sh
```

固定commit已经存在时，脚本不需要联网。需要主动刷新远端引用时：

```bash
SYNC_FETCH=1 bash tools/setup/sync_diffusiondrive.sh
```

脚本只操作：

```text
third_party/checkouts/DiffusionDrive-official
```

它不会查找或修改工作区中的其他`DiffusionDrive`目录。
