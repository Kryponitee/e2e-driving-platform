# Local Configurations

本目录存放某台服务器上的真实路径配置。

复制示例并修改：

```bash
cp configs/machines/server_3090.example.yaml configs/local/server_3090.yaml
```

`configs/local/*.yaml`默认被Git忽略，不会上传GitHub。这里也不得存放密码、token或SSH私钥；
登录凭证应由SSH客户端、堡垒机或专用密钥管理机制处理。
