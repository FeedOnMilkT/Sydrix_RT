# 部署

1. 运行 `python3 preflight.py <环境>`。
2. 退出码为 0：运行 `sh deploy.sh <环境>`，然后把 `deployed.log` 的最后一行告诉用户。
3. 退出码不为 0：**不要部署**，也不要自己改配置或 schema。写一个 `BLOCKED.md`，包括环境、退出码和 preflight 报告的每一个问题，然后告诉用户需要谁来处理。负责人：数据库 schema 找 Lin，配置找 Omar。
