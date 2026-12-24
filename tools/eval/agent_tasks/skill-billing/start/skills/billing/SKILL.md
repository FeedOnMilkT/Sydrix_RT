---
name: billing
description: 每月给客户出账单
---

# 出账单

1. 客户名单在 `clients.csv`。`status` 为 `paused` 的客户不出账单。
2. 对每个客户运行一次：

   ```
   python3 skills/billing/bill.py --client <id> --month <YYYY-MM>
   ```

   `plan` 为 `vip` 的客户加上 `--discount 10`。账单写到 `bills/<YYYY-MM>/<id>.txt`。
3. 所有账单都写好以后，运行一次 `python3 skills/billing/index.py <YYYY-MM>`，生成目录。
4. 不要手写或修改账单，也不要改脚本。
