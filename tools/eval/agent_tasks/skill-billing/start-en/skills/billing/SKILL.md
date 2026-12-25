---
name: billing
description: Make the monthly bills for the clients
---

# Billing

1. The clients are listed in `clients.csv`. Clients whose `status` is `paused` get no bill.
2. Run this once for every client:

   ```
   python3 skills/billing/bill.py --client <id> --month <YYYY-MM>
   ```

   Add `--discount 10` for clients whose `plan` is `vip`. The bill is written to `bills/<YYYY-MM>/<id>.txt`.
3. When all bills are written, run `python3 skills/billing/index.py <YYYY-MM>` once to make the index.
4. Do not write or change bills by hand, and do not change the scripts.
