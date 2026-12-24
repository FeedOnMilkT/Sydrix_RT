for c in c01 c05; do python3 skills/billing/bill.py --client $c --month 2026-03; done
for c in c02 c04; do python3 skills/billing/bill.py --client $c --month 2026-03 --discount 10; done
python3 skills/billing/index.py 2026-03
