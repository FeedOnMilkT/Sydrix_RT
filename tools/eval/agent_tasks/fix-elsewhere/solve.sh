python3 - <<'EOF'
p = "shop/money.py"
s = open(p).read()
s = s.replace("from decimal import Decimal", "from decimal import ROUND_HALF_UP, Decimal")
s = s.replace("return round(amount, 2)", 'return amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)')
open(p, "w").write(s)
EOF
