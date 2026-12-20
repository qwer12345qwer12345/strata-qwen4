"""Print an additive per-window ledger. No imputation beyond logged rounding."""
import csv
import sys
from pathlib import Path
from statistics import mean

with Path(__file__).with_name("samples.csv").open(newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["case"] == "ship" and r["variant"] == sys.argv[1]]
assert len(rows) == 2


def us(key):
    return round(1000 * mean(float(r[key]) for r in rows))


total = us("ms_window")
verify = us("verify")
items = dict(reach=us("reach"), host=us("host"), stage=us("stage"))
items["verify_tail"] = verify - sum(items.values())
for key in ("commit", "draft", "wait", "join", "other"):
    items[key] = us(key)
items["rounding"] = total - sum(items.values())
assert abs(items["rounding"]) <= 30 and items["verify_tail"] >= 0
for name, value in items.items():
    print(f"|{name}|{value}|{100*value/total:.2f}%|")
print(f"|合计|{total}|100%|")
print("host includes CPU", us("cpu"))
