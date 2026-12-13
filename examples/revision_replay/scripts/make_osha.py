import csv
import datetime
import sys
from pathlib import Path

sys.path.insert(0, "kit")
from build_world import read_osha

rows = read_osha(Path("osha.zip"))
pre = [
    r
    for r in rows
    if datetime.datetime.strptime(r["EventDate"].strip(), "%m/%d/%Y").date()
    < datetime.date(2025, 12, 1)
]
print(len(rows), len(pre))
with open("osha_nov.csv", "w", encoding="latin-1", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(pre)
