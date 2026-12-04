#!/usr/bin/env python3
"""Build data/manifest.json from the anonymized window CSVs."""
import collections
import glob
import json
import os
import re

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAT = re.compile(r"^(.*)_win([0-9]+(?:\.[0-9]+)?)\.csv$")

def main():
    man = collections.defaultdict(list)
    for label in ("0", "1"):
        for path in sorted(glob.glob(os.path.join(BASE, "data", label, "*_win*.csv"))):
            m = PAT.match(os.path.basename(path))
            if not m:
                continue
            stem, win = m.group(1), m.group(2)
            with open(path) as f:
                rows = sum(1 for _ in f) - 1
            man[f"{float(win):.1f}"].append({
                "path": os.path.relpath(path, BASE),
                "label": int(label),
                "user_id": stem,
                "windows": max(0, rows),
            })
    out = {k: man[k] for k in sorted(man, key=float)}
    dst = os.path.join(BASE, "data", "manifest.json")
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {dst}: {len(out)} window sizes, "
          f"{len(out['1.0'])} sessions, {sum(e['windows'] for e in out['1.0'])} win-1 rows")

if __name__ == "__main__":
    main()
