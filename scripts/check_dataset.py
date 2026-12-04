#!/usr/bin/env python3
"""Sanity-check the anonymized dataset invariants reported in the paper."""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    meta = pd.read_csv(os.path.join(ROOT, "eval", "sessions_meta.csv"))
    parts = pd.read_csv(os.path.join(ROOT, "config", "participants.csv"))
    manifest = json.load(open(os.path.join(ROOT, "data", "manifest.json")))
    checks = {
        "sessions == 128": len(meta) == 128,
        "driver sessions == 64": int((meta.label == 0).sum()) == 64,
        "passenger sessions == 64": int((meta.label == 1).sum()) == 64,
        "participants == 27": len(parts) == 27,
        "right-handed == 16": int((parts.handedness == "Right").sum()) == 16,
        "left-handed == 11": int((parts.handedness == "Left").sum()) == 11,
        "win1 rows == 10435": sum(e["windows"] for e in manifest["1.0"]) == 10435,
        "window sizes == 20": len(manifest) == 20,
        "hmtech sessions == 64": int((meta.format == "old_hmtech").sum()) == 64,
        "elecrow sessions == 64": int((meta.format == "new_elecrow").sum()) == 64,
    }
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    return 0 if all(checks.values()) else 1

if __name__ == "__main__":
    sys.exit(main())
