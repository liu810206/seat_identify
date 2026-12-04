#!/usr/bin/env python3
"""Regenerate all 1--20 s feature CSVs from the raw event logs (optional)."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES = os.path.join(ROOT, "src", "features.py")

def main():
    jobs = []
    for label in ("0", "1"):
        folder = os.path.join(ROOT, "data", label)
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if not os.path.isfile(path) or name.endswith(".csv"):
                continue
            for w in range(1, 21):
                out = os.path.join(folder, f"{name}_win{w}.0.csv")
                if not os.path.exists(out):
                    jobs.append((path, out, label, name, w))
    print(f"{len(jobs)} window files to generate")
    for i, (src, out, label, uid, w) in enumerate(jobs, 1):
        subprocess.run([sys.executable, FEATURES, src, out,
                        "--label", label, "--user_id", uid,
                        "--win_size", str(float(w))], check=True)
        if i % 50 == 0:
            print(f"  {i}/{len(jobs)}", flush=True)
    print("done; now run: python eval/build_manifest.py && python eval/p0_prep.py")

if __name__ == "__main__":
    main()
