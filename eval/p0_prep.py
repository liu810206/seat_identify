#!/usr/bin/env python3
"""P0: session inventory + digitizer audit.

Builds eval/sessions_meta.csv from data/manifest.json, locates the raw
per-event logs under data/{0,1}, and parses each log
for the native digitizer range (max ABS_MT_POSITION_X/Y), clusters sessions
into screens, and writes eval/digitizer_audit.json.
"""
import csv
import json
import os
import re
import sys
from collections import defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(BASE, "data", "manifest.json")
OUT_DIR = os.path.join(BASE, "eval")
LOG_DIRS = [
    os.path.join(BASE, "data", "0"),
    os.path.join(BASE, "data", "1"),
]
LINE_RE = re.compile(r"^\[\s*([0-9.]+)\]\s+(\w+)\s+(\S+)\s+(\S+)")
POS_CODES = {"ABS_MT_POSITION_X", "ABS_X"}
POS_CODES_Y = {"ABS_MT_POSITION_Y", "ABS_Y"}


def find_log(stem: str):
    for d in LOG_DIRS:
        p = os.path.join(d, stem)
        if os.path.isfile(p):
            return p
    p = os.path.join(BASE, stem)
    if os.path.isfile(p):
        return p
    return None


def parse_log(path: str):
    max_x = max_y = 0
    n_events = 0
    t0 = t1 = None
    with open(path, "r", errors="ignore") as f:
        for line in f:
            m = LINE_RE.match(line)
            if not m:
                continue
            ts, etype, code, val = m.groups()
            n_events += 1
            if t0 is None:
                t0 = float(ts)
            t1 = float(ts)
            if etype != "EV_ABS":
                continue
            try:
                v = int(val, 16)
            except ValueError:
                continue
            if code in POS_CODES and v > max_x:
                max_x = v
            elif code in POS_CODES_Y and v > max_y:
                max_y = v
    return max_x, max_y, n_events, t0, t1


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest = json.load(open(MANIFEST))
    # merge per-window-size entries by session
    sessions = {}
    for win_key, items in manifest.items():
        tag = f"win{int(float(win_key))}"
        for it in items:
            uid, lab = it["user_id"], it["label"]
            s = sessions.setdefault((uid, lab), {"user_id": uid, "label": lab,
                                                 "windows": {}, "paths": set()})
            s["windows"][tag] = s["windows"].get(tag, 0) + it.get("windows", 0)
            rel = it.get("path", "")
            if rel:
                s["paths"].add(os.path.join(BASE, rel))

    date_re = re.compile(r"(?:^|_)(\d{4})(?:$|_)")
    rows = []
    for (uid, lab), s in sessions.items():
        dm = date_re.search(uid)
        log = find_log(uid)
        if log:
            mx, my, nev, t0, t1 = parse_log(log)
        else:
            mx = my = nev = 0
            t0 = t1 = None
        rows.append({
            "user_id": uid, "label": lab,
            "date": dm.group(1) if dm else "",
            "log_path": os.path.relpath(log, BASE) if log else "",
            "max_abs_x": mx, "max_abs_y": my, "n_events": nev,
            "t_start": t0, "t_end": t1,
            **{k: v for k, v in sorted(s["windows"].items())},
        })

    # Format assignment: new-format logs use native pixel coords of the
    # ELECROW 1280x800 panel (MMDD_-prefix filenames); old-format logs use the
    # HMTech 14-bit digitizer (HID 27c0:0818, 76 units/mm). Validate with ranges.
    # format is determined by the digitizer range in the raw log: the
    # ELECROW panel reports 1280x800 pixels, the HMTech panel a 14-bit grid.
    for r in rows:
        mx = int(r["max_abs_x"]) if r["max_abs_x"] else 0
        r["format"] = "new_elecrow" if 0 < mx <= 2600 else "old_hmtech"
        r["native_max_x"] = 1279 if r["format"] == "new_elecrow" else 16383
        r["format_range_ok"] = bool(mx)
    clusters = defaultdict(list)
    for r in rows:
        if r["max_abs_x"] and r["max_abs_y"]:
            clusters[(r["max_abs_x"], r["max_abs_y"], r["format"])].append(r["user_id"])
    order = sorted(clusters, key=lambda k: -len(clusters[k]))

    wintags = sorted({k for r in rows for k in r if k.startswith("win")})
    fields = ["user_id", "label", "date", "format", "format_range_ok",
              "native_max_x", "log_path", "max_abs_x", "max_abs_y", "n_events",
              "t_start", "t_end"] + wintags
    meta_csv = os.path.join(OUT_DIR, "sessions_meta.csv")
    with open(meta_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    audit = {
        "n_sessions": len(rows),
        "n_rows_by_label": {0: sum(1 for r in rows if r["label"] == 0),
                            1: sum(1 for r in rows if r["label"] == 1)},
        "n_with_logs": sum(1 for r in rows if r["log_path"]),
        "log_dirs": [os.path.relpath(d, BASE) for d in LOG_DIRS],
        "format_counts": {
            "old_hmtech": sum(1 for r in rows if r["format"] == "old_hmtech"),
            "new_elecrow": sum(1 for r in rows if r["format"] == "new_elecrow"),
            "range_mismatches": [r["user_id"] for r in rows if not r["format_range_ok"]],
        },
        "windows_by_format_win1": {
            "old_hmtech": sum(r.get("win1", 0) or 0 for r in rows if r["format"] == "old_hmtech"),
            "new_elecrow": sum(r.get("win1", 0) or 0 for r in rows if r["format"] == "new_elecrow"),
        },
        "clusters": [
            {"format": k[2], "max_abs_x": k[0], "max_abs_y": k[1],
             "n_sessions": len(clusters[k]),
             "mm_x_if_76_per_mm": round(k[0] / 76.0, 1),
             "dates": sorted({("".join(date_re.findall(u)) or "none") for u in clusters[k]})[:20],
             "sessions_sample": clusters[k][:8]}
            for k in order[:6]],
        "no_log_sessions": [r["user_id"] for r in rows if not r["log_path"]][:80],
    }
    with open(os.path.join(OUT_DIR, "digitizer_audit.json"), "w") as f:
        json.dump(audit, f, indent=1)

    print(f"sessions: {len(rows)} (driver={audit['n_rows_by_label'][0]}, passenger={audit['n_rows_by_label'][1]})")
    print(f"with raw logs: {audit['n_with_logs']} / {len(rows)}")
    fc = audit["format_counts"]
    print(f"old_hmtech={fc['old_hmtech']}  new_elecrow={fc['new_elecrow']}")
    print(f"range_mismatches: {fc['range_mismatches']}")
    print("win1 windows by format:", audit["windows_by_format_win1"])
    print("top range clusters:")
    for c in audit["clusters"]:
        print(f"  {c['format']}: maxX={c['max_abs_x']} maxY={c['max_abs_y']} n={c['n_sessions']} "
              f"(~{c['mm_x_if_76_per_mm']}mm@76u/mm) dates={c['dates']}")
    print(f"no-log sessions: {len(audit['no_log_sessions'])} e.g. {audit['no_log_sessions'][:5]}")
    print(f"wrote {meta_csv}")


if __name__ == "__main__":
    sys.exit(main())
