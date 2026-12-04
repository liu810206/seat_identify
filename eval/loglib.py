#!/usr/bin/env python3
"""Shared raw input-event log parser (getevent-style).

Lines look like:  [ 223.019827] EV_ABS  ABS_MT_POSITION_X  000003cf
Extracts event streams and segments them into touch strokes delimited by
BTN_TOUCH DOWN/UP, handling multi-touch via ABS_MT_TRACKING_ID.
"""
import re
import numpy as np

LINE_RE = re.compile(r"^\[\s*([0-9.]+)\]\s+(\w+)\s+(\S+)\s+(\S+)")
NATIVE_RANGE = {"old_hmtech": 16383.0, "new_elecrow": 1279.0}
NATIVE_RANGE_Y = {"old_hmtech": 9406.0, "new_elecrow": 799.0}


def parse_events(path):
    """Return list of (t, code, value_int_or_None) for all well-formed lines."""
    events = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            m = LINE_RE.match(line)
            if not m:
                continue
            t, _etype, code, val = m.groups()
            try:
                v = int(val, 16)
            except ValueError:
                v = val
            events.append((float(t), code, v))
    return events


def extract_strokes(events):
    """Segment into strokes.

    A stroke = BTN_TOUCH DOWN ... BTN_TOUCH UP. Samples within a stroke are
    (t, x_raw, y_raw) from ABS_MT/ABS position events. With multiple slots
    (tracking ids), each active id's last-known position is stored; we return
    the dominant id's samples per stroke (the one with most points).
    Returns list of dict(t0, t1, points=[(t,x,y)], n_ids).
    """
    strokes = []
    down = False
    cur = {}          # tracking_id -> list of points
    active = {}       # tracking_id -> (x, y)
    last_t = None
    cur_tid = 0
    for t, code, v in events:
        last_t = t
        if code == "ABS_MT_TRACKING_ID":
            cur_tid = v
            continue
        if code == "BTN_TOUCH":
            if v == "DOWN":
                down = True
                cur = {}
                active = {}
            elif down:  # UP
                best_tid = max(cur, key=lambda k: len(cur[k]), default=None)
                pts = cur.get(best_tid, [])
                if pts:
                    strokes.append({"t0": pts[0][0], "t1": pts[-1][0],
                                    "points": pts,
                                    "n_ids": len(cur)})
                down = False
                cur = {}
                active = {}
            continue
        if not down:
            continue
        if code == "ABS_MT_POSITION_X":
            active[cur_tid] = (v, active.get(cur_tid, (v, 0))[1])
        elif code == "ABS_MT_POSITION_Y":
            prev = active.get(cur_tid, (0, 0))
            active[cur_tid] = (prev[0], v)
        elif code == "SYN_REPORT":
            for tid, (x, y) in active.items():
                cur.setdefault(tid, []).append((t, x, y))
    return strokes


def normalize_point(fmt, x, y):
    n = NATIVE_RANGE[fmt]
    ny = NATIVE_RANGE_Y[fmt]
    return x / n, y / ny
