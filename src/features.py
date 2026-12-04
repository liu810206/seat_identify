import re
import pandas as pd
import numpy as np
import argparse
import os
from collections import deque

# Hardware Constants for HID 27c0:0818
X_RES_UNIT, Y_RES_UNIT = 76.0, 106.0
WINDOW_SIZE = 10  # Default to 1s for high-frequency identification
queue_len = 20

# Global buffers for behavioral history
latency_history = deque(maxlen=queue_len)
duration_history = deque(maxlen=queue_len)
timestamp_history = deque(maxlen=queue_len)


def extract_window_features(window_df, label, user_id):
    """Calculates enhanced kinematic, cadence, and shape features."""
    x_raw, y_raw = window_df['x'].values, window_df['y'].values
    x_mm, y_mm = x_raw / X_RES_UNIT, y_raw / Y_RES_UNIT
    t = window_df['t'].values

    dt = np.diff(t)
    dt[dt == 0] = 0.001
    dx_mm, dy_mm = np.diff(x_mm), np.diff(y_mm)
    step_dists = np.sqrt(dx_mm**2 + dy_mm**2)

    velocities = step_dists / dt
    accel = np.diff(velocities) / dt[1:] if len(velocities) > 1 else [0]

    total_dist_mm = np.sum(step_dists)
    displacement_mm = np.sqrt((x_mm[-1] - x_mm[0])**2 + (y_mm[-1] - y_mm[0])**2)

    efficiency = displacement_mm / total_dist_mm if total_dist_mm > 0 else 1.0
    angle = np.degrees(np.arctan2(y_mm[-1] - y_mm[0], x_mm[-1] - x_mm[0]))
    curvature = total_dist_mm / displacement_mm if displacement_mm > 0 else 1.0

    start_x_mm, start_y_mm = x_mm[0], y_mm[0]
    end_x_mm, end_y_mm = x_mm[-1], y_mm[-1]
    mean_x_mm, mean_y_mm = np.mean(x_mm), np.mean(y_mm)

    # --- NEW: X/Y Displacement per window ---
    x_displacement_mm = end_x_mm - start_x_mm
    y_displacement_mm = end_y_mm - start_y_mm

    # --- NEW: Largest deviation from the E2E (start-to-end) line ---
    if len(x_mm) >= 2:
        dx_e2e = end_x_mm - start_x_mm
        dy_e2e = end_y_mm - start_y_mm
        e2e_len = np.sqrt(dx_e2e**2 + dy_e2e**2)
        if e2e_len > 0:
            # Perpendicular distance from each point to the E2E line
            deviations = np.abs(dy_e2e * (start_x_mm - x_mm) - dx_e2e * (start_y_mm - y_mm)) / e2e_len
            max_deviation_mm = np.max(deviations)
        else:
            max_deviation_mm = 0.0
    else:
        max_deviation_mm = 0.0

    # --- NEW: Intercept of the E2E line (y-intercept in mm coordinates) ---
    if len(x_mm) >= 2 and not np.isclose(end_x_mm, start_x_mm):
        slope = (end_y_mm - start_y_mm) / (end_x_mm - start_x_mm)
        e2e_intercept_mm = start_y_mm - slope * start_x_mm
    else:
        # Vertical E2E line: use x-intercept as the intercept value
        e2e_intercept_mm = start_x_mm

    latency = window_df['latency'].iloc[0]
    duration = window_df['click_dur'].iloc[0]
    intervals = list(latency_history)

    if len(intervals) >= 1:
        mean_isi, std_isi = np.mean(intervals), np.std(intervals)
        tap_regularity = std_isi / mean_isi if mean_isi > 0 else 0
        burstiness = (std_isi - mean_isi) / (std_isi + mean_isi) if (std_isi + mean_isi) > 0 else 0
    else:
        tap_regularity, burstiness = 0.5, 0.0

    # Ensure duty cycle doesn't div by zero if timestamps are the same
    time_span = (timestamp_history[-1] - timestamp_history[0]) if len(timestamp_history) > 1 else 0.01
    duty_cycle = sum(duration_history) / time_span if len(duration_history) > 0 else 0.0

    return {
        'user_id': user_id,
        'label': label,
        'start_x_mm': start_x_mm,
        'start_y_mm': start_y_mm,
        'end_x_mm': end_x_mm,
        'end_y_mm': end_y_mm,
        'mean_x_mm': mean_x_mm,
        'mean_y_mm': mean_y_mm,
        'x_displacement_mm': x_displacement_mm,
        'y_displacement_mm': y_displacement_mm,
        'max_deviation_mm': max_deviation_mm,
        'e2e_intercept_mm': e2e_intercept_mm,
        'avg_vel_mm_s': np.mean(velocities),
        'std_vel_mm_s': np.std(velocities),
        'max_accel_mm_s2': np.max(np.abs(accel)) if len(accel) > 0 else 0,
        'curvature': curvature,
        'max_vel_mm_s': np.max(velocities),
        'angle_deg': angle,
        'efficiency': efficiency,
        'duty_cycle': duty_cycle,
        'latency_volatility': std_isi,
        'tap_regularity': tap_regularity,
        'burstiness_score': burstiness,
        'click_duration_s': duration,
        'click_latency_s': latency
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--label", type=int, required=True)
    parser.add_argument("--user_id", type=str, required=True)
    parser.add_argument("--win_size", type=float, default=WINDOW_SIZE)
    parser.add_argument("--stride", type=float, default=None)
    parser.add_argument("--max_strokes", type=int, default=300, help="Stop after N strokes")
    args = parser.parse_args()

    # Default stride to half of window size if not provided
    stride = args.stride if args.stride else (args.win_size / 2)

    raw_points = []
    current_stroke_pts = []
    stroke_count = 0
    last_up_ts, current_start_ts = None, 0.0
    line_re = re.compile(r'\[\s*(?P<ts>[\d.]+)\].*?(?P<code>ABS_MT_POSITION_X|ABS_MT_POSITION_Y|BTN_TOUCH|SYN_REPORT)\s+(?P<val>\w+)')

    with open(args.input, 'r') as f:
        last_x, last_y = None, None
        for line in f:
            match = line_re.search(line)
            if not match:
                continue
            ts, code, val = float(match.group('ts')), match.group('code'), match.group('val')

            if code == "BTN_TOUCH":
                if val in ["DOWN", "00000001"]:
                    current_start_ts = ts
                    latency_history.append(ts - last_up_ts if last_up_ts else 0)
                    timestamp_history.append(ts)
                    current_stroke_pts = []
                elif val in ["UP", "00000000"] and current_start_ts > 0:
                    duration_history.append(ts - current_start_ts)
                    for pt in current_stroke_pts:
                        pt['click_dur'] = ts - current_start_ts
                        pt['latency'] = ts - last_up_ts if last_up_ts else 0
                        raw_points.append(pt)

                    last_up_ts = ts
                    stroke_count += 1

                    if args.max_strokes and stroke_count >= args.max_strokes:
                        break

            elif code == "ABS_MT_POSITION_X":
                last_x = int(val, 16)
            elif code == "ABS_MT_POSITION_Y":
                last_y = int(val, 16)
            elif code == "SYN_REPORT" and current_start_ts > 0:
                if last_x is not None and last_y is not None:
                    current_stroke_pts.append({'t': ts, 'x': last_x, 'y': last_y})

    full_df = pd.DataFrame(raw_points)
    windowed_features = []

    if not full_df.empty:
        # --- FIX: Ensure we start exactly at the first touch ---
        curr = full_df['t'].min()
        max_t = full_df['t'].max()

        # --- FIX: Continue as long as there is still data to process ---
        # Even if total time < win_size, we run at least once
        while curr < max_t:
            win = full_df[(full_df['t'] >= curr) & (full_df['t'] < curr + args.win_size)]

            # Require at least 5 raw points to calculate stable kinematics
            if len(win) >= 5:
                windowed_features.append(extract_window_features(win, args.label, args.user_id))

            # If we've reached the end, stop; otherwise increment
            if curr + stride >= max_t:
                break
            curr += stride

        # Final Summary for your log
        print("\n" + "=" * 40)
        print(f"📊 DATA SUMMARY (FIRST {stroke_count} STROKES)")
        print("-" * 40)
        print(f"Strokes Processed:      {stroke_count}")
        print(f"Windows Extracted:      {len(windowed_features)}")
        print(f"Interaction Span:       {max_t - full_df['t'].min():.2f} s")
        print("=" * 40 + "\n")
    else:
        print(f"⚠️ No data collected. First stroke not found.")

    pd.DataFrame(windowed_features).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
