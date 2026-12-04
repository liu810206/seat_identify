# Dataset documentation

## Collection

* 128 sessions from 27 participants (participant identified by name + date during
  collection), 64 driver and 64 passenger sessions.
* Two center-stack touchscreens in left-hand-drive vehicles: an HMTech 10"
  panel with a 14-bit digitizer and an ELECROW 10.1" 1280x800 panel.
* Raw data are Linux input-subsystem event traces captured with `getevent`
  over ADB. Each line is one kernel event (`EV_ABS`, `EV_KEY`, `EV_MSC`,
  `EV_SYN`) with a timestamp; no application content, screenshots, audio, or
  video are stored.
* Five standardized tasks were performed by each participant in each role.

The study was reviewed and approved by the Institutional Review Board
(IRB2026-0674). Participation was voluntary and informed consent was obtained
before data collection.

## Anonymization

For this artifact, participant names and collection dates were replaced by
participant ids `P01`--`P27` and session ids `S000`--`S127`. Dates and names are
not included anywhere in the repository. The only participant-level attribute
released is handedness (`config/participants.csv`), which is used by the
handedness analysis in the paper. Session ids were assigned in the original
lexicographic order solely to preserve the published train/test split.

Screen type is retained (`config/sessions.csv`) because it is reported in the
paper and is not identifying.

## File formats

### Raw logs (`data/{0,1}/S###`)

Plain-text `getevent` traces. Example:

```
[     793.898180] EV_ABS       ABS_MT_TRACKING_ID   000000e6
[     793.898180] EV_ABS       ABS_MT_POSITION_X    000003b0
[     793.898180] EV_ABS       ABS_MT_POSITION_Y    000001bb
[     793.898180] EV_KEY       BTN_TOUCH            DOWN
[     793.898180] EV_SYN       SYN_REPORT           00000000
```

`data/0/` = driver sessions, `data/1/` = passenger sessions.

### Window features (`data/{0,1}/S###_winW.0.csv`)

One row per sliding window of `W` seconds (stride `W/2`). Columns:

`user_id, label, start_x_mm, start_y_mm, end_x_mm, end_y_mm, mean_x_mm,
mean_y_mm, x_displacement_mm, y_displacement_mm, max_deviation_mm,
e2e_intercept_mm, avg_vel_mm_s, std_vel_mm_s, max_accel_mm_s2, curvature,
max_vel_mm_s, angle_deg, efficiency, duty_cycle, latency_volatility,
tap_regularity, burstiness_score, click_duration_s, click_latency_s`

`label` is 0 for driver and 1 for passenger. Positions are stored in the
panel's native units divided by 76 for both screens; the evaluation scripts
recover the native normalized coordinate using `native_max_x` from the session
metadata (16383 for HMTech, 1279 for ELECROW).

`data/manifest.json` lists every window CSV per window size and is regenerated
by `eval/build_manifest.py`.

## Privacy

The released traces contain touch timing and coordinates only. Names, dates,
device serials, and any account or application identifiers are removed. The
repository is intended for research review; redistribution of the data is
allowed under CC BY 4.0 with attribution to the paper.
