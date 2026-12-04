# Driver--Passenger Identification on Shared IVI Touchscreens

Anonymous artifact for paper review. This repository contains the anonymized
dataset, the feature-extraction and modeling code, the evaluation scripts, and
the expected outputs used in the paper.

## What is included

```
config/                     model configurations and anonymized metadata
data/0, data/1/             raw kernel event logs + 1--20 s feature CSVs
src/                        feature extraction, training, profiling, plotting
eval/                       table/figure scripts for the paper
deployment/                 Raspberry Pi 5 / AOSP 16 benchmark and ONNX/TFLite models
results/unified_pipeline_results*.csv   search outputs used by the paper
results/expected/           expected table outputs (from the paper run)
results/profiling/          latency/disk/memory measurements
results/figures/            paper figures
scripts/                    reproduction helpers
```

`data/0/` contains driver sessions and `data/1/` passenger sessions. Each
session contributes a raw event log (`S000`, ...) and one CSV per window size
(`S000_win1.0.csv`, ..., `S000_win20.0.csv`). Session ids are anonymized; the
mapping to participant ids and screens is in `config/sessions.csv`.

## Dataset at a glance

* 128 recorded sessions: 64 driver / 64 passenger.
* 27 participants, counted as (participant, collection date) groups.
* 10,435 sliding windows at a 1 s window size.
* Two touchscreens: HMTech (14-bit digitizer) and ELECROW (1280x800), 64
  sessions each.
* Handedness: 16 right-handed / 11 left-handed participants
  (`config/participants.csv`).

No names, dates, device identifiers, or contact information are included.
See `DATA.md` for the collection protocol, IRB approval, and anonymization.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

make tables     # rebuild tables/statistics from the included window CSVs
make figures    # rebuild the paper figures
make check      # compare regenerated tables with results/expected
```

The feature CSVs are already included, so `make tables` does not parse the raw
logs. Expected runtime on a CPU-only machine: about 15--30 minutes for
`make tables`, under 2 minutes for `make figures`. The raw-log feature
extraction path is optional:

```bash
make windows    # regenerate all 1--20 s CSVs from the raw logs (slow)
```

## Reproducing each item

| Paper item | Script | Output |
|---|---|---|
| Table: baseline ladder | `eval/a_ladder.py` | `eval/table_ladder.csv` |
| Table: main comparison | `eval/main_table2.py` | `eval/table_main_papercfg.csv` |
| Table: per-touchscreen | `eval/he_extra2.py` | `eval/he_confusion_papercfg.csv` |
| Table: handedness | `src/profile_handedness.py` | `results/handedness_profile.csv` |
| TTI statistics | `eval/b_tti.py` | `eval/tti_summary.json`, `eval/tti_sessions.csv` |
| Error anatomy | `eval/a_anatomy.py` | `eval/anatomy_stats.json`, `eval/anatomy_windows.csv` |
| PR curve | `eval/prc_redraw.py` | `eval/prc_ap_summary.csv`, `eval/figs/prc_combined.pdf` |
| Seed stability | `eval/seeds.py` | `eval/seed_stability.csv` |
| Fig: baseline overlap, TTI | `eval/make_figs.py` | `eval/figs/baseline_overlap.pdf`, `eval/figs/tti_curves.pdf` |
| Fig: ISI examples | `eval/make_isi_fig.py` | `eval/figs/driver_passenger_taps.pdf` |
| Fig: touch heatmap | `src/plot_touch_positions.py` | `eval/figs/touch_positions_xy_both_norm.pdf` |
| Fig: button schematic | `eval/make_schematic.py` | `eval/figs/driver_passenger_button.pdf` |
| Fig: raw event stream | `eval/make_tap_fig.py` | `eval/figs/tap_raw_data.pdf` |
| Feature correlations / ranking | `src/feature_target_correlation.py`, `src/correlation.py`, `src/feature_ranking_consensus.py` | `results/figures/` |

The hyperparameter search itself (`src/unified_pipeline.py`) is included but
not run by default; the search outputs used for the paper are in
`results/unified_pipeline_results*.csv`.

### Handy commands

```bash
# rebuild one table
python eval/a_ladder.py
python eval/main_table2.py

# rebuild one figure
python eval/make_figs.py
python src/plot_touch_positions.py --base_dir data --point-type mean \
    --data-format both --normalize --style heatmap --heatmap-layout merged \
    --output eval/figs/touch_positions_xy

# handedness table (uses the generic search output)
python src/profile_handedness.py \
    --results-csv results/unified_pipeline_results.csv \
    --base-dir data --output results/handedness_profile
```

## Reproducibility notes

* The train/test split is session-disjoint, 80/20, seed 84; session ids were
  assigned in the original lexicographic order so the split is unchanged.
* Classical models are deterministic given the pinned versions. TensorFlow
  (CNN/Transformer) and multi-threaded BLAS (MLP) can vary slightly between
  runs. `make check` uses conservative tolerances and prints per-item
  differences; see `scripts/check_results.py`.
* Latency, disk, and memory are host-dependent. `results/profiling/` contains
  the development-machine and Raspberry Pi 5 measurements; on-device numbers
  come from `deployment/` (ONNX/TFLite, AOSP 16, arm64-v8a, single thread).
* The development timings in the paper were collected on the authors'
  machine; absolute values will differ on other hardware.

## Hardware and software

Python 3.12, NumPy/Pandas/scikit-learn/XGBoost/TensorFlow (CPU), Matplotlib.
On-device benchmark: Raspberry Pi 5 running AOSP 16, arm64-v8a, one CPU thread,
ONNX Runtime / TensorFlow Lite. See `deployment/RP5_BENCHMARK_README.md`.

## License

Code: MIT (`LICENSE`). Anonymized data: CC BY 4.0 (`LICENSE-DATA`).

## Uploading

The repository has about 2,800 small files, so push it with `git` rather than
the GitHub web uploader:

```bash
git init
git add .
git commit -m "Anonymous artifact for review"
git branch -M main
git remote add origin <your-repository-url>
git push -u origin main
```
