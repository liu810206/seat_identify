# Paper item -> script -> output

Run from the repository root with the virtual environment activated.

| Paper item | Command | Output |
|---|---|---|
| Baseline ladder table | `python eval/a_ladder.py` | `eval/table_ladder.csv` |
| Main comparison table | `python eval/main_table2.py` | `eval/table_main_papercfg.csv` |
| Per-touchscreen table | `python eval/he_extra2.py` | `eval/he_confusion_papercfg.csv` |
| Handedness table | `python src/profile_handedness.py --results-csv results/unified_pipeline_results.csv --base-dir data --output results/handedness_profile` | `results/handedness_profile.csv` |
| Time-to-identify statistics | `python eval/b_tti.py` | `eval/tti_summary.json`, `eval/tti_sessions.csv` |
| Error anatomy | `python eval/a_anatomy.py` | `eval/anatomy_stats.json`, `eval/anatomy_windows.csv` |
| Precision-recall figure | `python eval/prc_redraw.py` | `eval/figs/prc_combined.pdf`, `eval/prc_ap_summary.csv` |
| Seed stability | `python eval/seeds.py` | `eval/seed_stability.csv` |
| Baseline overlap + TTI figures | `python eval/make_figs.py` | `eval/figs/baseline_overlap.pdf`, `eval/figs/tti_curves.pdf` |
| ISI figure | `python eval/make_isi_fig.py` | `eval/figs/driver_passenger_taps.pdf` |
| Touch-position heatmap | `python src/plot_touch_positions.py --base_dir data --point-type mean --data-format both --normalize --style heatmap --heatmap-layout merged --output eval/figs/touch_positions_xy` | `eval/figs/touch_positions_xy_both_norm.pdf` |
| Button schematic | `python eval/make_schematic.py` | `eval/figs/driver_passenger_button.pdf` |
| Raw event stream | `python eval/make_tap_fig.py` | `eval/figs/tap_raw_data.pdf` |
| Feature-target correlation | `make correlations` | `results/figures/feature_target_correlation.*` |
| Inter-feature correlation | `make correlations` | `results/figures/feature_correlation_v2.*` |
| Feature ranking | `make correlations` | `results/figures/feature_ranking_consensus.*` |

Expected outputs from the paper run are stored in `results/expected/` and
`results/figures/`. `python scripts/check_results.py` compares a fresh run
against them.
