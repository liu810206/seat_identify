PYTHON ?= python3

.PHONY: all prepare stats tables figures correlations check windows sweep clean

all: tables figures check

prepare:
	$(PYTHON) eval/build_manifest.py
	$(PYTHON) eval/p0_prep.py

stats: prepare
	$(PYTHON) eval/b_tti.py
	$(PYTHON) eval/a_anatomy.py

tables: stats
	$(PYTHON) eval/a_ladder.py
	$(PYTHON) eval/main_table2.py
	$(PYTHON) eval/he_extra2.py
	$(PYTHON) src/profile_handedness.py \
		--results-csv results/unified_pipeline_results.csv \
		--base-dir data --output results/handedness_profile
	$(PYTHON) eval/prc_redraw.py
	$(PYTHON) eval/seeds.py

figures: stats
	$(PYTHON) eval/make_figs.py
	$(PYTHON) eval/make_isi_fig.py
	$(PYTHON) eval/make_tap_fig.py
	$(PYTHON) eval/make_button_fig.py
	$(PYTHON) eval/make_schematic.py
	$(PYTHON) src/plot_touch_positions.py --base_dir data \
		--point-type mean --data-format both --normalize --style heatmap \
		--heatmap-layout merged --output eval/figs/touch_positions_xy

correlations:
	$(PYTHON) src/feature_target_correlation.py --raw-dir data \
		--master results/master_training_data.csv \
		--output results/figures/feature_target_correlation
	$(PYTHON) src/correlation.py --master results/master_training_data.csv \
		--output results/figures/feature_correlation_v2
	$(PYTHON) src/feature_ranking_consensus.py \
		--csv results/unified_pipeline_results_20s.csv \
		--output results/figures/feature_ranking_consensus

check:
	$(PYTHON) scripts/check_dataset.py
	$(PYTHON) scripts/check_results.py

windows:
	$(PYTHON) scripts/make_windows.py

sweep:
	$(PYTHON) src/unified_pipeline.py --base_dir data --staged \
		--window_sizes 1.0,2.0,5.0,10.0,20.0 \
		--output results/unified_pipeline_results_rerun.csv

clean:
	rm -rf eval/figs eval/table_*.csv eval/he_confusion_*.csv \
		eval/anatomy_windows.csv eval/anatomy_stats.json eval/tti_*.json \
		eval/tti_sessions.csv eval/seed_stability*.csv eval/prc_ap_summary.csv \
		eval/button_cluster_stats.csv eval/digitizer_audit.json \
		results/handedness_profile.csv results/handedness_profile.png \
		results/handedness_profile.pdf results/master_training_data.csv
