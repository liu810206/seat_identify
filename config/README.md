# Configuration and anonymized metadata

* `participants.csv` -- `participant_id,handedness` for the 27 participants
  (16 right-handed, 11 left-handed).
* `sessions.csv` -- `session_id,participant_id,role,label,screen` for all 128
  sessions.
* `figure_sessions.json` -- the anonymized sessions used by the ISI and raw
  event figures.
* `best_per_model_configs_5sec.json` -- selected hyperparameters/features for
  the constrained-window regime.
* `best_per_model_configs_20s.json` -- selected configurations for the
  extended-window regime.

Session ids were assigned in the original lexicographic order so that the
published 80/20 train/test split is preserved exactly.
