# Archive

Legacy scripts kept for reference. These are **not part of the active pipeline**.

| File | Superseded by |
|---|---|
| `train.py` | `train_optic_lobe_cv.py` |
| `train_kfold.py` | `train_optic_lobe_cv.py` |
| `train_kfold_pos.py` | `train_optic_lobe_cv.py` (pos_only model) |
| `train_quick_test.py` | `scripts/run_neuprint_synapse_cv_test.sh` |
| `train_quick_baseline.py` | `train_optic_lobe_cv.py --model shape_only` |
| `dataset.py` | `dataset_optic_lobe.py` |
| `dataset_pos.py` | `dataset_optic_lobe.py` |
| `evaluate.py` | built into `train_optic_lobe_cv.py` |
| `warmup.py` | voxel caching built into `dataset_optic_lobe.py` |
| `profile_train.py` | one-off profiling utility |
| `extract_swc.py` | one-off data extraction utility |
| `clean_data.py` | one-off data cleaning utility |
| `compute_pos_stats.py` | stats now computed in `setup/compute_synapse_positions.py` |
| `upload_hf_by_type.py` | HuggingFace upload utility |
| `plot_kfold.py` | `analysis/plot_cv_from_log.py` |
| `plot_training.py` | `analysis/plot_cv_from_log.py` |
| `run_kfold_pos.sh` | `scripts/run_neuprint_synapse_cv.sh` |
| `run_neuprint_synapse_train.sh` | `scripts/run_neuprint_synapse_cv.sh` |
| `run_optic_lobe_train.sh` | `scripts/run_neuprint_synapse_cv.sh` |
| `run_pipeline.sh` | `scripts/run_neuprint_synapse_cv.sh` |
| `run_quick_*.sh` | `scripts/run_neuprint_synapse_cv_test.sh` |
