# Experiment commands

Run commands from the project root with the project dependencies installed and the project root on Python's import path. For PowerShell, set `$env:PYTHONPATH = '.'`. For Bash, use `PYTHONPATH=. python …`. The two baseline Bash launchers expect `.venv/bin/python`.

| Method or task | Entry point | Inputs and outputs |
|---|---|---|
| Federated training | `python scripts/run_experiment_v2.py --help` | Takes an experiment config and output directory. Saves checkpoints, metrics and optional trajectories. |
| Checkerboard unlearning | [Commands](../docs/checkerboard/CHECKERBOARD_UNLEARNING.md) | Takes a saved checkerboard run and method. Saves evaluation and model artifacts. |
| Component patching | [Commands](../docs/checkerboard/COMPONENT_PATCHING.md) | Uses a saved run and donor checkpoints. Saves rankings, metrics and reports. |
| TCUG-0, TCUG-1, TCUG-2 continuation | [`run_checkerboard_rollback.py`](run_checkerboard_rollback.py) with `--variant tcug-0`, `--variant tcug-1`, or `--variant tcug-2` | Continues clean FedAvg from a saved global checkpoint. TCUG-1 uses a static mean of clean donor updates. TCUG-2 selects three donors by cosine similarity and records selections in `graft_history.json`. |
| Training-free TCUG-2 | [`run_training_free_tcug.py`](run_training_free_tcug.py) | Edits the attacked endpoint using saved client deltas and clean donors. Writes `results.csv`, evaluation and run configuration. |
| Direction-preserving TCUG | [`run_direction_preserving_tcug.py`](run_direction_preserving_tcug.py) | Sweeps λ over parameter-only repairs. The λ = 0 checkpoint is the starting point for CBSH. |
| Three clean rounds after TCUG | [`run_training_free_tcug_followup.py`](run_training_free_tcug_followup.py) | Uses a repaired checkpoint and the original retained client partitions for rounds 51–53. Omitting `--cbsh` uses all nine retained clients. |
| CBSH | [`run_training_free_tcug_followup.py`](run_training_free_tcug_followup.py) with `--repair_lambda 0 --cbsh` | Uses the original client partitions and holds out validation examples before selecting five clients per round. Saves evaluations, round metrics and `selection_history.json`. [Matched commands](#matched-five-client-healing) |
| Matched random five-client control | Same follow-up runner with `--repair_lambda 0 --cbsh --random_client_seed 42` | Reuses the CBSH validation split and client budget. [Matched commands](#matched-five-client-healing) |
| Onset-free correction study | [Onset-free runners](onsetfree/) | Uses matched white-patch trajectories for L0–L3 repairs and onset diagnostics. [Reproduction commands](../results/onsetfree/REPORT.md#reproduce-inside-the-authorized-remote-folder) |
| Label-skew comparison | `python scripts/run_label_skew_stress.py --plan` | Prints the commands. A full run saves outputs under `results/label_skew/`. |
| Phase 1 baselines and Phase 2 unlearning | [Baseline scripts](baseline/) and [developer guide](../docs/guides/developer_guide.md) | Uses configs, local CIFAR data, and, for some methods, saved trajectories and exact partitions. Writes to the Phase 1 or Phase 2 results directories. |
| Evaluate saved models | [Evaluation scripts](evaluation/) | Uses saved checkpoints and local CIFAR data. Writes metric JSON to saved run folders. `eval_iid_clean.py` loads the IID clean checkpoint. |
| Tables and figures | [Reporting scripts](reporting/) | Reads saved metrics, checkpoints, or data depending on the script. Several scripts overwrite existing CSV, Markdown or PNG outputs. |
| Verification | [Verification scripts](verification/) | Checks inputs, saved runs, or checkpoint metadata. Some checks require local partition or trajectory files. |
| Local CIFAR-100 loader check | `python scripts/data/check_cifar100.py` | Reads the locally extracted CIFAR-100 dataset. |
| Data and proxy utilities | [Data scripts](data/) | `rewrite_cifar100_train_pickle.py` rewrites the local training pickle in place. `make_meta.py` writes dataset metadata. The proxy utilities can write proxy indices and figures. |

The [run index](../results/README.md) records saved outputs and local trajectory locations. The archive includes the earlier Stage 5–7 scripts, [Phase 2 FedEraser variants](../archive/scripts/phase2_federaser/) and [Phase 2 audits and repairs](../archive/scripts/phase2_audits/). Some historical commands depend on old inputs or write to saved outputs. The archived `final_cleanup.py` also contains its original malformed checksum output path.

## Matched five-client healing

The runner needs the original attacked run's `config.json`, `final_model.pt`, and `client_partition_indices.json` (or the legacy `client_partitions.pt`), plus the matching `run_config.json` and `lambda_0.pt` from [direction-preserving TCUG](run_direction_preserving_tcug.py). The index lists reconstruct client subsets using local CIFAR-10. Run these commands from the repository root to reproduce the IID comparison on CUDA.

```text
python -m scripts.run_training_free_tcug_followup --source_run results/checkerboard/iid_20261024_015516_rerun_001 --repair_dir results/direction_preserving_tcug/iid --output_dir results/cbsh_reproduction/iid --repair_lambda 0 --cbsh --cbsh_clients_per_round 5 --cbsh_validation_per_class 100 --cbsh_validation_seed 2026 --require_cuda
python -m scripts.run_training_free_tcug_followup --source_run results/checkerboard/iid_20261024_015516_rerun_001 --repair_dir results/direction_preserving_tcug/iid --output_dir results/cbsh_random_reproduction/iid --repair_lambda 0 --cbsh --cbsh_clients_per_round 5 --cbsh_validation_per_class 100 --cbsh_validation_seed 2026 --random_client_seed 42 --require_cuda
```

For non-IID, use `results/checkerboard/noniid_20261024_150813_189` as the source run and `results/direction_preserving_tcug/noniid` as the repair directory. End both output paths in `noniid`. The random arm uses `--cbsh` to construct the same validation and healing partitions. `--random_client_seed 42` changes the client selection rule. [Runner](run_training_free_tcug_followup.py) · [Saved CBSH runs](../results/cbsh_gpu/20261116_193407/) · [Saved random runs](../results/cbsh_random_gpu/seed42/) · [Detailed appendix](../docs/PROJECT_EXPERIMENT_APPENDIX.md)
