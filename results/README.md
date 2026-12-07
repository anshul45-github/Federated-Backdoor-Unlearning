# Experiment runs

| Experiment | Config or runner | Saved outputs |
|---|---|---|
| Phase 1 IID and non-IID baselines | [IID](../configs/v2_iid.yaml), [non-IID](../configs/v2_noniid.yaml) | [Baseline runs and figures](phase1/), [summary](phase1/phase1_summary.csv) |
| Phase 2 unlearning and retraining | [Baseline protocol](../docs/baseline/EXPERIMENT_PROTOCOL.md) | [IID table](phase2/phase2_iid.csv), [non-IID table](phase2/phase2_noniid.csv), [FedEraser registry](phase2/federaser/RUN_REGISTRY.md), [corrected evaluation](phase2/phase2_evaluation_corrected.json), and [superseded evaluation](phase2/phase2_evaluation_superseded.json) |
| Smoke test | [Smoke config](../configs/v2_smoke.yaml) | [Smoke outputs](smoke/) |
| 4x4 checkerboard IID and non-IID | [IID](../configs/v3_checkerboard4_iid.yaml), [non-IID](../configs/v3_checkerboard4_noniid.yaml) | [Timestamped runs](checkerboard/). The IID rerun and non-IID run have local trajectories. |
| Extreme label skew | [Stress config](../configs/v4_checkerboard4_extreme_noniid.yaml) | [Timestamped runs](label_skew/). The completed seed-42 run has a local attack trajectory. |
| TCUG-0, TCUG-1, TCUG-2 continuation | [`run_checkerboard_rollback.py`](../scripts/run_checkerboard_rollback.py) | [TCUG-0 and TCUG-1 GPU runs](tcug_gpu/20261115_120004/), [TCUG-2 GPU runs](tcug_gpu/tcug2_20261115_125159/tcug-2/), [round-25 batch](tcug_round25/20261119/) |
| Training-free TCUG-2 | [`run_training_free_tcug.py`](../scripts/run_training_free_tcug.py) | [IID results](training_free_tcug_2/iid/results.csv), [non-IID results](training_free_tcug_2/noniid/results.csv) |
| Training-free TCUG-2 followed by three clean rounds | [`run_training_free_tcug_followup.py`](../scripts/run_training_free_tcug_followup.py) | [IID comparison](tcug_followup_gpu/20261115_144254/iid/comparison.csv), [non-IID comparison](tcug_followup_gpu/20261115_144254/noniid/comparison.csv) |
| Direction-preserving TCUG | [`run_direction_preserving_tcug.py`](../scripts/run_direction_preserving_tcug.py) | [IID sweep](direction_preserving_tcug/iid/comparison.csv), [non-IID sweep](direction_preserving_tcug/noniid/comparison.csv) |
| Onset-free correction and diagnostics | [Onset-free runners](../scripts/onsetfree/) | [Measured report](onsetfree/REPORT.md), [summary metrics](onsetfree/summary_metrics.json), [plots](onsetfree/plots/) |
| CBSH and matched random five-client healing | [`run_training_free_tcug_followup.py --cbsh`](../scripts/run_training_free_tcug_followup.py), [matched commands](../scripts/README.md#matched-five-client-healing) | [CBSH IID](cbsh_gpu/20261116_193407/iid/), [CBSH non-IID](cbsh_gpu/20261116_193407/noniid/), [random IID](cbsh_random_gpu/seed42/iid/), [random non-IID](cbsh_random_gpu/seed42/noniid/), [detailed appendix](../docs/PROJECT_EXPERIMENT_APPENDIX.md) |

The [runtime ledger](runtime_ledger.csv) covers multiple phases. Recorded output files retain their original metadata, which can include paths from the original checkout. The [historical checksum manifest](../archive/manifests/historical/sha256_manifest.txt) also retains its original paths.

## Original baseline snapshot notes

These CSVs transcribe the current project result record available for this handoff. They are intended for team reference and plotting. They are not regenerated from experiment source in this initial documentation commit because the original training scripts, saved run folders and raw logs have not yet been imported here.

Before using them as final published numbers, cross-check each row against the canonical files from the experiment working tree and update the artifact manifest. Preserve the current copies as a reference snapshot; if any value changes after verification, add a dated correction note rather than silently overwriting history.

## Files

- phase1_summary.csv — clean vs attacked training.
- phase2_iid.csv — six IID endpoints and their main metrics.
- phase2_noniid.csv — six Non-IID endpoints from one saved partition / seed.
- federaser_corrected_runs.csv — corrected FedEraser Ecal=1/2 run summaries.
- runtime_ledger.csv — timer values and the work each timer includes.

## Metric denominators

- Clean accuracy: all 10,000 clean CIFAR-10 test images.
- ASR/TTR: 9,000 triggered non-Airplane images predicted as Airplane (class 0).
- UTR: 9,000 untriggered non-Airplane images predicted as Airplane (class 0).
- Airplane recall: 1,000 true Airplane images.
- Counterfactual agreement: argmax prediction agreement with M_CF on the named population; not accuracy or proof of erasure.

The two 9,000-image non-Airplane populations are alternate views (with and without trigger), not separate disjoint examples from each other.
