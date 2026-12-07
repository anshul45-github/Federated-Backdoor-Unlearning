# Federated Backdoor Unlearning

**Removing a backdooring client's influence from a federated model while keeping its clean accuracy.** Course project (Information Security & Privacy) · CIFAR-10 · PyTorch

[Research report (PDF)](docs/report/Federated_Backdoor_Unlearning_Report.pdf) · [Research report (Word)](docs/report/Federated_Backdoor_Unlearning_Report.docx) · [Slides (PDF)](docs/report/Final_Presentation.pdf) · [Slides (Canva)](https://canva.link/j120255q21wwyis) · [Experiment review](docs/PROJECT_EXPERIMENT_REVIEW.md) · [Detailed appendix](docs/PROJECT_EXPERIMENT_APPENDIX.md)

## Overview

In federated learning, one compromised client (Client 0, "C0", in our experiments) can plant a backdoor in the shared model. This project asks whether that client's influence can be removed after the fact, without retraining from scratch and without losing clean accuracy.

We benchmark three baselines (historical-update subtraction, subtraction plus knowledge distillation, and FedEraser) under IID, Dirichlet non-IID (α = 0.5) and extreme label-skew (α = 0.01) partitions, and study two methods developed in this project:

- **Temporal Clean Update Grafting (TCUG)** removes C0's attack-era contribution and, in its grafting variants, substitutes updates built from C0's own clean rounds before the attack. It runs either as a continuation from the clean round-29 checkpoint (TCUG-0, TCUG-1, TCUG-2) or as a training-free edit of the attacked round-50 model. [Results](#4-temporal-clean-update-grafting-tcug)
- **Class-balanced selective healing (CBSH)** repairs a subtracted model with five clients per round instead of nine, picked by how many examples of the currently misclassified classes they hold. In our single-seed comparison it saved 12 of 27 client-rounds but did not beat a matched random five-client control on clean accuracy in either partition. [Results](#5-class-balanced-selective-healing-cbsh)

![Training-free TCUG-2 followed by three clean FedAvg rounds: clean accuracy and attack success rate by round, IID and non-IID](docs/assets/healing.png)

*Seed-42 GPU run of training-free TCUG-2 and its three clean rounds. Round 50 is the GPU-remeasured direct edit. Segments join measured endpoints only.*

## Headline results

4×4 checkerboard backdoor on CIFAR-10, seed 42. CA is clean accuracy and ASR is attack success rate, both in percent. The baselines are round-50 endpoints. The last row is round 53.

| Endpoint | IID CA | IID ASR | Non-IID CA | Non-IID ASR |
|---|---:|---:|---:|---:|
| Attacked model | 75.26 | 92.18 | 71.14 | 80.89 |
| Subtraction | 68.21 | 0.02 | 31.25 | 0.13 |
| Subtraction + KD | 73.09 | 0.41 | 59.35 | 0.79 |
| FedEraser, 2 calibration epochs | 75.19 | 1.18 | 70.18 | 0.94 |
| **Training-free TCUG-2 + three clean rounds** | **75.57** | **0.16** | **70.70** | **0.24** |

### Paired FedEraser and TCUG comparison across three seeds

Within each seed and partition, two-epoch FedEraser and training-free TCUG-2 plus three clean rounds use the same attacked trajectory and evaluation device. Deltas are TCUG minus FedEraser in percentage points (pp), calculated before rounding.

| Seed | Evaluation device | Partition | FedEraser CA / ASR | TCUG-2 + 3 CA / ASR | Δ CA (pp) | Δ ASR (pp) |
|---:|---|---|---:|---:|---:|---:|
| 42 | GPU | IID | 75.19 / 1.18 | 75.57 / 0.16 | +0.38 | −1.02 |
| 42 | GPU | Non-IID | 70.18 / 0.94 | 70.70 / 0.24 | +0.52 | −0.70 |
| 43 | CPU | IID | 74.89 / 2.18 | 75.09 / 0.92 | +0.20 | −1.26 |
| 43 | CPU | Non-IID | 72.24 / 2.14 | 72.59 / 1.01 | +0.35 | −1.13 |
| 44 | CPU | IID | 75.59 / 1.32 | 75.45 / 0.29 | −0.14 | −1.03 |
| 44 | CPU | Non-IID | 72.00 / 0.63 | 73.20 / 0.14 | +1.20 | −0.49 |

TCUG-2 plus three clean rounds lowered ASR in all six pairs, by 0.49 to 1.26 pp. Clean accuracy was higher in five pairs, with changes ranging from −0.14 to +1.20 pp. [Paired comparison CSV](results/tcug_seed_comparison/comparison.csv) · [Run details](docs/PROJECT_EXPERIMENT_APPENDIX.md#paired-federaser-and-tcug-results)

## Scope and limitations

- **Three seeds for the headline comparison.** Seeds 42–44 each use one attacked trajectory per partition. Seed 42 uses GPU evaluation and seeds 43–44 use CPU, so between-seed changes can reflect both hardware and the seed. The remaining checkerboard comparisons use seed 42.
- **No retrained reference on the checkerboard runs.** The white-patch study compares against a client-excluded retrain (M_CF). The checkerboard runs have none, so they measure backdoor removal and utility, not agreement with retraining. No result here certifies that a client's influence has been erased.
- **The grafting variants assume a known clean window.** Training-free TCUG-2 takes its donors from C0's updates in rounds 20–29 (the continuation variants use rounds 25–29), all before the attack starts in round 30. Direction-preserving TCUG does not use the onset, but at λ = 0 it leaves only about 65% (IID) and 27.5% (non-IID) clean accuracy before healing.
- **The headline row includes extra training.** Training-free TCUG-2 on its own reached 71.91% CA / 0.04% ASR IID and 68.52% / 0.11% non-IID. The headline numbers add three FedAvg rounds with labeled data from clients C1–C9.
- **Access assumptions.** The simulated server sees individual client updates, and CBSH additionally uses client class histograms and labeled validation data. These would need a separate access model under secure aggregation.
- **Checkpoints are not in Git.** See [Setup and reproducibility](#setup-and-reproducibility).

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pytest                                        # unit tests (tests/historical needs archived artifacts)
python -m scripts.run_checkerboard_rollback --help      # TCUG-0 / TCUG-1 / TCUG-2 entry point
```

Each result table below links to the saved CSV or JSON it summarizes, so the reported metrics can be checked without rerunning anything. Rerunning checkpoint-based experiments needs the artifacts described in [Setup and reproducibility](#setup-and-reproducibility).

## Repository map

```text
src/
  unlearning/temporal_grafting.py      TCUG grafts (donor ranking, norm cap)
  unlearning/federaser.py              FedEraser baseline
  unlearning/component_patching.py     component-patching search
  training/class_balanced_healing.py   CBSH client scoring and selection
  training/fedavg.py                   sample-weighted FedAvg
  data/ models/ utils/                 partitioning, triggers, SmallCNN, seeding
scripts/
  run_experiment_v2.py                 clean and attacked federated training
  run_checkerboard_unlearning.py       subtraction, KD, FedEraser on a saved run
  run_checkerboard_rollback.py         TCUG-0 / TCUG-1 / TCUG-2
  run_training_free_tcug.py            training-free TCUG-2 direct edit
  run_training_free_tcug_followup.py   three clean rounds; CBSH and random five-client healing
  run_direction_preserving_tcug.py     direction-preserving TCUG sweep
  run_component_patching.py            component patching
  run_label_skew_stress.py             extreme label-skew comparison
configs/                               experiment configurations (v2 white-patch, v3/v4 checkerboard)
tests/                                 unit tests (tests/historical needs archived artifacts)
results/                               saved metrics and run configurations; see results/README.md
docs/                                  protocols, experiment review, appendix, walkthrough
docs/report/                           final report (PDF and Word) and slides (PDF)
output/pdf/                            report coverage checklist and figure assets
```

The onset-free correction study uses its own matched white-patch trajectories. Its source, runners, and saved results are in `src/unlearning/onsetfree/`, `scripts/onsetfree/`, and `results/onsetfree/`. [Study report](results/onsetfree/REPORT.md) · [Command index](scripts/README.md) · [Run index](results/README.md)

## Experiment setup

The reported 50-round experiments use CIFAR-10, SmallCNN, sample-weighted FedAvg, and 10 clients. The original runs use seed 42. The paired FedEraser and TCUG comparison adds seeds 43 and 44. Client 0 introduces the backdoor. The main non-IID partition uses Dirichlet α = 0.5. Clean accuracy (CA) uses 10,000 test images, and attack success rate (ASR) is the fraction of 9,000 triggered non-target test images predicted as the target class. Tables report percentages unless otherwise stated.

## 1. Original study — 3×3 white-patch attack

Phase 1 trained clean and attacked models. Phase 2 compared subtraction, knowledge distillation (KD), and FedEraser against a counterfactual reference (M_CF) independently trained without Client 0.

| Endpoint | IID CA | IID ASR | Non-IID CA | Non-IID ASR |
|---|---:|---:|---:|---:|
| Clean training | 75.11 | 2.73 | 70.10 | 3.30 |
| Attacked model | 75.01 | 56.07 | 69.80 | 32.21 |
| Subtraction | 66.88 | 0.24 | 28.04 | 0.87 |
| Subtraction + KD | 72.82 | 2.40 | 60.36 | 3.69 |
| FedEraser, 1 calibration epoch | 72.11 | 2.67 | 65.75 | 3.53 |
| FedEraser, 2 calibration epochs | 74.99 | 2.34 | 68.89 | 3.09 |
| M_CF retraining reference | 74.87 | 3.01 | 69.64 | 3.40 |

The attack sharply increased ASR with little change in clean accuracy. Subtraction caused the largest utility loss, especially in non-IID. KD recovered some of that loss, and two-epoch FedEraser came closest to M_CF in clean accuracy. Its clean prediction agreement with M_CF was 89.29% IID and 88.18% non-IID. [Protocol](docs/baseline/EXPERIMENT_PROTOCOL.md) · [Phase 1 CSV](results/phase1/phase1_summary.csv) · [Corrected Phase 2 CSV](results/phase2/federaser/corrected_evaluation_v2/federaser_comparison.csv)

## 2. Checkerboard baselines — subtraction, KD, and FedEraser

The 4×4 checkerboard experiments use the respective attacked round-50 models. Subtraction removes C0's weighted historical deltas. KD initializes from the subtracted model and distills on a balanced CIFAR-100 proxy. FedEraser reconstructs using the retained clients with two calibration epochs.

| Endpoint | IID CA | IID ASR | Non-IID CA | Non-IID ASR |
|---|---:|---:|---:|---:|
| Attacked model | 75.26 | 92.18 | 71.14 | 80.89 |
| Subtraction | 68.21 | 0.02 | 31.25 | 0.13 |
| Subtraction + KD | 73.09 | 0.41 | 59.35 | 0.79 |
| FedEraser, 2 calibration epochs | 75.19 | 1.18 | 70.18 | 0.94 |

Subtraction gave the lowest ASR and the lowest clean accuracy among the three methods in both partitions. FedEraser preserved the most clean accuracy. [IID run](results/checkerboard/iid_20261024_015516_rerun_001/) · [Non-IID run](results/checkerboard/noniid_20261024_150813_189/) · [Unlearning protocol](docs/checkerboard/CHECKERBOARD_UNLEARNING.md)

### Extreme label-skew stress test

The separate α = 0.01 checkerboard run uses one seed and has no matched counterfactual retraining reference. UTR is the target prediction rate on untriggered non-target images.

| Endpoint | CA | ASR | UTR | Macro F1 |
|---|---:|---:|---:|---:|
| Attacked model | 33.48 | 99.97 | 1.19 | 26.30 |
| Subtraction | 10.00 | 100.00 | 100.00 | 1.82 |
| Subtraction + KD | 10.00 | 100.00 | 100.00 | 1.82 |
| FedEraser, 2 calibration epochs | 34.86 | 6.57 | 13.92 | 28.41 |

Subtraction and KD collapsed to target-class prediction. FedEraser reduced ASR substantially, while clean accuracy remained 34.86%. [Saved stress-test report](results/label_skew/alpha001_20261029_214828_723364/seed_42/report.md) · [Stress-test protocol](docs/label_skew/EXTREME_LABEL_SKEW.md)

## 3. Checkerboard component patching

The patch search blends historical Conv2 filters and their BatchNorm components into the attacked round-50 model. It screens donors from rounds 10, 20, and 29 on a selection split. The saved IID patch used **42 channels from round 29** with a blend weight of **0.25** and a selection CA-loss budget of **1.00 percentage point**.

| IID split | Original CA | Patched CA | Original ASR | Patched ASR |
|---|---:|---:|---:|---:|
| Selection | 75.14 | 75.20 | 91.82 | 88.58 |
| Held-out report | 75.38 | 75.12 | 92.53 | 88.58 |

On the held-out report split, ASR fell **3.95 percentage points** and clean accuracy fell **0.26 points**. Each split uses half of the CIFAR-10 test set, so these figures have different evaluation populations from the full-test baseline and TCUG tables. A saved patching result is available for IID only. [Patch report](results/checkerboard/iid_20261024_015516_rerun_001/component_patching/report.md) · [Patch search protocol](docs/checkerboard/COMPONENT_PATCHING.md)

## 4. Temporal Clean Update Grafting (TCUG)

Each variant loads the clean round-29 checkpoint (G29) and trains C1–C9 on their original partitions for rounds **30–50**. G29 includes C0's clean contributions from rounds 1–29. C0 performs no fresh local training during continuation. The experiments measure backdoor repair and endpoint utility.

- **TCUG-0** aggregates the fresh C1–C9 updates with sample weights normalized over those clients.
- **TCUG-1** adds the same mean of C0's clean parameter deltas from rounds 25–29 in each continuation round, with a global L2 cap.
- **TCUG-2** ranks those five donors each round by cosine similarity to the current sample-weighted C1–C9 parameter update, then averages and L2-caps the top three. Ties favor newer donors.

Both grafting variants use C0's original FedAvg weight (10.00% IID and 7.194% non-IID). BatchNorm's trainable parameters can be grafted. Its running statistics and counters follow the C1–C9 aggregate. [Experiment runner](scripts/run_checkerboard_rollback.py) · [Graft implementation](src/unlearning/temporal_grafting.py)

### GPU endpoint comparison

TCUG-0 and TCUG-1 come from the same complete GPU batch (`20261115_120004`). TCUG-2 comes from `tcug2_20261115_125159`. Each partition shares the same G29 and FedEraser checkpoint hashes across those batches. All continuation endpoints are from round 50. FedEraser is the saved two-epoch checkpoint reevaluated by the runner.

| Endpoint | IID CA | IID ASR | IID UTR | IID macro F1 | Non-IID CA | Non-IID ASR | Non-IID UTR | Non-IID macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G29 | 70.42 | 1.77 | 3.59 | 70.20 | 66.17 | 1.68 | 4.60 | 64.60 |
| FedEraser | 75.19 | **1.18** | 2.52 | 75.04 | 70.18 | **0.94** | 4.00 | 69.01 |
| TCUG-0 | **75.43** | 1.44 | 3.51 | 75.26 | 70.27 | 1.89 | 4.82 | 69.06 |
| TCUG-1 | 74.99 | 1.62 | 3.89 | 74.79 | **70.93** | 1.87 | 4.70 | 69.89 |
| TCUG-2 | 75.09 | 1.49 | 3.69 | 74.86 | 70.59 | 1.77 | 4.78 | 69.54 |

- **IID:** TCUG-0 led the TCUG variants on clean accuracy and ASR. It exceeded FedEraser's clean accuracy by **0.24 percentage points**, with ASR **0.27 points higher**.
- **Non-IID:** TCUG-1 had the highest clean accuracy, **0.75 points above FedEraser**. TCUG-2 had the lowest ASR among TCUG variants. Compared with TCUG-1, it traded **0.34 points** of clean accuracy for **0.10 points** lower ASR. Its ASR remained **0.82 points above FedEraser**, calculated from the unrounded values.

[TCUG-0 IID](results/tcug_gpu/20261115_120004/tcug-0/iid/comparison.csv) · [TCUG-0 non-IID](results/tcug_gpu/20261115_120004/tcug-0/noniid/comparison.csv) · [TCUG-1 IID](results/tcug_gpu/20261115_120004/tcug-1/iid/comparison.csv) · [TCUG-1 non-IID](results/tcug_gpu/20261115_120004/tcug-1/noniid/comparison.csv) · [TCUG-2 IID](results/tcug_gpu/tcug2_20261115_125159/tcug-2/iid/comparison.csv) · [TCUG-2 non-IID](results/tcug_gpu/tcug2_20261115_125159/tcug-2/noniid/comparison.csv)

The earlier GPU batch (`20261115_015724`) completed TCUG-0 at **75.14% CA / 1.53% ASR** IID and **70.01% / 1.83%** non-IID. Its TCUG-1 IID log ends at round 46. The earlier CPU TCUG-0 runs reached **75.17% / 1.34%** IID and **69.97% / 2.09%** non-IID. These runs are kept separately from the main comparison. Small differences should be interpreted in light of the variation between runs and the single seed per partition. [Earlier GPU batch](results/tcug_gpu/20261115_015724/) · [CPU results](results/rollback/)

### Did norm clipping activate?

The default cap is the median L2 norm of the donor updates. **Every applied graft had a clip scale of 1.0.** TCUG-1's static mean fell below the cap in both partitions. In TCUG-2, every top-three mean also fell below the cap. These runs therefore measure grafting with the default cap in place and no norm reduction.

| Variant | Partition | Raw graft L2 norm | Cap | Rounds clipped |
|---|---|---:|---:|---:|
| TCUG-1 | IID | 1.1497 | 2.1177 | 0/21 |
| TCUG-1 | Non-IID | 1.2229 | 1.8051 | 0/21 |
| TCUG-2 | IID | 1.3459–1.3742 | 2.1177 | 0/21 |
| TCUG-2 | Non-IID | 1.3303–1.3450 | 1.8051 | 0/21 |

[TCUG-1 IID configuration](results/tcug_gpu/20261115_120004/tcug-1/iid/run_config.json) · [TCUG-1 non-IID configuration](results/tcug_gpu/20261115_120004/tcug-1/noniid/run_config.json) · [TCUG-2 IID graft history](results/tcug_gpu/tcug2_20261115_125159/tcug-2/iid/graft_history.json) · [TCUG-2 non-IID graft history](results/tcug_gpu/tcug2_20261115_125159/tcug-2/noniid/graft_history.json)

### Training-free TCUG-2

This variant edits the attacked round-50 checkpoint directly. For each round 30–50 it subtracts C0's recorded parameter delta at C0's original FedAvg weight and adds a clean graft at the same weight. The graft averages the top three C0 deltas from rounds 20–29, ranked by cosine similarity to the sample-weighted C1–C9 deltas recorded for that round. The method keeps the attacked checkpoint's BatchNorm running statistics and counters.

| Endpoint | IID CA | IID ASR | Non-IID CA | Non-IID ASR |
|---|---:|---:|---:|---:|
| FedEraser, 2 calibration epochs | 75.19 | 1.18 | 70.18 | 0.94 |
| Original TCUG-2, 21 continuation rounds | 75.09 | 1.49 | 70.59 | 1.77 |
| Training-free TCUG-2 | 71.92 | 0.04 | 68.52 | 0.11 |

Compared with original TCUG-2, training-free TCUG-2 lowered ASR by **1.44 percentage points IID** and **1.66 points non-IID**, while clean accuracy fell by **3.17** and **2.07 points**, respectively. Compared with FedEraser, it lowered ASR by **1.13 points IID** and **0.83 points non-IID**, while clean accuracy fell by **3.27** and **1.66 points**. Differences use unrounded ASR values. The training-free endpoints were evaluated on CPU, and the comparison uses the previously reported GPU evaluations for original TCUG-2 and FedEraser. [IID repair result](results/training_free_tcug_2/iid/results.csv) · [Non-IID repair result](results/training_free_tcug_2/noniid/results.csv)

**Clipping activated in 0 of 21 rounds in each partition.** The largest graft norms were **1.3546 IID** and **1.3513 non-IID**, below their default caps of **2.0896** and **1.7948**. Original TCUG-2 also recorded zero clipped rounds per partition. [IID graft history](results/training_free_tcug_2/iid/graft_history.json) · [Non-IID graft history](results/training_free_tcug_2/noniid/graft_history.json)

### Training-free TCUG-2 + three clean FedAvg rounds

The follow-up initializes from the training-free TCUG-2 repaired checkpoint and runs rounds **51–53** with C1–C9 on their original labeled CIFAR-10 partitions. For seed 42, the repaired and continued endpoints were evaluated on the same GPU. The IID repaired checkpoint measured 71.91% CA on GPU and 71.92% in the earlier CPU evaluation above. This table uses the seed-42 GPU starting values. [Direct repair runner](scripts/run_training_free_tcug.py) · [Three-round follow-up runner](scripts/run_training_free_tcug_followup.py)

| Endpoint | IID CA | IID ASR | Non-IID CA | Non-IID ASR |
|---|---:|---:|---:|---:|
| Subtraction | 68.21 | **0.02** | 31.25 | 0.13 |
| Subtraction + KD | 73.09 | 0.41 | 59.35 | 0.79 |
| FedEraser, 2 calibration epochs | 75.19 | 1.18 | 70.18 | 0.94 |
| Training-free TCUG-2 (GPU reevaluation) | 71.91 | 0.04 | 68.52 | **0.11** |
| Training-free TCUG-2 + three clean rounds | **75.57** | 0.16 | **70.70** | 0.24 |

- **Versus direct repair:** The three rounds raised clean accuracy by **3.66 percentage points IID** and **2.18 points non-IID**. ASR rose by **0.11** and **0.13 points**, respectively.
- **Versus subtraction:** The follow-up gained **7.36 points** of clean accuracy IID and **39.45 points** non-IID, with ASR **0.13** and **0.11 points** higher.
- **Versus KD and FedEraser:** The follow-up reached higher clean accuracy and lower ASR than both in each saved partition. Against FedEraser, clean accuracy rose by **0.38 points IID** and **0.52 points non-IID**, with ASR lower by **1.02** and **0.70 points**, respectively.

Differences use unrounded ASR values. The seed-42 training-free repair recorded zero clipped grafts. [IID GPU comparison](results/tcug_followup_gpu/20261115_144254/iid/comparison.csv) · [Non-IID GPU comparison](results/tcug_followup_gpu/20261115_144254/noniid/comparison.csv) · [Three-seed paired comparison](#paired-federaser-and-tcug-comparison-across-three-seeds)

### Rolling-window training-free TCUG-2

The rolling variant keeps C0's recorded updates for rounds 1–5. For each round 6–50 it selects the three most similar updates from the preceding five C0 updates, then averages and clips them at the median norm of that window. Each reconstructed update enters the next window. The weighted corrections are applied directly to the attacked checkpoint.

| Endpoint | IID CA | IID ASR | Non-IID CA | Non-IID ASR |
|---|---:|---:|---:|---:|
| Rolling-window training-free TCUG-2 | 50.68 | 0.03 | 40.86 | 0.24 |

Clipping activated in 14 of 45 IID rounds and 20 of 45 non-IID rounds. Compared with the earlier training-free TCUG-2, this variant changes both the donor rule and the rounds replaced. [IID results](results/training_free_rolling_tcug_2/iid/results.csv) · [Non-IID results](results/training_free_rolling_tcug_2/noniid/results.csv)

### Direction-preserving TCUG

This training-free sweep uses all 50 saved rounds and assumes C0 is the client to repair. The repair does not use the attack onset. Each round projects C0's parameter delta onto the positive direction of the sample-weighted C1–C9 delta. The default cap limits the projection norm to the norm of that round's C1–C9 delta. The endpoint subtracts C0's original weighted contribution and adds back λ times the weighted projection. BatchNorm running statistics and counters stay at their attacked values.

| Endpoint | IID CA | IID ASR | Non-IID CA | Non-IID ASR |
|---|---:|---:|---:|---:|
| Attacked | 75.26 | 92.18 | 71.14 | 80.89 |
| λ = 0 | 65.21 | 0.00 | 27.54 | 0.00 |
| λ = 0.25 | 65.28 | 0.00 | 27.53 | 0.00 |
| λ = 0.5 | 65.43 | 0.00 | 27.52 | 0.01 |
| λ = 1 | 65.57 | 0.00 | 27.52 | 0.01 |

The cap activated in **0 of 50 rounds** in each partition. C0 had positive alignment in 50 IID rounds and 34 non-IID rounds. Relative to λ = 0, retaining the full positive projection recovered 0.36 percentage points of clean accuracy in IID and reduced it by 0.02 points in non-IID. λ = 0 is the parameter-only subtraction control for this sweep. The earlier subtraction baseline also adjusts floating-point BatchNorm buffers. [IID sweep](results/direction_preserving_tcug/iid/comparison.csv) · [Non-IID sweep](results/direction_preserving_tcug/noniid/comparison.csv) · [Runner](scripts/run_direction_preserving_tcug.py)

### Three clean rounds after direction-preserving TCUG

Both settings ran clean FedAvg with C1–C9 in rounds 51–53. At λ = 1, round-53 clean accuracy was 0.14 percentage points lower in IID and 0.38 points higher in non-IID than at λ = 0. ASR was higher in both partitions.

| Endpoint | IID CA | IID ASR | Non-IID CA | Non-IID ASR |
|---|---:|---:|---:|---:|
| λ = 0 + three clean rounds | 75.33 | 0.16 | 67.20 | 0.46 |
| λ = 1 + three clean rounds | 75.19 | 0.18 | 67.58 | 0.50 |

[λ = 1 IID](results/direction_preserving_followup_gpu/20261116_184136/iid/comparison.csv) · [λ = 1 non-IID](results/direction_preserving_followup_gpu/20261116_184136/noniid/comparison.csv)

### Round-25 intervention experiment

TCUG-0, TCUG-1, and TCUG-2 start from G25 and continue through rounds 26–50 using C1–C9. TCUG-1 and TCUG-2 use C0 donors from rounds 21–25. Training-free TCUG-2 edits the attacked G50 endpoint by replacing C0's rounds 26–50, selecting top-three donors from rounds 16–25. Its healed endpoint receives three clean rounds (51–53) with C1–C9. The source attack still begins at round 30, so the intervention also covers four clean rounds.

| Endpoint | IID CA | IID ASR | Non-IID CA | Non-IID ASR |
|---|---:|---:|---:|---:|
| TCUG-0 from G25 | 75.21 | 1.39 | 70.44 | 2.04 |
| TCUG-1 from G25 | 74.83 | 1.54 | 71.06 | 2.24 |
| TCUG-2 from G25 | 75.02 | 1.44 | 70.60 | 2.21 |
| Training-free TCUG-2, G25 window | 70.58 | 0.04 | 68.14 | 0.16 |
| Training-free TCUG-2 + three clean rounds | 75.64 | 0.14 | 70.28 | 0.23 |

All endpoints use seed 42 and GPU evaluation. An SSH reset interrupted the first non-IID TCUG-2 attempt. The completed restart is in `tcug-2_rerun_001`. [IID batch](results/tcug_round25/20261119/iid/) · [Non-IID batch](results/tcug_round25/20261119/noniid/)

## 5. Class-balanced selective healing (CBSH)

Parameter-only subtraction (λ = 0 in the [direction-preserving sweep](#direction-preserving-tcug)) drives ASR to 0.00% in both partitions but leaves a badly damaged model:65.20% clean accuracy IID and 27.54% non-IID. Three clean FedAvg rounds (51–53) repair most of that. CBSH asks whether those rounds can use five clients instead of nine if the five are chosen to cover the classes the model currently gets wrong.

**How CBSH selects clients.** 100 training images per class (validation seed 2026) are held out from the retained clients' partitions as a 1,000-image validation set. Before each round the current model's per-class recall R_c is measured on it, and client i is scored by Σ_c n(i,c) · (1 − R_c), where n(i,c) is the client's remaining count of class c. The five highest scores train for two local epochs and are aggregated with sample-weighted FedAvg; ties break by client ID. [Implementation](src/training/class_balanced_healing.py)

**Three arms, one starting checkpoint.** All arms start from the λ = 0 checkpoint and run rounds 51–53.

| Arm | Clients per round | Images removed from healing data | Client choice |
|---|---|---|---|
| Regular healing | all nine | none | none |
| CBSH | five | 1,000 validation images | top five by recall-deficit score |
| Matched random control | five | the same 1,000 images | uniform without replacement, selection seed 42 |

Regular healing differs from CBSH in two ways at once, the client count and the held-out images, so it cannot say whether CBSH's *selection rule* helps. The random control keeps the same held-out images, five-client budget and aggregation and changes only how clients are chosen. CBSH minus random therefore isolates the selection rule.

### Endpoint comparison (round 53)

| Endpoint | IID CA | IID ASR | Non-IID CA | Non-IID ASR |
|---|---:|---:|---:|---:|
| λ = 0 starting checkpoint, GPU evaluation | 65.20 | 0.00 | 27.54 | 0.00 |
| Regular healing, all nine clients | 75.33 | 0.16 | 67.20 | 0.46 |
| CBSH, five selected clients | 74.41 | 0.27 | 63.88 | 0.22 |
| Matched random healing, five clients (seed 42) | 75.21 | 0.20 | 64.94 | 0.37 |

### The trade-off in both partitions

Differences in percentage points, computed from unrounded values. Positive CA is better; negative ASR is better.

| Comparison | IID ΔCA | IID ΔASR | Non-IID ΔCA | Non-IID ΔASR |
|---|---:|---:|---:|---:|
| CBSH vs regular (all nine) | −0.92 | +0.11 | −3.32 | −0.23 |
| Random vs regular (all nine) | −0.12 | +0.04 | −2.26 | −0.09 |
| **CBSH vs random** | **−0.80** | **+0.07** | **−1.06** | **−0.14** |

Both five-client arms run 15 client-rounds (5 clients × 3 rounds) against 27 for regular healing, which is 12 fewer, or 44%. Wall time was measured once per run and depends on which clients are picked because client sizes differ, so treat it as indicative. It does not determine FLOP savings.

| Arm | Client-rounds | IID wall time (s) | Non-IID wall time (s) |
|---|---:|---:|---:|
| Regular healing | 27 | 89.00 | 92.38 |
| CBSH | 15 | 59.57 | 70.83 |
| Matched random control | 15 | 59.68 | 61.58 |

- **IID: cost saved, accuracy lost, and no selection benefit.** Moving from regular healing to CBSH (five clients, 1,000 images held out) cost 0.92 CA points and added 0.11 ASR points. The random control, with the same five-client budget and held-out images, lost only 0.12 CA points. Against it, CBSH had 0.80 points lower CA (80 of 10,000 test images) and 0.07 points higher ASR (6 of 9,000 triggered images). In this draw the random control was better on both metrics, although the ASR difference is only 6 images.
- **Non-IID: a larger accuracy cost and a small ASR gain.** CBSH finished 3.32 CA points below regular healing and the random control 2.26 below, so five-client healing costs more accuracy under label skew. CBSH had the lowest ASR of the three arms (0.22% against 0.37% random and 0.46% regular). Against the random control that is 0.14 ASR points (13 triggered images), bought with 1.06 CA points (106 test images).
- **Round 53 is not a stable ordering in non-IID.** CBSH's CA fell 2.39 points from round 52 to 53 (66.27 to 63.88) while the random control rose 4.70 (60.24 to 64.94). Both swings are larger than the 1.06-point final gap. At round 52 CBSH was ahead of both other arms on CA.

### Per-round metrics (CA / ASR)

| Partition | Round | Regular (9 clients) | CBSH (5 clients) | Random (5 clients) |
|---|---:|---|---|---|
| IID | 51 | 74.75 / 0.20 | 74.88 / 0.17 | 73.82 / 0.24 |
| IID | 52 | 74.74 / 0.13 | 74.18 / 0.13 | 74.27 / 0.16 |
| IID | 53 | 75.33 / 0.16 | 74.41 / 0.27 | 75.21 / 0.20 |
| Non-IID | 51 | 61.89 / 0.60 | 58.49 / 0.40 | 59.42 / 0.29 |
| Non-IID | 52 | 65.27 / 0.58 | 66.27 / 0.31 | 60.24 / 1.04 |
| Non-IID | 53 | 67.20 / 0.46 | 63.88 / 0.22 | 64.94 / 0.37 |

### Clients selected each round

Both partitions use selection seed 42, so the random control draws the same client IDs in both. It is effectively one random sequence, not two independent ones.

| Round | CBSH IID | Random IID | CBSH non-IID | Random non-IID |
|---:|---|---|---|---|
| 51 | C3, C6, C2, C4, C1 | C2, C1, C6, C3, C9 | C6, C9, C1, C4, C5 | C2, C1, C6, C3, C9 |
| 52 | C5, C7, C4, C6, C3 | C4, C3, C6, C1, C5 | C9, C1, C7, C6, C5 | C4, C3, C6, C1, C5 |
| 53 | C5, C7, C4, C6, C3 | C2, C7, C1, C8, C6 | C1, C9, C6, C5, C4 | C2, C7, C1, C8, C6 |

### What this does and does not show

- At round 53 the ordering by clean accuracy is regular, then random, then CBSH in both partitions. At that endpoint, recall-guided selection did not improve clean accuracy over a random five-client draw in either partition.
- The random control is one draw per partition (selection seed 42) on one attacked trajectory. We did not measure how much random selections vary, so the CBSH-minus-random gaps cannot be called larger or smaller than selection variance.
- CBSH needs client class histograms and labeled validation data at the server. The report notes that this raises access and privacy assumptions these experiments did not test, and that the raw-count score can favor larger clients.
- The report (section 6.5) compares CBSH with the all-nine reference only. The random control is documented here and in the [detailed appendix](docs/PROJECT_EXPERIMENT_APPENDIX.md).

[Regular IID](results/direction_preserving_lambda0_followup_gpu/20261116_184856/iid/comparison.csv) · [Regular non-IID](results/direction_preserving_lambda0_followup_gpu/20261116_184856/noniid/comparison.csv) · [CBSH IID](results/cbsh_gpu/20261116_193407/iid/comparison.csv) · [CBSH non-IID](results/cbsh_gpu/20261116_193407/noniid/comparison.csv) · [CBSH selection, IID](results/cbsh_gpu/20261116_193407/iid/selection_history.json) · [CBSH selection, non-IID](results/cbsh_gpu/20261116_193407/noniid/selection_history.json) · [Random IID](results/cbsh_random_gpu/seed42/iid/) · [Random non-IID](results/cbsh_random_gpu/seed42/noniid/) · [Reproduction commands](scripts/README.md#matched-five-client-healing)

## Setup and reproducibility

Create and activate a Python environment, then install dependencies with `python -m pip install -r requirements.txt`. The requirements pin PyTorch 2.8.0 and Torchvision 0.23.0. The TCUG and CBSH GPU run records report PyTorch `2.8.0+cu128`. To reproduce that build, install the CUDA 12.8 wheels before installing the remaining requirements. The developer guide gives the commands for CUDA 12.8 and CPU. Run the active tests with `python -m pytest`. Tests in `tests/historical/` require historical artifacts. [Environment setup](docs/guides/developer_guide.md#environment-installation)

Git tracks the experiment code, configurations, and result summaries. Model checkpoints (`*.pt`) are excluded by `.gitignore`; this repository contains no tracked `.pt` files. The reported metrics can be inspected in the committed CSVs. Endpoint evaluation uses the saved checkpoints and local CIFAR-10. Reconstructing the checkpoints also requires the corresponding training trajectories.

The seed-42 bundle contains the eight IID and non-IID evaluation checkpoints, a manifest, and SHA-256 checksums. [Download from the `seed42-eval-v1` release](https://github.com/anshul45-github/Federated-Backdoor-Unlearning/releases/tag/v1.0.0)

A full 50-round trajectory includes 500 client deltas and 50 round checkpoints per partition. The recorded training time of the attacked checkerboard runs was 1.6 hours (IID) and 5.8 hours (non-IID) ([IID](results/checkerboard/iid_20261024_015516_rerun_001/final_results.json), [non-IID](results/checkerboard/noniid_20261024_150813_189/final_results.json)). For TCUG use the saved G29 and partition files, the matching attacked and FedEraser endpoints and metadata, and the C0 deltas for the chosen donor window.

New training runs save only the ordered client index lists in `client_partition_indices.json`. The runners rebuild client subsets from local CIFAR-10. Use `python -m scripts.verification.verify_partitions --source_run <run-directory>` to confirm that the saved lists match the split regenerated from the recorded seed. Existing runs can still use their trusted local `client_partitions.pt` files.

From the repository root, see `python -m scripts.run_checkerboard_rollback --help` for the TCUG command. It accepts `--variant tcug-0`, `--variant tcug-1`, or `--variant tcug-2`, plus `--graft_window` and `--graft_max_norm`. Each completed run writes `comparison.csv`, `evaluation.json`, `run_config.json`, round metrics, and endpoint weights. TCUG-2 also writes `graft_history.json`. The CBSH and random-control commands are in [scripts/README.md](scripts/README.md#matched-five-client-healing).

[Artifact and reproducibility guide](docs/guides/REPRODUCIBILITY_AND_ARTIFACTS.md) · [Run index](results/README.md) · [Experiment commands](scripts/README.md) · [Project walkthrough](docs/PROJECT_WALKTHROUGH.md) · [Historical research](archive/docs/)
