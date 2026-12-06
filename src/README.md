# Source code

| Method | Implementation | Entry point |
|---|---|---|
| TCUG-0 continuation | [FedAvg aggregation](training/fedavg.py) | [`run_checkerboard_rollback.py`](../scripts/run_checkerboard_rollback.py) with `--variant tcug-0` |
| TCUG-1 and TCUG-2 grafting | [`temporal_grafting.py`](unlearning/temporal_grafting.py) builds the static mean or ranks clean donors by cosine similarity, then applies a global L2 cap. | [`run_checkerboard_rollback.py`](../scripts/run_checkerboard_rollback.py) with `--variant tcug-1` or `--variant tcug-2` |
| Training-free TCUG-2 | [`temporal_grafting.py`](unlearning/temporal_grafting.py) supplies the donor selector for the direct checkpoint edit. | [`run_training_free_tcug.py`](../scripts/run_training_free_tcug.py) |
| Class-balanced selective healing (CBSH) | [`class_balanced_healing.py`](training/class_balanced_healing.py) builds a class-stratified validation holdout, scores clients using per-class recall deficits, and logs selections. | [`run_training_free_tcug_followup.py`](../scripts/run_training_free_tcug_followup.py) with `--repair_lambda 0 --cbsh`. Add `--random_client_seed 42` for the matched control. |

Dataset loading and triggers are in [data/](data/), SmallCNN is in [models/](models/), and local training and aggregation helpers are in [training/](training/). See the [runner guide](../scripts/README.md) for inputs and the [results index](../results/README.md) for saved runs.
