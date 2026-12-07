import argparse
import json
from pathlib import Path

from src.data.cifar10 import get_cifar10_dataloaders
from src.data.fl_partition import create_iid_partitions, create_noniid_partitions
from src.data.partition_artifacts import partition_artifact_path, read_partition_indices


def main():
    parser = argparse.ArgumentParser(description="Regenerate seeded CIFAR-10 partitions and verify their exact order.")
    parser.add_argument("--source_run", type=Path, action="append", help="Completed run directory. May be repeated.")
    parser.add_argument("--data_dir", default="data")
    args = parser.parse_args()
    sources = args.source_run or [Path("results/phase2") / f"{part}_attack_logged" for part in ("iid", "noniid")]
    train, _ = get_cifar10_dataloaders(args.data_dir, batch_size=64, use_fake=False)

    for source in sources:
        config = json.loads((source / "config.json").read_text(encoding="utf-8-sig"))
        if config["partition_type"] == "iid":
            regenerated, _ = create_iid_partitions(train.dataset, config["num_clients"], config["seed"])
        elif config["partition_type"] == "noniid":
            regenerated, _ = create_noniid_partitions(
                train.dataset, config["num_clients"], config["dirichlet_alpha"], config["seed"],
            )
        else:
            raise ValueError(f"Unsupported partition type in {source}")
        saved = read_partition_indices(partition_artifact_path(source))
        if saved != [partition.indices for partition in regenerated]:
            raise ValueError(f"Saved indices do not match the seeded partition order in {source}")
        print(f"{source}: ordered indices match for all {len(saved)} clients")


if __name__ == "__main__":
    main()
