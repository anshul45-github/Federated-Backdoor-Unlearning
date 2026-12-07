"""Store ordered client indices separately from the training dataset."""

import json
from operator import index
from pathlib import Path


INDEX_FILENAME = "client_partition_indices.json"
LEGACY_FILENAME = "client_partitions.pt"


def partition_artifact_path(run_dir):
    run_dir = Path(run_dir)
    for name in (INDEX_FILENAME, LEGACY_FILENAME):
        path = run_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"No {INDEX_FILENAME} or {LEGACY_FILENAME} in {run_dir}")


def save_partition_indices(run_dir, partitions):
    path = Path(run_dir) / INDEX_FILENAME
    indices = [[index(sample) for sample in partition.indices] for partition in partitions]
    with path.open("x", encoding="utf-8") as handle:
        json.dump(indices, handle, separators=(",", ":"))
        handle.write("\n")


def read_partition_indices(path):
    path = Path(path)
    if path.suffix == ".json":
        indices = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(indices, list) or any(
            not isinstance(client, list) or any(type(sample) is not int for sample in client)
            for client in indices
        ):
            raise ValueError(f"Expected ordered integer index lists in {path}")
        return indices

    import torch

    # Older runs embed the dataset in pickled Subsets. Only load trusted local artifacts.
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(saved, dict):
        saved = saved.get("partitions", saved.get("client_partitions"))
    if not isinstance(saved, (list, tuple)):
        raise ValueError(f"Expected a list of client partitions in {path}")
    return [[index(sample) for sample in getattr(client, "indices", client)] for client in saved]


def load_client_partitions(path, dataset, num_clients):
    from torch.utils.data import Subset

    indices = read_partition_indices(path)
    if len(indices) != num_clients or sorted(sample for client in indices for sample in client) != list(range(len(dataset))):
        raise ValueError(f"Partitions in {path} must cover the training dataset exactly once across {num_clients} clients")
    return [Subset(dataset, client) for client in indices]
