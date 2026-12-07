import json

import pytest
import torch
from torch.utils.data import Subset

from src.data.fl_partition import create_iid_partitions, create_noniid_partitions
from src.data.partition_artifacts import (
    INDEX_FILENAME, LEGACY_FILENAME, load_client_partitions, partition_artifact_path, save_partition_indices,
)


class LabeledDataset(list):
    targets = list(range(10)) * 5


@pytest.mark.parametrize("partitioner", [create_iid_partitions, create_noniid_partitions])
def test_ordered_index_round_trip(partitioner, tmp_path):
    dataset = LabeledDataset(range(50))
    original, _ = partitioner(dataset, 5, seed=43)
    save_partition_indices(tmp_path, original)
    path = partition_artifact_path(tmp_path)
    assert path.name == INDEX_FILENAME
    assert sorted(file.name for file in tmp_path.iterdir()) == [INDEX_FILENAME]
    indices = json.loads(path.read_text())
    assert indices == [client.indices for client in original]
    reloaded = load_client_partitions(path, dataset, 5)
    assert [list(client) for client in reloaded] == indices
    assert all(client.dataset is dataset for client in reloaded)


def test_load_legacy_subsets_and_prefer_json(tmp_path):
    original = [Subset(range(4), [2, 0]), Subset(range(4), [3, 1])]
    legacy = tmp_path / LEGACY_FILENAME
    torch.save({"partitions": original}, legacy)
    assert partition_artifact_path(tmp_path) == legacy
    dataset = list("abcd")
    assert [list(part) for part in load_client_partitions(legacy, dataset, 2)] == [["c", "a"], ["d", "b"]]
    save_partition_indices(tmp_path, original)
    assert partition_artifact_path(tmp_path).name == INDEX_FILENAME


@pytest.mark.parametrize("invalid", [[[0, 1], [1, 3]], [[0, 1], [2, 4]], [[0, True], [2, 3]]])
def test_reject_invalid_index_lists(invalid, tmp_path):
    path = tmp_path / INDEX_FILENAME
    path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError):
        load_client_partitions(path, range(4), 2)
