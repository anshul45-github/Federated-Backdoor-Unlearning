import unittest
from collections import Counter
from unittest.mock import patch

import torch
from torch.utils.data import Dataset, Subset

from src.training.class_balanced_healing import ClassBalancedHealing


class LabeledDataset(Dataset):
    def __init__(self, targets):
        self.targets = targets
        self.transform = None

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        value = torch.tensor(index)
        if self.transform is not None:
            value = self.transform(value)
        return value, self.targets[index]


def make_partitions(*client_targets):
    dataset = LabeledDataset([label for labels in client_targets for label in labels])
    partitions = []
    start = 0
    for labels in client_targets:
        end = start + len(labels)
        partitions.append(Subset(dataset, range(start, end)))
        start = end
    return partitions


class ClassBalancedHealingTests(unittest.TestCase):
    def test_client_ranking_uses_recall_deficits_and_remaining_class_counts(self):
        partitions = make_partitions(range(10), [1] * 9, [0] * 4 + [1] * 2, list(range(2, 10)) * 2)
        healing = ClassBalancedHealing(
            partitions, clients=(1, 3, 2), evaluation_transform=None, batch_size=4,
            clients_per_round=2, validation_per_class=1, seed=42,
        )
        validation = {"clean_accuracy_pct": 87.5, "per_class_recall": [0.0, 0.75] + [1.0] * 8}
        model = torch.nn.Identity()
        device = torch.device("cpu")

        with patch.object(healing, "measure", return_value=validation) as measure:
            selected = healing(51, model, device)

        measure.assert_called_once_with(model, device)
        self.assertEqual(selected, [2, 1])
        record = healing.history[-1]
        self.assertEqual(record["client_scores"], {1: 2.0, 2: 3.5, 3: 0.0})
        self.assertEqual(record["selected_clients"], selected)
        self.assertEqual(record["fedavg_weights"], {2: 5 / 13, 1: 8 / 13})

    def test_validation_holdout_is_stratified_reproducible_and_disjoint(self):
        partitions = make_partitions(range(10), list(range(10)) * 2, list(range(10)) * 3)
        dataset = partitions[0].dataset

        def evaluation_transform(value):
            return value + 1000

        settings = dict(evaluation_transform=evaluation_transform, batch_size=7,
                        clients_per_round=2, validation_per_class=2, seed=42)
        healing = ClassBalancedHealing(partitions, (1, 2), **settings)
        repeated = ClassBalancedHealing(partitions, (2, 1), **settings)

        held_out = set(healing.validation_indices)
        retained = set(partitions[1].indices) | set(partitions[2].indices)
        train_indices = set()
        self.assertEqual(healing.validation_indices, repeated.validation_indices)
        self.assertEqual(len(held_out), 20)
        class_counts = Counter(dataset.targets[index] for index in held_out)
        self.assertEqual(class_counts, {label: 2 for label in range(10)})
        self.assertTrue(held_out.isdisjoint(partitions[0].indices))
        self.assertIs(healing.partitions[0], partitions[0])
        for client in (1, 2):
            remaining = list(healing.partitions[client].indices)
            expected = [index for index in partitions[client].indices if index not in held_out]
            self.assertEqual(remaining, expected)
            self.assertIs(healing.partitions[client].dataset, dataset)
            train_indices.update(remaining)
        self.assertTrue(held_out.isdisjoint(train_indices))
        self.assertEqual(held_out | train_indices, retained)

        validation_values = [value for batch, _ in healing.validation for value in batch.tolist()]
        self.assertEqual(validation_values, [index + 1000 for index in healing.validation_indices])
        self.assertIsNone(dataset.transform)
