import tempfile
import unittest
from pathlib import Path

import torch

from src.unlearning.temporal_grafting import SimilarityGraft, build_static_graft


class TemporalGraftingTests(unittest.TestCase):
    def test_static_graft_clips_the_mean_to_the_global_norm_cap(self):
        parameters = {"weight": torch.zeros(1), "bias": torch.zeros(1)}
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for donor, factor in enumerate((1.0, 2.0, 9.0)):
                path = Path(directory) / f"donor_{donor}.pt"
                torch.save({"weight": torch.tensor([3 * factor]), "bias": torch.tensor([4 * factor])}, path)
                paths.append(path)

            cap_cases = ((None, 10.0, 0.5), (0.0, 0.0, 0.0), (25.0, 25.0, 1.0))
            for max_norm, expected_cap, expected_scale in cap_cases:
                with self.subTest(max_norm=max_norm):
                    graft, record = build_static_graft(paths, parameters.items(), max_norm=max_norm)
                    self.assertEqual(record["donor_norms"], [5.0, 10.0, 45.0])
                    self.assertEqual(record["max_norm"], expected_cap)
                    self.assertEqual(record["mean_norm"], 20.0)
                    self.assertEqual(record["clip_scale"], expected_scale)
                    self.assertEqual(record["clipped_norm"], 20.0 * expected_scale)
                    torch.testing.assert_close(graft["weight"], torch.tensor([12.0 * expected_scale]))
                    torch.testing.assert_close(graft["bias"], torch.tensor([16.0 * expected_scale]))

    def test_similarity_graft_uses_top_three_cosines_to_the_sample_weighted_update(self):
        parameters = {"weight": torch.zeros(2)}
        donors = {
            20: {"weight": torch.tensor([1.0, 0.0])},
            21: {"weight": torch.tensor([3.0, 4.0])},
            22: {"weight": torch.tensor([10.0, 30.0])},
            23: {"weight": torch.tensor([1.0, 1.0])},
            24: {"weight": torch.tensor([-20.0, 0.0])},
        }
        selector = SimilarityGraft.from_updates(donors, parameters.items(), max_norm=10.0)
        retained = [{"weight": torch.tensor([-2.0, 0.0])}, {"weight": torch.tensor([2.0, 0.0])}]

        graft = selector(30, retained, [1, 3])

        record = selector.records[-1]
        self.assertEqual(record["honest_update_norm"], 1.0)
        self.assertEqual(record["selected_donor_rounds"], [20, 23, 21])
        self.assertAlmostEqual(record["cosine_similarities"][1], 2 ** -0.5)
        self.assertAlmostEqual(record["cosine_similarities"][2], 0.6)
        self.assertEqual(record["clip_scale"], 1.0)
        torch.testing.assert_close(graft["weight"], torch.tensor([5 / 3, 5 / 3]))

    def test_equal_cosines_favor_the_newest_eligible_donors(self):
        parameters = {"weight": torch.zeros(1)}
        donor_values = {25: 2.0, 28: 4.0, 26: 3.0, 27: 5.0, 29: 0.0}
        donors = {round_id: {"weight": torch.tensor([value])} for round_id, value in donor_values.items()}
        selector = SimilarityGraft.from_updates(donors, parameters.items(), max_norm=10.0)

        graft = selector(30, [{"weight": torch.tensor([1.0])}], [1])

        record = selector.records[-1]
        self.assertEqual(record["selected_donor_rounds"], [28, 27, 26])
        self.assertEqual(record["cosine_similarities"], [1.0, 1.0, 1.0])
        torch.testing.assert_close(graft["weight"], torch.tensor([4.0]))

    def test_similarity_graft_accepts_exactly_three_donors_and_clips_to_the_median(self):
        parameters = {"weight": torch.zeros(1)}
        donor_values = {25: 1.0, 26: 2.0, 27: 9.0}
        donors = {round_id: {"weight": torch.tensor([value])} for round_id, value in donor_values.items()}
        selector = SimilarityGraft.from_updates(donors, parameters.items())

        graft = selector(30, [{"weight": torch.tensor([1.0])}], [1])

        record = selector.records[-1]
        self.assertEqual(record["max_norm"], 2.0)
        self.assertEqual(record["mean_norm"], 4.0)
        self.assertEqual(record["clip_scale"], 0.5)
        self.assertEqual(record["clipped_norm"], 2.0)
        torch.testing.assert_close(graft["weight"], torch.tensor([2.0]))

    def test_similarity_graft_rejects_fewer_than_three_eligible_donors(self):
        parameters = {"weight": torch.zeros(1)}
        donors = {25: {"weight": torch.tensor([1.0])}, 26: {"weight": torch.tensor([2.0])}}
        with self.assertRaisesRegex(ValueError, "at least three clean donors"):
            SimilarityGraft.from_updates(donors, parameters.items())

        donors[27] = {"weight": torch.zeros(1)}
        with self.assertRaisesRegex(ValueError, "at least three nonzero donor norms"):
            SimilarityGraft.from_updates(donors, parameters.items())
