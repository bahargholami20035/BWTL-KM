"""Small, synthetic checks for the published BWTL implementation."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

import run_experiments as bench


ROOT = Path(__file__).resolve().parents[1]


class BWTLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = copy.deepcopy(bench.read_config(ROOT / "config.json"))
        cls.config["num_workers"] = 1
        cls.config["bwtl"]["local_n_init"] = 1
        cls.config["bwtl"]["meta_n_init"] = 1

        rng = np.random.RandomState(7)
        cls.X = np.vstack(
            [
                rng.normal((-4.0, 0.0), 0.3, size=(30, 2)),
                rng.normal((0.0, 4.0), 0.3, size=(30, 2)),
                rng.normal((4.0, 0.0), 0.3, size=(30, 2)),
            ]
        ).astype(np.float32)

    def test_partition_budget_weights_and_final_fit(self) -> None:
        fits: list[tuple[np.ndarray, int, np.ndarray | None]] = []
        original_fit = bench.KMeans.fit

        def trace_fit(model, X, *args, **kwargs):
            weights = kwargs.get("sample_weight")
            fits.append(
                (
                    X.copy(),
                    model.n_clusters,
                    None if weights is None else np.asarray(weights).copy(),
                )
            )
            return original_fit(model, X, *args, **kwargs)

        with threadpool_limits(limits=1), patch.object(bench.KMeans, "fit", trace_fit):
            labels, _, centers, final_iterations = bench.fit_bwtl(
                self.X, 3, 42, 12, self.config
            )

        local = [item for item in fits if len(item[0]) == 30]
        meta = [item for item in fits if item[2] is not None]
        final = [item for item in fits if len(item[0]) == len(self.X)]
        self.assertEqual([item[1] for item in local], [4, 4, 4])
        self.assertEqual(len(meta), 1)
        self.assertLessEqual(len(meta[0][0]), 12)
        self.assertEqual(int(meta[0][2].sum()), len(self.X))
        self.assertEqual(meta[0][1], 3)
        self.assertEqual(len(final), 1)
        np.testing.assert_array_equal(final[0][0], self.X)

        # Every input row is unique here, so this also checks no row is repeated.
        local_rows = np.vstack([item[0] for item in local])
        self.assertEqual(
            {tuple(row) for row in local_rows},
            {tuple(row) for row in self.X},
        )
        self.assertEqual(labels.shape, (len(self.X),))
        self.assertEqual(centers.shape, (3, self.X.shape[1]))
        self.assertTrue(np.isfinite(centers).all())
        self.assertGreater(final_iterations, 0)

    def test_seed_and_refinement(self) -> None:
        with threadpool_limits(limits=1):
            initial = bench.fit_bwtl(
                self.X, 3, 42, 12, self.config, full_refinement=False
            )
            refined = bench.fit_bwtl(self.X, 3, 42, 12, self.config)
            repeated = bench.fit_bwtl(self.X, 3, 42, 12, self.config)

        self.assertEqual(initial[3], 0)
        np.testing.assert_array_equal(refined[0], repeated[0])
        np.testing.assert_array_equal(refined[2], repeated[2])
        self.assertEqual(refined[3], repeated[3])
        initial_sse = bench.sse_to_centers(self.X, initial[0], initial[2])
        refined_sse = bench.sse_to_centers(self.X, refined[0], refined[2])
        self.assertLessEqual(refined_sse, initial_sse + 1e-4)

    def test_minibatch_local_branch_preserves_population(self) -> None:
        config = copy.deepcopy(self.config)
        config["bwtl"].update(
            local_minibatch_threshold=30,
            local_minibatch_size=16,
            local_max_iter=5,
        )
        meta_weights: list[np.ndarray] = []
        original_fit = bench.KMeans.fit

        def trace_fit(model, X, *args, **kwargs):
            if kwargs.get("sample_weight") is not None:
                meta_weights.append(np.asarray(kwargs["sample_weight"]).copy())
            return original_fit(model, X, *args, **kwargs)

        with threadpool_limits(limits=1), patch.object(bench.KMeans, "fit", trace_fit):
            labels, _, centers, final_iterations = bench.fit_bwtl(
                self.X, 3, 42, 12, config, full_refinement=False
            )

        self.assertEqual(len(meta_weights), 1)
        self.assertLessEqual(len(meta_weights[0]), 12)
        self.assertEqual(int(meta_weights[0].sum()), len(self.X))
        self.assertEqual(labels.shape, (len(self.X),))
        self.assertEqual(centers.shape, (3, self.X.shape[1]))
        self.assertTrue(np.isfinite(centers).all())
        self.assertEqual(final_iterations, 0)

    def test_budget_below_number_of_chunks_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least max"):
            bench.fit_bwtl(self.X, 2, 42, 2, self.config)


if __name__ == "__main__":
    unittest.main()
