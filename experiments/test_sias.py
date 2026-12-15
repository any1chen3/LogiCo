"""CPU tests for the paired SMD experiment."""

import unittest

import numpy as np
import pandas as pd
import torch
from torchvision.ops import sigmoid_focal_loss

from experiments.sias_paired import schedule, paired_loss, PAIRS, STEPS
from experiments.sias_audit import bootstrap


class PairedTests(unittest.TestCase):
    def test_controls_match_role_exposure(self):
        x = pd.DataFrame(
            dict(case=range(20), image=range(20), role=["a", "b"] * 10, full=np.linspace(0.01, 0.99, 20))
        )
        a = schedule(x)
        pd.testing.assert_frame_equal(a, schedule(x))
        self.assertEqual(len(a), PAIRS * STEPS)
        self.assertTrue(a.U.eq(0).all())
        for _, group in a.groupby("role"):
            np.testing.assert_allclose(group.S1, group.S3.mean())
            np.testing.assert_array_equal(np.sort(group.S2), np.sort(group.S3))
            self.assertFalse(group.S3.equals(group.S2))

    def test_union_loss_and_interpolation(self):
        torch.manual_seed(1)
        pred = torch.randn(4, 8, 8, requires_grad=True)
        u = torch.randint(2, pred.shape).float()
        exact = u * torch.randint(2, pred.shape)

        def original(mask):
            return 5 * sigmoid_focal_loss(pred, mask).mean() + torch.nn.functional.l1_loss(
                pred.sigmoid(), mask
            )

        for value in (0.0, 0.42, 1.0):
            expected = (1 - value) * original(u) + value * original(exact)
            actual = paired_loss(pred, u, exact, torch.full((4,), value))
            torch.testing.assert_close(expected, actual)
            torch.testing.assert_close(
                torch.autograd.grad(expected, pred)[0], torch.autograd.grad(actual, pred)[0]
            )

    def test_paired_auc_ties(self):
        from experiments.evaluate import CATEGORIES

        scores = {
            k: [0, 0, 1] for k in ("A", "B", "Q", "S1", "S2", "S3", "U", "S1_Q", "S2_Q", "S3_Q", "U_Q")
        }
        df = pd.DataFrame(
            dict(
                category="x",
                group=["good", "logical_anomalies", "structural_anomalies"],
                image=["0"] * 3,
                **scores
            )
        )
        records = bootstrap(pd.concat([df.assign(category=c) for c in CATEGORIES]))
        np.testing.assert_allclose(records.iauroc, 75)
        np.testing.assert_allclose(records[["delta_pp", "lo", "hi"]], 0)


if __name__ == "__main__":
    unittest.main()
