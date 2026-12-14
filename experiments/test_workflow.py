"""Fast CPU checks for the paired training and evaluation contracts."""
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.evaluate import one, verify_archive, verify_checkpoint
from utils.syn import EraseComponents, ReplaceComponents
from utils.training_state import restore_state, save_state
from utils.utils import WarmCosineScheduler, setup_seed


class WorkflowTests(unittest.TestCase):
    def test_augmented_masks_repeat_and_vary(self):
        mask = np.zeros((96, 96), dtype=np.uint8)
        mask[8:71, 24:52] = 1
        for augment in (ReplaceComponents(5).mask_aug, lambda x: EraseComponents(.5).shrink_mask(x, .5)):
            outputs = []
            for seed in [42] * 5 + [43]:
                setup_seed(seed)
                outputs.append(augment(mask).tobytes())
            self.assertEqual(len(set(outputs[:5])), 1)
            self.assertNotEqual(outputs[-1], outputs[0])

    def test_epoch_resume(self):
        def build():
            model = torch.nn.Module()
            model.CRN = torch.nn.Linear(4, 2)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
            scheduler = WarmCosineScheduler(optimizer, .01, .001, 8, 2)
            return model, optimizer, scheduler

        def step(model, optimizer, scheduler):
            optimizer.zero_grad()
            x = torch.randn(2, 4) + random.random() + np.random.uniform()
            loss = model.CRN(x).square().sum()
            loss.backward()
            optimizer.step()
            scheduler.step()
            return loss.detach()

        setup_seed(42)
        first = build()
        for _ in range(3):
            step(*first)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training_state.pt"
            save_state(path, *first, 3, None, {"seed": 42})
            reference = [step(*first) for _ in range(3)]
            second = build()
            with self.assertRaises(ValueError):
                restore_state(path, *second, {"seed": 43})
            self.assertEqual(restore_state(path, *second, {"seed": 42}), (3, None))
            for expected in reference:
                self.assertTrue(torch.equal(expected, step(*second)))
            for p, q in zip(first[0].parameters(), second[0].parameters()):
                self.assertTrue(torch.equal(p, q))

    def test_mixed_and_duplicate_sources_fail(self):
        expected = dict(checkpoint="original/epoch200.pkl", sha256="orig")
        for name, sha in [("original/best.pkl", "orig"), ("union/epoch200.pkl", "other")]:
            with self.assertRaises(ValueError):
                verify_checkpoint(expected, dict(checkpoint="/tmp/" + name, sha256=sha), False)
        with self.assertRaises(ValueError):
            one([expected, expected], sha256="orig")
        with self.assertRaises(ValueError):
            verify_archive(dict(maps_sha256="old", category="x", variant="Q"), "changed", "orig", [])


if __name__ == "__main__":
    unittest.main()
