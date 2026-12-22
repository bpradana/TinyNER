import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tinyner.batch import collate
from tinyner.config import CONFIGS
from tinyner.schema import LABELS
from tinyner.student import BucketSampler, CachedRecords, TokenSupervisedStudent


class TestStudent(unittest.TestCase):
    def test_teacher_mask_and_gradient(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            rows = [
                {
                    "text": "Call Mia.",
                    "spans": [{"start": 5, "end": 8, "type": "PERSON"}],
                    "source": "wikiann",
                    "language": "en",
                    "annotated_types": ["PERSON"],
                }
            ]
            (p / "train.jsonl").write_text(json.dumps(rows[0]) + "\n")
            cache = np.full((1, 256, len(LABELS)), np.nan, dtype=np.float16)
            cache[0, 1] = 0
            cache[0, 1, LABELS.index("B-PERSON")] = 5
            np.save(p / "teacher.npy", cache)
            ds = CachedRecords(p / "train.jsonl", CONFIGS["nano"], p / "teacher.npy")
            sampler = BucketSampler(ds, 1, True, 1)
            self.assertEqual(list(sampler), [[0]])
            model = TokenSupervisedStudent("nano")
            batch = collate([ds[0]])
            loss = model.loss(batch, model(batch))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(
                all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            )
            batch["teacher"].fill_(float("nan"))
            self.assertTrue(torch.isfinite(model.loss(batch, model(batch))))
