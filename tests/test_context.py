import unittest
from dataclasses import replace

import torch

from tinyner.config import CONFIGS
from tinyner.model import TinyNER
from tinyner.train_context import score


class TestContext(unittest.TestCase):
    def test_warmstart_and_context_window(self):
        torch.manual_seed(5)
        old = TinyNER(replace(CONFIGS["nano"], context_dim=0, context_radius=0)).eval()
        cfg = CONFIGS["nano"]
        new = TinyNER(cfg).eval()
        missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
        self.assertTrue(missing and all(x.startswith("encoder.context.") for x in missing))
        self.assertFalse(unexpected)
        b = torch.randint(0, 257, (1, 300, cfg.byte_length))
        g = torch.randint(0, cfg.buckets, (1, 300, cfg.ngram_length))
        m = torch.ones((1, 300), dtype=torch.bool)
        with torch.no_grad():
            torch.testing.assert_close(old.encoder(b, g, m), new.encoder(b, g, m))
            # Prove the attention path is actually active and its locality matches overlap.
            new.encoder.context.out.weight.normal_(std=0.1)
            full = new.encoder(b, g, m)
            rad = sum(cfg.dilations) + cfg.context_radius
            x = new.encoder(
                b[:, 100 - rad : 150 + rad],
                g[:, 100 - rad : 150 + rad],
                m[:, 100 - rad : 150 + rad],
            )
            torch.testing.assert_close(full[:, 100:150], x[:, rad : rad + 50], atol=1e-5, rtol=1e-5)
            pad = torch.zeros((1, 8, cfg.byte_length), dtype=torch.long)
            pgram = torch.zeros((1, 8, cfg.ngram_length), dtype=torch.long)
            z = new.encoder(
                torch.cat((b, pad), 1),
                torch.cat((g, pgram), 1),
                torch.cat((m, torch.zeros((1, 8), dtype=torch.bool)), 1),
            )
            torch.testing.assert_close(full, z[:, :300], atol=1e-5, rtol=1e-5)

    def test_precision_objective(self):
        old = {k: {"f1": 0.5} for k in ("wikiann", "openpii", "diverse_synthetic")}
        a = {
            "source": dict(
                old, context_business={"tp": 80, "fp": 10, "fn": 20}, hard_negative={"fp": 0}
            )
        }
        b = {
            "source": dict(
                old, context_business={"tp": 80, "fp": 10, "fn": 20}, hard_negative={"fp": 100}
            )
        }
        self.assertGreater(score(a)[0], score(b)[0])
