import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
class TestModel(unittest.TestCase):
    def test_forward_backward(self):
        import torch

        from tinyner.config import CONFIGS
        from tinyner.model import TinyNER
        from tinyner.schema import LABELS

        for c in CONFIGS.values():
            model = TinyNER(c)
            b = torch.ones((2, 5, c.byte_length), dtype=torch.long)
            g = torch.ones((2, 5, c.ngram_length), dtype=torch.long)
            m = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.bool)
            y = model.encoder(b, g, m)
            self.assertEqual(y.shape, (2, 5, len(LABELS)))
            a = torch.zeros_like(y, dtype=torch.bool)
            a[:, :, 0] = True
            loss = model.crf(y, m, a)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(
                all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            )

    def test_padding(self):
        import torch

        from tinyner.config import CONFIGS
        from tinyner.model import TinyNER

        c = CONFIGS["nano"]
        m = TinyNER(c).eval()
        b = torch.ones((1, 3, c.byte_length), dtype=torch.long)
        g = torch.ones((1, 3, c.ngram_length), dtype=torch.long)
        with torch.no_grad():
            y = m.encoder(b, g, torch.ones((1, 3), dtype=torch.bool))
            z = m.encoder(
                torch.nn.functional.pad(b, (0, 0, 0, 3)),
                torch.nn.functional.pad(g, (0, 0, 0, 3)),
                torch.tensor([[1, 1, 1, 0, 0, 0]], dtype=torch.bool),
            )
        torch.testing.assert_close(y, z[:, :3])
