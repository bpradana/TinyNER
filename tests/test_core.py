import tempfile
import unittest
from pathlib import Path

import numpy as np

from tinyner.config import CONFIGS
from tinyner.data import prepare, read_jsonl
from tinyner.decode import viterbi
from tinyner.features import encode_word
from tinyner.metrics import Metrics
from tinyner.schema import (
    LABEL_ID,
    LABELS,
    allowed_labels,
    spans_from_tags,
    tags_from_spans,
    tokenize,
)


class TestCore(unittest.TestCase):
    def test_unicode_offsets(self):
        text = "Éka tinggal di Jakarta."
        spans = [
            {"start": 0, "end": 3, "type": "PERSON"},
            {"start": 15, "end": 22, "type": "LOCATION"},
        ]
        # Derive exact offset, including Unicode character preceding entity.
        spans[1]["start"] = text.index("Jakarta")
        spans[1]["end"] = spans[1]["start"] + 7
        t, tags = tags_from_spans(text, spans)
        self.assertEqual([e.text for e in spans_from_tags(text, t, tags)], ["Éka", "Jakarta"])

    def test_partial(self):
        a = allowed_labels(["O"], ["PERSON"])[0]
        self.assertFalse(a[LABEL_ID["B-PERSON"]])
        self.assertTrue(a[LABEL_ID["B-EMAIL"]])

    def test_features(self):
        for c in CONFIGS.values():
            b, g = encode_word("José", c)
            self.assertEqual(len(b), c.byte_length)
            self.assertEqual(len(g), c.ngram_length)
            self.assertTrue(all(0 <= i < c.buckets for i in g))
            self.assertEqual((b, g), encode_word("José", c))

    def test_crf_constraints(self):
        k = len(LABELS)
        e = np.zeros((2, k))
        e[0, LABEL_ID["I-PERSON"]] = 100
        e[0, LABEL_ID["B-PERSON"]] = 10
        e[1, LABEL_ID["I-PERSON"]] = 10
        self.assertEqual(
            viterbi(e, np.zeros(k), np.zeros(k), np.zeros((k, k))), ["B-PERSON", "I-PERSON"]
        )

    def test_prepare(self):
        with tempfile.TemporaryDirectory() as d:
            prepare(d, 200, False)
            seen = set()
            for split in ("train", "validation", "test"):
                rows = list(read_jsonl(Path(d) / f"{split}.jsonl"))
                self.assertTrue(rows)
                for r in rows:
                    self.assertNotIn(r["text"].casefold(), seen)
                    seen.add(r["text"].casefold())
                    tokens, tags = tags_from_spans(r["text"], r["spans"])
                    self.assertEqual(len(spans_from_tags(r["text"], tokens, tags)), len(r["spans"]))

    def test_metrics_partial(self):
        t = "Bintang email"
        tok = tokenize(t)
        m = Metrics()
        m.update(
            spans_from_tags(t, tok, ["B-PERSON", "B-EMAIL"]),
            {
                "text": t,
                "spans": [{"start": 0, "end": 7, "type": "PERSON"}],
                "annotated_types": ["PERSON"],
            },
        )
        self.assertEqual(m.result()["all"]["all"]["f1"], 1)


if __name__ == "__main__":
    unittest.main()
