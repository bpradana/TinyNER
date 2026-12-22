"""Evaluate both generations with exact spans and negative-document false-positive rate."""

import argparse
import json
from pathlib import Path

from tinyner.data import read_jsonl
from tinyner.metrics import Metrics
from tinyner.runtime import Runtime


def evaluate(bundle, data, precision="int8", examples=False):
    model = Runtime(bundle, precision, threads=1)
    m = Metrics()
    negative = 0
    false_docs = 0
    negative_predictions = 0
    details = []
    for r in read_jsonl(data):
        pred = model.extract(r["text"])
        m.update(pred, r)
        if r["source"] == "hard_negative":
            negative += 1
            false_docs += bool(pred)
            negative_predictions += len(pred)
        if examples:
            from dataclasses import asdict

            details.append(
                {"input": r["text"], "gold": r["spans"], "predictions": [asdict(x) for x in pred]}
            )
    result = m.result()
    result["negative_documents"] = {
        "total": negative,
        "with_false_positive": false_docs,
        "entity_false_positives": negative_predictions,
        "false_positive_rate": false_docs / max(negative, 1),
    }
    s = result.get("source", {})
    hard = [x for k, x in s.items() if k.startswith("context_")]
    if hard:
        tp = sum(x["tp"] for x in hard)
        fp = sum(x["fp"] for x in hard) + negative_predictions
        fn = sum(x["fn"] for x in hard)
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        result["contextual"] = {
            "precision": p,
            "recall": r,
            "f1": 2 * p * r / max(p + r, 1e-12),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    if examples:
        result["examples"] = details
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bundle")
    p.add_argument("data")
    p.add_argument("--output", required=True)
    p.add_argument("--precision", default="int8")
    p.add_argument("--examples", action="store_true")
    a = p.parse_args()
    r = evaluate(a.bundle, a.data, a.precision, a.examples)
    Path(a.output).write_text(json.dumps(r, ensure_ascii=False, indent=2))
