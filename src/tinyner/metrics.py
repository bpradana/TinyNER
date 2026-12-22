from collections import defaultdict

from .schema import TYPES


class Metrics:
    def __init__(self):
        self.counts = defaultdict(lambda: [0, 0, 0])

    def update(self, predicted, row):
        types = set(row.get("annotated_types", TYPES))
        p = {(e.start, e.end, e.type) for e in predicted if e.type in types}
        g = {(e["start"], e["end"], e["type"]) for e in row["spans"]}
        for k in types:
            tp = sum(x[2] == k for x in p & g)
            fp = sum(x[2] == k for x in p - g)
            fn = sum(x[2] == k for x in g - p)
            for key in (
                ("all", "all"),
                ("language", row.get("language", "unknown")),
                ("source", row.get("source", "unknown")),
                (
                    "source_language",
                    row.get("source", "unknown") + "/" + row.get("language", "unknown"),
                ),
                ("entity", k),
            ):
                c = self.counts[key]
                c[0] += tp
                c[1] += fp
                c[2] += fn

    def result(self):
        out = {}
        for (group, key), (tp, fp, fn) in sorted(self.counts.items()):
            p = tp / max(1, tp + fp)
            r = tp / max(1, tp + fn)
            out.setdefault(group, {})[key] = {
                "precision": p,
                "recall": r,
                "f1": 2 * p * r / max(1e-12, p + r),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "support": tp + fn,
            }
        return out
