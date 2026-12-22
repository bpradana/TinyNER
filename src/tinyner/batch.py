import numpy as np
import torch
from torch.utils.data import Dataset

from .data import read_jsonl
from .features import encode_tokens
from .schema import LABEL_ID, LABELS, TYPES, allowed_labels, tags_from_spans


class Records(Dataset):
    def __init__(self, path, cfg, logits_path=None):
        self.rows = list(read_jsonl(path))
        self.cfg = cfg
        self.teacher = np.load(logits_path, mmap_mode="r") if logits_path else None
        if self.teacher is not None and self.teacher.shape != (
            len(self.rows),
            cfg.max_tokens,
            len(LABELS),
        ):
            raise ValueError("Teacher cache does not match rows or schema")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        toks, tags = tags_from_spans(row["text"], row["spans"])
        if not 0 < len(toks) <= self.cfg.max_tokens:
            raise ValueError("Invalid sequence length")
        b, g = encode_tokens(toks, self.cfg)
        return {
            "bytes": b,
            "grams": g,
            "allowed": np.asarray(allowed_labels(tags, row.get("annotated_types", TYPES))),
            "labels": np.asarray([LABEL_ID[t] for t in tags]),
            "tokens": [t.text for t in toks],
            "row": row,
            "index": i,
            "teacher": None if self.teacher is None else self.teacher[i, : len(toks)],
        }


def collate(rows):
    n = len(rows)
    t = max(len(r["labels"]) for r in rows)
    b = torch.zeros((n, t, rows[0]["bytes"].shape[1]), dtype=torch.long)
    g = torch.zeros((n, t, rows[0]["grams"].shape[1]), dtype=torch.long)
    mask = torch.zeros((n, t), dtype=torch.bool)
    allow = torch.ones((n, t, len(LABELS)), dtype=torch.bool)
    labels = torch.zeros((n, t), dtype=torch.long)
    teacher = (
        torch.full((n, t, len(LABELS)), float("nan")) if rows[0]["teacher"] is not None else None
    )
    for i, r in enumerate(rows):
        k = len(r["labels"])
        b[i, :k] = torch.from_numpy(r["bytes"])
        g[i, :k] = torch.from_numpy(r["grams"])
        mask[i, :k] = True
        allow[i, :k] = torch.from_numpy(r["allowed"])
        labels[i, :k] = torch.from_numpy(r["labels"])
        if teacher is not None:
            teacher[i, :k] = torch.from_numpy(np.array(r["teacher"], dtype=np.float32))
    return {
        "bytes": b,
        "grams": g,
        "mask": mask,
        "allowed": allow,
        "labels": labels,
        "teacher": teacher,
        "rows": rows,
    }
