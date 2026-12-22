"""Length-bucketed data loading and partial-label supervision."""

import math
import random

import numpy as np
import torch
from torch.utils.data import Sampler

from .batch import Records
from .schema import tokenize
from .training import Student


class CachedRecords(Records):
    def __init__(self, path, cfg, logits_path=None):
        super().__init__(path, cfg, logits_path)
        self.cache = {}
        self.lengths = [len(tokenize(r["text"])) for r in self.rows]

    def __getitem__(self, i):
        if i not in self.cache:
            record = super().__getitem__(i)
            # IDs fit in signed int16 for all three configurations; collate promotes to int64.
            record["bytes"] = record["bytes"].astype(np.int16)
            record["grams"] = record["grams"].astype(np.int16)
            record["labels"] = record["labels"].astype(np.int8)
            self.cache[i] = record
        return self.cache[i]


class BucketSampler(Sampler):
    def __init__(self, dataset, batch_size, train, max_records=None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.train = train
        self.epoch = 0
        self.indices = list(range(len(dataset)))
        self.max_records = max_records if train else None
        self.teacher_indices = []
        if train and self.max_records and dataset.teacher is not None:
            # Teacher-covered rows can still have low-confidence positions masked out.
            self.teacher_indices = [
                i
                for i, n in enumerate(dataset.lengths)
                if np.isfinite(dataset.teacher[i, :n, 0]).any()
            ]
        if train:
            self.indices.extend(
                i
                for i, r in enumerate(dataset.rows)
                if r["source"] == "openpii" and r["language"] == "id"
            )

    def __len__(self):
        return math.ceil(
            min(len(self.indices), self.max_records or len(self.indices)) / self.batch_size
        )

    def __iter__(self):
        rng = random.Random(123 + self.epoch)
        self.epoch += 1
        indices = list(self.indices)
        if self.train:
            rng.shuffle(indices)
            if self.max_records and len(indices) > self.max_records:
                # Use teacher examples preferentially and rotate the remaining supervised pool.
                priority = list(self.teacher_indices)
                rng.shuffle(priority)
                priority = priority[: int(self.max_records * 0.8)]
                seen = set(priority)
                rest = [i for i in indices if i not in seen]
                indices = priority + rest[: self.max_records - len(priority)]
                rng.shuffle(indices)
        batches = []
        # Sorting in large randomly shuffled pools reduces padding without permanently grouping records.
        pool = self.batch_size * 24 if self.train else len(indices)
        for p in range(0, len(indices), pool):
            chunk = sorted(indices[p : p + pool], key=self.dataset.lengths.__getitem__)
            batches.extend(
                chunk[j : j + self.batch_size] for j in range(0, len(chunk), self.batch_size)
            )
        if self.train:
            rng.shuffle(batches)
        yield from batches


class TokenSupervisedStudent(Student):
    """Combine sequence loss with token-level supervision over allowed labels."""

    def supervised_loss(self, batch, logits):
        mask, allowed = batch["mask"], batch["allowed"]
        token_count = mask.sum().clamp(min=1)
        sequence_loss = self.model.crf(logits, mask, allowed) * len(batch["rows"])
        scores = logits.float()
        allowed_scores = scores.masked_fill(~allowed, -10000)
        token_loss = torch.logsumexp(scores, -1) - torch.logsumexp(allowed_scores, -1)
        return (0.75 * sequence_loss + 0.25 * (token_loss * mask).sum()) / token_count

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=1, min_lr=1e-4
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_selection"},
        }
