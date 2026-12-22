"""TinyNER: context adapter, hard negative supervision, old teacher logits and balanced replay."""

import argparse
import json
import random
from pathlib import Path

import lightning.pytorch as L
import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

from .batch import collate
from .config import CONFIGS
from .schema import LABELS
from .student import BucketSampler, CachedRecords, TokenSupervisedStudent
from .training import accelerator, file_sha


def score(report):
    sources = report["source"]
    context_scores = [
        metrics for source, metrics in sources.items() if source.startswith("context_")
    ]
    negatives = sources["hard_negative"]
    tp = sum(x["tp"] for x in context_scores)
    fp = sum(x["fp"] for x in context_scores) + negatives["fp"]
    fn = sum(x["fn"] for x in context_scores)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f075 = 1.5625 * precision * recall / max(1e-9, 0.5625 * precision + recall)
    corpus_f1 = (
        0.50 * sources["wikiann"]["f1"]
        + 0.35 * sources["openpii"]["f1"]
        + 0.15 * sources["diverse_synthetic"]["f1"]
    )
    return 0.55 * corpus_f1 + 0.45 * f075, {
        "precision": precision,
        "recall": recall,
        "f075": f075,
        "f1": 2 * precision * recall / max(1e-9, precision + recall),
        "negative_fp": negatives["fp"],
        "old_selection": corpus_f1,
    }


class MixedRecords(CachedRecords):
    def __init__(self, path, cfg, teacher=None):
        super().__init__(path, cfg, None)
        self.teacher_logits = np.load(teacher, mmap_mode="r") if teacher else None

    def __getitem__(self, i):
        if i not in self.cache and len(self.cache) >= 4096:
            self.cache.pop(next(iter(self.cache)))
        record = dict(super().__getitem__(i))
        if self.teacher_logits is not None:
            length = len(record["labels"])
            record["teacher"] = (
                self.teacher_logits[i, :length]
                if i < len(self.teacher_logits)
                else np.full((length, len(LABELS)), np.nan, dtype=np.float16)
            )
        return record


class ReplaySampler(BucketSampler):
    def __init__(self, ds, batch_size, limit):
        super().__init__(ds, batch_size, True)
        self.max_records = limit
        self.context = [
            i
            for i, r in enumerate(ds.rows)
            if r["source"].startswith("context_") or r["source"] == "hard_negative"
        ]
        context = set(self.context)
        self.corpus = [i for i in self.indices if i not in context]

    def __iter__(self):
        rng = random.Random(123 + self.epoch)
        self.epoch += 1
        context = list(self.context)
        corpus = list(self.corpus)
        rng.shuffle(context)
        rng.shuffle(corpus)
        context_count = min(len(context), int(self.max_records * 0.40))
        indices = context[:context_count] + corpus[: self.max_records - context_count]
        rng.shuffle(indices)
        batches = []
        pool_size = self.batch_size * 24
        for j in range(0, len(indices), pool_size):
            chunk = sorted(indices[j : j + pool_size], key=self.dataset.lengths.__getitem__)
            batches.extend(
                chunk[k : k + self.batch_size] for k in range(0, len(chunk), self.batch_size)
            )
        rng.shuffle(batches)
        yield from batches


class ContextStudent(TokenSupervisedStudent):
    def loss(self, batch, logits):
        loss = super().loss(batch, logits)
        # Extra negative supervision only where O is explicitly annotated.
        annotated_negative = (
            batch["mask"] & batch["allowed"][:, :, 0] & (batch["allowed"].sum(-1) == 1)
        )
        context_rows = torch.tensor(
            [
                x["row"]["source"].startswith("context_") or x["row"]["source"] == "hard_negative"
                for x in batch["rows"]
            ],
            device=logits.device,
        ).unsqueeze(1)
        valid = annotated_negative & context_rows
        # Margin on O vs any entity; restrict to difficult negatives via softplus.
        margin = torch.logsumexp(logits[:, :, 1:].float(), -1) - logits[:, :, 0].float()
        penalty = F.softplus(margin + 0.4)
        return loss + 0.25 * (penalty * valid).sum() / valid.sum().clamp(min=1)

    def on_validation_epoch_end(self):
        report = self.meter.result()
        selection, details = score(report)
        self.log("val_selection", selection, prog_bar=True)
        self.log("val_f1", report["all"]["all"]["f1"])
        print(
            "VALIDATION",
            json.dumps(
                {
                    "epoch": self.current_epoch,
                    "selection": selection,
                    "context_rows": details,
                    "source": report["source"],
                }
            ),
            flush=True,
        )


def validate_teacher(path: str) -> None:
    """Teacher logits correspond to the original corpus prefix, in exact row order."""
    from .data import read_jsonl

    corpus = Path("data/corpus/train.jsonl")
    metadata = json.loads(Path(path + ".json").read_text())
    if metadata["train_sha256"] != file_sha(corpus) or metadata["labels"] != list(LABELS):
        raise ValueError("Teacher cache does not match corpus or label schema")

    training = iter(read_jsonl("data/context/train.jsonl"))
    if any(row != next(training, None) for row in read_jsonl(corpus)):
        raise ValueError("Training rows do not align with teacher logits")


def run(variant, epochs, limit, batch, device, lr, teacher, resume=False, init=None):
    L.seed_everything(643, workers=True)
    cfg = CONFIGS[variant]
    output = Path("runs/context") / variant
    output.mkdir(parents=True, exist_ok=True)
    if teacher:
        validate_teacher(teacher)
    training_data = MixedRecords("data/context/train.jsonl", cfg, teacher)
    validation_data = CachedRecords("data/context/validation.jsonl", cfg)
    model = ContextStudent(variant, lr=lr, distill_weight=0.12, temperature=2.0)
    if init:
        initial = torch.load(init, weights_only=True, map_location="cpu")
        missing, unexpected = model.load_state_dict(initial["state_dict"], strict=False)
        if unexpected or any(not k.startswith("model.encoder.context.") for k in missing):
            raise ValueError("Incompatible initialization checkpoint")
    sampler = ReplaySampler(training_data, batch, limit)
    if resume:
        last = torch.load(output / "last.ckpt", map_location="cpu", weights_only=False)
        sampler.epoch = int(last["epoch"]) + 1
        del last
    train_loader = DataLoader(
        training_data, batch_sampler=sampler, collate_fn=collate, num_workers=0
    )
    validation_loader = DataLoader(
        validation_data,
        batch_sampler=BucketSampler(validation_data, batch, False),
        collate_fn=collate,
        num_workers=0,
    )
    checkpoint = ModelCheckpoint(
        dirpath=output,
        filename="best",
        monitor="val_selection",
        mode="max",
        save_top_k=1,
        save_last=True,
    )
    trainer = L.Trainer(
        accelerator=accelerator(device),
        devices=1,
        precision="32-true",
        max_epochs=epochs,
        callbacks=[
            checkpoint,
            EarlyStopping(monitor="val_selection", mode="max", patience=3, min_delta=0.002),
        ],
        gradient_clip_val=1.0,
        default_root_dir=output,
        log_every_n_steps=20,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(
        model,
        train_loader,
        validation_loader,
        ckpt_path=str(output / "last.ckpt") if resume else None,
    )
    print("BEST", checkpoint.best_model_path, float(checkpoint.best_model_score), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("nano", "small", "base"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--limit", type=int, default=16000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--lr", type=float, default=0.00055)
    parser.add_argument("--teacher", default="runs/corpus/teacher/teacher.npy")
    parser.add_argument("--init")
    parser.add_argument("--resume", action="store_true")
    run(**vars(parser.parse_args()))
