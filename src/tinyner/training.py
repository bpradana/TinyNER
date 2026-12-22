import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import hashlib
import json
from pathlib import Path

import lightning.pytorch as L
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

from .batch import Records, collate
from .config import CONFIGS
from .decode import viterbi
from .metrics import Metrics
from .model import TinyNER
from .schema import LABELS, spans_from_tags, tokenize


def accelerator(name):
    if name != "auto":
        return name
    return (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def loader(dataset, batch_size, shuffle=False, collator=collate):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collator, num_workers=0
    )


class Student(L.LightningModule):
    def __init__(self, variant, lr=0.001, distill_weight=0.35, temperature=2.0):
        super().__init__()
        self.save_hyperparameters()
        self.model = TinyNER(CONFIGS[variant])
        self.meter = Metrics()

    def forward(self, batch):
        return self.model.encoder(batch["bytes"], batch["grams"], batch["mask"])

    def supervised_loss(self, batch, logits):
        return self.model.crf(logits, batch["mask"], batch["allowed"])

    def loss(self, batch, logits):
        supervised = self.supervised_loss(batch, logits)
        teacher = batch["teacher"]
        if teacher is None:
            return supervised
        valid = batch["mask"] & torch.isfinite(teacher).all(dim=-1)
        # A teacher cannot contradict the known gold or partial-label constraints.
        temperature = self.hparams.temperature
        teacher_scores = teacher.nan_to_num()
        valid = valid & batch["allowed"].gather(
            -1, teacher_scores.argmax(dim=-1, keepdim=True)
        ).squeeze(-1)
        target = (teacher_scores / temperature).softmax(dim=-1)
        kl = F.kl_div(
            F.log_softmax(logits.float() / temperature, dim=-1), target, reduction="none"
        ).sum(-1)
        distillation = (kl * valid).sum() / valid.sum().clamp(min=1) * temperature**2
        return supervised + self.hparams.distill_weight * distillation

    def training_step(self, batch, batch_idx):
        loss = self.loss(batch, self(batch))
        self.log("train_loss", loss, batch_size=len(batch["rows"]))
        return loss

    def on_validation_epoch_start(self):
        self.meter = Metrics()

    def validation_step(self, batch, batch_idx):
        logits = self(batch)
        self.log("val_loss", self.loss(batch, logits), batch_size=len(batch["rows"]))
        crf = self.model.crf
        emissions = logits.detach().cpu().numpy()
        params = [v.detach().cpu().numpy() for v in (crf.start, crf.end, crf.transitions)]
        for row, scores in zip(batch["rows"], emissions, strict=True):
            record = row["row"]
            tokens = tokenize(record["text"])
            tags = viterbi(scores[: len(tokens)], *params)
            self.meter.update(spans_from_tags(record["text"], tokens, tags), record)

    def on_validation_epoch_end(self):
        result = self.meter.result()
        self.log("val_f1", result.get("all", {}).get("all", {}).get("f1", 0.0))

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=0.01)


def train(variant, data, output, epochs, batch_size, device, teacher=None, seed=123, resume=None):
    L.seed_everything(seed, workers=True)
    path = Path(data)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cfg = CONFIGS[variant]
    if teacher:
        meta = json.loads(Path(str(teacher) + ".json").read_text())
        if meta["train_sha256"] != file_sha(path / "train.jsonl") or meta["labels"] != list(LABELS):
            raise ValueError("Teacher cache schema or dataset mismatch")
    tr = Records(path / "train.jsonl", cfg, teacher)
    va = Records(path / "validation.jsonl", cfg)
    model = Student(variant)
    cb = ModelCheckpoint(
        dirpath=output, filename="best", monitor="val_f1", mode="max", save_last=True, save_top_k=1
    )
    trainer = L.Trainer(
        accelerator=accelerator(device),
        devices=1,
        max_epochs=epochs,
        callbacks=[cb, EarlyStopping(monitor="val_f1", mode="max", patience=5)],
        default_root_dir=output,
        precision="32-true",
        gradient_clip_val=1.0,
        log_every_n_steps=10,
        enable_progress_bar=True,
    )
    trainer.fit(model, loader(tr, batch_size, True), loader(va, batch_size), ckpt_path=resume)
    return cb.best_model_path
