import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import json
from pathlib import Path

import lightning.pytorch as L
import numpy as np
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .batch import Records, collate
from .config import CONFIGS
from .schema import LABELS
from .training import accelerator, file_sha, loader


class TeacherBatch:
    def __init__(self, name):
        self.tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)

    def __call__(self, rows):
        out = collate(rows)
        enc = self.tokenizer(
            [r["tokens"] for r in rows],
            is_split_into_words=True,
            truncation=True,
            max_length=512,
            padding=True,
            return_tensors="pt",
        )
        positions = torch.full(out["mask"].shape, -1, dtype=torch.long)
        for i in range(len(rows)):
            for j, w in enumerate(enc.word_ids(batch_index=i)):
                if w is not None and positions[i, w] < 0:
                    positions[i, w] = j
        out["positions"] = positions
        out["input_ids"] = enc["input_ids"]
        out["attention_mask"] = enc["attention_mask"]
        return out


class Teacher(L.LightningModule):
    def __init__(self, name="FacebookAI/xlm-roberta-base", lr=3e-5, freeze=True):
        super().__init__()
        self.save_hyperparameters()
        self.model = AutoModelForTokenClassification.from_pretrained(
            name,
            num_labels=len(LABELS),
            id2label=dict(enumerate(LABELS)),
            label2id={x: i for i, x in enumerate(LABELS)},
        )
        if freeze:
            for p in self.model.base_model.parameters():
                p.requires_grad = False

    def forward(self, b):
        if self.hparams.freeze:
            self.model.base_model.eval()
        logits = self.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        pos = b["positions"].clamp(min=0)
        return logits.gather(1, pos.unsqueeze(-1).expand(-1, -1, len(LABELS)))

    def loss(self, b):
        logits = self(b).float()
        valid = (b["positions"] >= 0) & b["mask"]
        loss = torch.logsumexp(logits, dim=-1) - torch.logsumexp(
            logits.masked_fill(~b["allowed"], -10000.0), dim=-1
        )
        return (loss * valid).sum() / valid.sum().clamp(min=1)

    def training_step(self, b, i):
        loss = self.loss(b)
        self.log("train_loss", loss, batch_size=len(b["rows"]))
        return loss

    def validation_step(self, b, i):
        self.log("val_loss", self.loss(b), batch_size=len(b["rows"]))

    def configure_optimizers(self):
        return torch.optim.AdamW(
            (p for p in self.parameters() if p.requires_grad), lr=self.hparams.lr
        )


def train_teacher(data, output, epochs, batch_size, device, name, freeze=True):
    L.seed_everything(123, workers=True)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    cfg = CONFIGS["small"]
    collator = TeacherBatch(name)
    tr = Records(Path(data) / "train.jsonl", cfg)
    va = Records(Path(data) / "validation.jsonl", cfg)
    cb = ModelCheckpoint(
        dirpath=out, filename="teacher", monitor="val_loss", mode="min", save_last=True
    )
    model = Teacher(name, lr=3e-4 if freeze else 3e-5, freeze=freeze)
    trainer = L.Trainer(
        accelerator=accelerator(device),
        devices=1,
        precision="32-true",
        max_epochs=epochs,
        callbacks=[cb],
        gradient_clip_val=1.0,
        default_root_dir=out,
    )
    trainer.fit(
        model, loader(tr, batch_size, True, collator), loader(va, batch_size, False, collator)
    )
    return cb.best_model_path


def cache_teacher(checkpoint, data, output, batch_size, device):
    model = Teacher.load_from_checkpoint(checkpoint, map_location="cpu").eval()
    dev = torch.device(accelerator(device))
    model.to(dev)
    source = Path(data) / "train.jsonl"
    cfg = CONFIGS["small"]
    ds = Records(source, cfg)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = np.lib.format.open_memmap(
        out, mode="w+", dtype=np.float16, shape=(len(ds), cfg.max_tokens, len(LABELS))
    )
    cache[:] = np.nan
    with torch.inference_mode():
        for b in loader(ds, batch_size, False, TeacherBatch(model.hparams.name)):
            moves = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in b.items()}
            scores = model(moves).float().cpu().numpy()
            for i, r in enumerate(b["rows"]):
                valid = b["positions"][i].numpy() >= 0
                cache[r["index"], : len(valid)][valid] = scores[i, valid].astype(np.float16)
    cache.flush()
    Path(str(out) + ".json").write_text(
        json.dumps(
            {
                "train_sha256": file_sha(source),
                "labels": list(LABELS),
                "teacher_checkpoint": str(checkpoint),
            },
            indent=2,
        )
    )
    return str(out)
