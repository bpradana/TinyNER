"""CPU-friendly pretrained teacher: cache frozen contextual features once, fit a small head, distil logits."""

import argparse
import collections
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .data import read_jsonl
from .decode import viterbi
from .metrics import Metrics
from .schema import LABELS, TYPES, allowed_labels, spans_from_tags, tags_from_spans
from .training import accelerator, file_sha

NAME = "distilbert/distilbert-base-multilingual-cased"


def choose(rows, n, seed):
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["source"], r["language"])].append(i)
    for g in groups.values():
        rng.shuffle(g)
    selected = []
    # Round-robin coverage keeps small Indonesian PII source represented.
    while len(selected) < min(n, len(rows)):
        for g in groups.values():
            if g and len(selected) < n:
                selected.append(g.pop())
    return selected


def make_features(rows, indices, enc, tok, batch_size=48):
    records = []
    for i in indices:
        r = rows[i]
        words, tags = tags_from_spans(r["text"], r["spans"])
        records.append((i, r, words, tags))
    records.sort(key=lambda x: len(x[2]))
    features = []
    allows = []
    spans = []
    pos = 0
    t0 = time.time()
    with torch.inference_mode():
        for j in range(0, len(records), batch_size):
            rr = records[j : j + batch_size]
            packed = tok(
                [[w.text for w in r[2]] for r in rr],
                is_split_into_words=True,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            device = next(enc.parameters()).device
            y = enc(
                input_ids=packed["input_ids"].to(device),
                attention_mask=packed["attention_mask"].to(device),
            ).last_hidden_state.cpu()
            for k, (i, r, words, tags) in enumerate(rr):
                seen = {}
                ids = packed.word_ids(batch_index=k)
                for p, w in enumerate(ids):
                    if w is not None and w not in seen:
                        seen[w] = p
                valid = sorted(seen)
                n = len(valid)
                if not n:
                    continue
                xx = y[k, [seen[w] for w in valid]].float().numpy().astype(np.float16)
                aa = np.asarray(allowed_labels(tags, r.get("annotated_types", TYPES)))[valid]
                features.append(xx)
                allows.append(aa)
                spans.append((i, r, words, valid, pos, pos + n))
                pos += n
            if j // batch_size % 10 == 0:
                print(
                    f"features {j + len(rr)}/{len(records)} elapsed {time.time() - t0:.1f}s",
                    flush=True,
                )
    return np.concatenate(features), np.concatenate(allows), spans


def train_teacher_cache(
    data="data/corpus", output="runs/corpus/teacher", n=8000, val_n=1000, device="cpu"
):
    torch.set_num_threads(3)
    torch.manual_seed(123)
    data = Path(data)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    tr = list(read_jsonl(data / "train.jsonl"))
    va = list(read_jsonl(data / "validation.jsonl"))
    tok = AutoTokenizer.from_pretrained(NAME, use_fast=True)
    model = AutoModel.from_pretrained(NAME).eval().to(accelerator(device))
    tx, ta, ts = make_features(tr, choose(tr, n, 83), model, tok)
    vx, _va_allowed, vs = make_features(va, choose(va, val_n, 84), model, tok)
    del model
    print("features ready", tx.shape, vx.shape, flush=True)
    head = nn.Sequential(
        nn.Linear(tx.shape[1], 192), nn.GELU(), nn.Dropout(0.1), nn.Linear(192, len(LABELS))
    )
    opt = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.02)
    x = torch.from_numpy(tx)
    a = torch.from_numpy(ta)
    vx_t = torch.from_numpy(vx)
    zeros = np.zeros(len(LABELS), np.float32)
    trans = np.zeros((len(LABELS), len(LABELS)), np.float32)
    best = -1.0
    beststate = None
    for epoch in range(12):
        head.train()
        losses = []
        for ids in torch.randperm(len(x)).split(2048):
            z = head(x[ids].float())
            aa = a[ids]
            loss = (
                torch.logsumexp(z, dim=-1) - torch.logsumexp(z.masked_fill(~aa, -10000), dim=-1)
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        head.eval()
        with torch.no_grad():
            pred = torch.cat([head(v.float()) for v in vx_t.split(4096)]).numpy()
        meter = Metrics()
        for _i, r, words, valid, lo, hi in vs:
            if len(valid) != len(words):
                continue
            tags = viterbi(pred[lo:hi], zeros, zeros, trans)
            meter.update(spans_from_tags(r["text"], words, tags), r)
        report = meter.result()
        f = report["all"]["all"]["f1"]
        print(
            f"teacher epoch={epoch + 1} loss={np.mean(losses):.4f} validation_f1={f:.4f}",
            flush=True,
        )
        if f > best:
            best = f
            beststate = {k: v.detach().clone() for k, v in head.state_dict().items()}
            (out / "validation.json").write_text(json.dumps(report, indent=2))
    head.load_state_dict(beststate)
    head.eval()
    torch.save(beststate, out / "head.pt")
    with torch.no_grad():
        pred = torch.cat([head(v.float()) for v in x.split(4096)]).numpy()
    cache = out / "teacher.npy"
    arr = np.lib.format.open_memmap(
        cache, mode="w+", dtype=np.float16, shape=(len(tr), 256, len(LABELS))
    )
    arr[:] = np.nan
    for i, _r, _words, valid, lo, hi in ts:
        scores = pred[lo:hi]
        confidence = torch.softmax(torch.from_numpy(scores), dim=-1).amax(-1).numpy()
        for p, j in enumerate(valid):
            if confidence[p] >= 0.35:
                arr[i, j] = scores[p].astype(np.float16)
    arr.flush()
    meta = {
        "train_sha256": file_sha(data / "train.jsonl"),
        "labels": list(LABELS),
        "teacher": NAME,
        "teacher_parameters": 134734080,
        "head": str(out / "head.pt"),
        "train_records": len(ts),
        "validation_records": len(vs),
        "validation_f1": best,
    }
    Path(str(cache) + ".json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/corpus")
    p.add_argument("--output", default="runs/corpus/teacher")
    p.add_argument("--n", type=int, default=8000)
    p.add_argument("--val-n", type=int, default=1000)
    p.add_argument("--device", default="cpu")
    train_teacher_cache(**vars(p.parse_args()))
