# Training and export

Use Python 3.12 in a fresh checkout. Run commands from the repository root.

## Offline smoke test

After dependency installation, this checks the training pipeline using fictional data on CPU.

```bash
uv sync --locked --extra train
uv run --no-sync tinyner prepare --synthetic 100
uv run --no-sync tinyner train nano --epochs 1 --device cpu
uv run --no-sync tinyner export runs/nano/best.ckpt --output models/nano
uv run --no-sync tinyner infer models/nano "Maya bekerja di Jakarta."
```

The smoke model is only useful for testing. Use a fresh output directory for subsequent training or supply a matching checkpoint with `--resume`.

## Custom annotations

Pass `--extra records.jsonl` to `tinyner prepare` for additional training records. Each UTF-8 line should contain one object.

```json
{"text":"Maya bekerja di Jakarta.","spans":[{"start":0,"end":4,"type":"PERSON"},{"start":16,"end":23,"type":"LOCATION"}],"annotated_types":["PERSON","LOCATION"],"language":"id","source":"custom"}
```

Count Unicode code points from zero and exclude the end offset. Spans must align to token boundaries and cannot overlap. List every exhaustively annotated type. Omitting the list marks all 24 types as annotated. Split documents longer than 256 tokens before preparation.

## Context training

```bash
uv run --no-sync python -m evaluation.reproduce --device cpu --epochs 5
```

This downloads WikiANN, OpenPII and multilingual DistilBERT, prepares the corpus and teacher cache, then trains each variant sequentially. It writes logs, checkpoints, evaluation results and ONNX bundles under `runs/context/`. Check the [upstream terms](../NOTICES.md) before downloading. Allow substantial disk space and CPU time.

The public recipe starts from random weights. The published experiment used private initialization checkpoints. Exact reproduction of its metrics requires these checkpoints and matching data snapshots. To initialize an individual model after data and cache preparation, pass `--init PATH` to `python -m tinyner.train_context nano`. Only load trusted checkpoints.

For a fixed 128-token benchmark, run `uv run --no-sync python -m evaluation.benchmark models/nano`. This writes benchmark.json into the specified bundle. To package public files and an INT8-only archive, run `uv run --no-sync python -m evaluation.package_context`.
