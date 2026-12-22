# TinyNER

**Compact, bilingual named entity recognition and PII detection for on-device inference.**

TinyNER is an experimental, custom neural NER family for English and Indonesian. It uses a byte-and-subword convolutional encoder, lightweight local attention and constrained CRF decoding rather than a pretrained transformer at inference. Train with PyTorch Lightning; deploy with ONNX Runtime.

[Models](#model-family) · [Quick start](#quick-start) · [Architecture](#architecture) · [Training](#training) · [Evaluation](#evaluation) · [Model card](MODEL_CARD.md)

> **Research preview (v3).** The exported weights are usable offline, but real-world accuracy, native phone integration and Apple Silicon performance are not yet validated. Do not use TinyNER as the sole control for sensitive-data redaction or compliance.

## Model family

All variants detect the same 24 entity types and share the same preprocessing and decoding. Start with Small for constrained devices or Base when recall matters.

| Model | Parameters | INT8 bundle¹ | Full test F1 | Context test F1 | CPU p50² |
|---|---:|---:|---:|---:|---:|
| [Nano](release-v3/nano/) | 73,476 | 100.1 KiB | 70.56% | 81.70% | 2.83 ms |
| [Small](release-v3/small/) | 288,164 | 315.3 KiB | 75.72% | 81.68% | 3.55 ms |
| [Base](release-v3/base/) | 1,436,316 | 1.41 MiB | 81.74% | 84.35% | 5.01 ms |

¹ INT8 ONNX encoder, CRF and manifest; excludes runtime and FP32 reference. INT8 refers to stored weights, not fully integer execution. ² Measured on AMD EPYC, one ONNX thread, 128 tokens, 100 warm repeats. These are not Apple Silicon or mobile measurements.

## Quick start

Requirements: Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/). No teacher, PyTorch, GPU or network connection is needed during inference after installation.

```bash
git clone https://github.com/bpradana/TinyNER.git
cd TinyNER
uv sync --locked --extra edge
uv run --no-sync tinyner infer release-v3/base "Rizky Pratama bekerja di PT Nusantara Digital dan akan menghadiri konferensi teknologi di Bandung pada 12 Januari 2027."
```

Actual Base INT8 extraction for the example:

| Entity | Type |
|---|---|
| Rizky Pratama | PERSON |
| PT Nusantara Digital | ORGANIZATION |
| Bandung | LOCATION |
| 12 Januari 2027 | DATE |

### Python API

```python
from tinyner.runtime import Runtime

ner = Runtime("release-v3/base", precision="int8", threads=1)
for entity in ner.extract("Please contact Emma Wilson at emma.wilson@example.org."):
    print(entity.type, entity.text, entity.start, entity.end)

# Validate recall independently before using redaction.
print(ner.redact("Email saya user@example.com", types={"EMAIL"}))
```

Reuse the Runtime instance across requests. Offsets are zero-based Python Unicode code points, start inclusive, end exclusive, not UTF-8 byte or UTF-16 indices. Convert accordingly in Swift, JavaScript or Go. Long texts are processed with overlapping windows and a global CRF decode. Empty input returns an empty list.

### Entity types

- **General:** PERSON, ORGANIZATION, LOCATION, PRODUCT, EVENT, LANGUAGE, DATE, TIME, MONEY, PERCENT, QUANTITY, DURATION.
- **PII:** EMAIL, PHONE, ADDRESS, NIK, NPWP, PASSPORT, DRIVER_LICENSE, BANK_ACCOUNT, CREDIT_CARD, IP_ADDRESS, DATE_OF_BIRTH, USERNAME.

These are semantic labels, not identity or checksum validation. The schema is flat and does not represent overlapping or nested entities.

## Architecture

```mermaid
flowchart TD
    A[Unicode tokenization] --> B[UTF-8 byte CNN]
    A --> C[Hashed Unicode n-grams]
    B --> D[Feature fusion]
    C --> D
    D --> E[Dilated depthwise-separable CNN]
    E --> F[Low-rank local attention]
    F --> G[49 BIO emissions]
    G --> H[Constrained Viterbi CRF]
    H --> I[Typed spans and original offsets]
```

Byte-level embeddings capture morphology and identifier patterns without a large vocabulary. Hashed n-grams add learned subword features. Dilated convolutions capture surrounding tokens, while v3's bidirectional attention adds a 16-token radius for context-sensitive disambiguation. The CRF enforces legal BIO transitions. Knowledge distillation and partial-label loss are training-only; the teacher is not shipped.

Each model directory contains `encoder.int8.onnx`, `encoder.fp32.onnx`, `crf.npz`, `manifest.json`, metrics and (for v3) saved regression predictions. The ONNX graph produces token emissions; the tokenizer, feature hashing and CRF are implemented in the Python runtime, so loading the graph alone is not sufficient. Native iOS/Android bindings are future work.

## Evaluation

V3 introduces contextual examples and explicit hard negatives to reduce false positives. Results below are measured on 1,050 new contextual test examples, including 150 entity-free documents.

| Variant | V2 F1 | V3 F1 | V2 → V3 false entities on negatives | V3 negative docs flagged |
|---|---:|---:|---:|---:|
| Nano | 47.43% | 81.70% | 497 → 87 | 75/150 |
| Small | 50.80% | 81.68% | 453 → 1 | 1/150 |
| Base | 63.00% | 84.35% | 453 → 0 | 0/150 |

| Variant | WikiANN F1 | OpenPII F1 | Manual challenge F1 | CPU p95 |
|---|---:|---:|---:|---:|
| Nano | 55.73% | 62.28% | 65.91% | 3.43 ms |
| Small | 60.27% | 74.84% | 68.82% | 5.19 ms |
| Base | 68.51% | 84.64% | 86.02% | 9.06 ms |

All scores use exact-span match, micro F1 and INT8 inference. The complete V3 test has 5,332 records; the manual challenge has 24. Context test data is synthetic, and the older test component was previously evaluated. One seed, not a controlled ablation. Zero observed errors on 150 negatives is not evidence of zero production false positives. See [V3 report](V3.md), [V2 report](V2.md), [pilot report](PILOT.md) and the machine-readable per-model artifacts.

## Training

Install the training dependencies on Linux or macOS:

```bash
uv sync --locked --extra train
uv run --no-sync python -m unittest discover -s tests -v
```

For a fresh, small pipeline smoke test:

```bash
uv run --no-sync tinyner prepare --synthetic 500
uv run --no-sync tinyner train nano --epochs 1 --batch-size 8 --device cpu
uv run --no-sync tinyner export runs/nano/best.ckpt --output models/nano
uv run --no-sync tinyner infer models/nano "Bintang bekerja di Jakarta."
```

For full staged training in order (run in a clean workspace; back up published release directories because export scripts overwrite them):

```bash
./run-cpu-pilot.sh
DEVICE=auto TEACHER_DEVICE=cpu ./run-v2.sh
for variant in nano small base; do
  ./run-polish-v2.sh "$variant"
done
DEVICE=auto TEACHER_DEVICE=cpu ./run-v3.sh
```

V3 requires the V2 polish checkpoints in `runs/v2/<variant>-polish/best.ckpt`. Source data and teacher caches are recreated; public dataset and teacher downloads require internet. These scripts are a retraining recipe, not a guarantee of bit-identical checkpoints. The published runs used bounded CPU experiments and checkpoint selection; see the reports for exact details. On an Apple M1 Pro, use the native arm64 Python and `--device mps` where supported; CPU fallback and lower batch sizes may be needed. Actual training was completed on AMD EPYC CPU, not Apple Silicon.

### Custom labeled data

Supply UTF-8 JSONL records with non-overlapping token-aligned spans. For partially labeled datasets, specify which entity types are exhaustively annotated.

```json
{"text":"Maya bekerja di Jakarta.","spans":[{"start":0,"end":4,"type":"PERSON"},{"start":16,"end":23,"type":"LOCATION"}],"annotated_types":["PERSON","LOCATION"],"language":"id","source":"custom"}
```

```bash
uv run tinyner prepare --public --extra my_train.jsonl
uv run tinyner evaluate release-v3/base --data independent_reviewed_test.jsonl --precision int8
uv run tinyner benchmark release-v3/base --precision int8
```

Unannotated classes are marginalized rather than forced to O. Split by source and avoid duplicate text, template or identifier leakage. Records over 256 tokens are skipped during preparation; pre-segment larger annotated records. Training uses WikiANN, OpenPII and synthetic data, and V2/V3 use a multilingual DistilBERT teacher. Consult [V2.md](V2.md) for upstream attribution and terms; do not expose customer PII or redistribute source datasets without permission.

## Repository layout

| Path | Purpose |
|---|---|
| `src/tinyner/` | Neural models, training, distillation, preprocessing, ONNX export and runtime |
| `configs/` | Student configurations |
| `release-v3/` | Current trained models, manifests and evaluations |
| `release-v2/`, `release/` | Historical exported models |
| `evaluation/` | Evaluation scripts and diagnostic fixtures |
| `tests/` | Automated tests |
| `run-*.sh` | Training and export recipes |

Downloaded datasets, transient training runs, checkpoints and virtual environments are not committed.

## Limitations and contributions

See the [model card](MODEL_CARD.md) before deploying. Contributions should include tests and measured regression results, especially for general NER, Indonesian PII, Unicode offsets and negative-only text. Do not submit real personal information in issues or test fixtures.

No software or weight license has been specified by the maintainer yet. Public visibility does not automatically grant redistribution rights; upstream dataset/model terms still apply.
