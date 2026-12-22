# TinyNER

Experimental English + Indonesian general NER and PII detection, locally trained on Apple Silicon.
The three students share a byte CNN, hashed subword embeddings, residual depthwise-separable dilated convolutions and a BIO-constrained linear-chain CRF.

**Status:** experimental CPU-trained v3; context-focused successor to v2. See V3.md for new precision/recall and false-positive comparisons. See V2.md for expanded training, distillation experiments, selected checkpoints, measured results and limitations. See PILOT.md for the original baseline. Synthetic test scores alone must never be treated as real-world PII accuracy. The model can miss sensitive spans and is not a standalone compliance or redaction guarantee.

## V3 release

V3 exported bundles are in `release-v3/{nano,small,base}`. They add low-rank bidirectional local attention after the CNN, preserve the same labels and use a precision-focused training recipe with hard-negative examples. V3 can be trained sequentially with `DEVICE=auto ./run-v3.sh`; when the V2 teacher cache is omitted, the script recreates the data and cache before V3 training. Training checkpoints from V2 and both generations of exports are included in the full V3 archive. Use a fresh output directory for retraining. See V3.md for limitations and exact metrics.

## V2 release

Use the exported bundles in `release-v2/{nano,small,base}`. The release contains FP32 and weight-compressed INT8 ONNX models plus CRF weights and evaluation JSON. To repeat or extend training, run `DEVICE=auto TEACHER_DEVICE=cpu EPOCHS=12 ./run-v2.sh` in a fresh workspace. It recreates the public/synthetic training data and trains supervised and distilled candidates with early stopping. This long-run recipe exceeds the completed CPU experiment budget; consult V2.md and logs for exact experiment history. Preserve the included validation/test checksums. Existing experiment output directories should be moved aside before rerunning.

## Setup (MacBook Pro M1 Pro)

Install native arm64 `uv` (e.g. `brew install uv`), then:

```sh
uv python install 3.12
uv sync --extra train
uv run python -c 'import torch; print(torch.__version__, torch.backends.mps.is_available())'
uv run python -m unittest discover -s tests -v
```

The included `uv.lock` pins the pilot environment. Use `uv sync --extra train --locked` to retain its resolved versions. The training package downloads PyTorch, Lightning, Hugging Face libraries and ONNX dependencies; the runtime-only extra needs much less disk space. Apple Silicon uses Lightning MPS with one device; if an operator is unsupported, the training modules enable CPU fallback. Use `--device cpu` if necessary. Use FP32 training initially; 4–8 teacher batch size is a starting point on a unified-memory Mac, not a guarantee. Teacher initial download requires internet access.

## Quick smoke run (no public dataset or teacher download)

```sh
uv run tinyner prepare --synthetic 500
uv run tinyner train nano --epochs 1 --batch-size 8 --device cpu
uv run tinyner export runs/nano/best.ckpt --output models/nano
uv run tinyner infer models/nano "Bintang bekerja di Jakarta."
```

The smoke checkpoint verifies the pipeline only. Do not use its predictions for real PII redaction.

## Actual training workflow

```sh
uv run tinyner prepare --public --synthetic 20000 --limit 10000
uv run tinyner teacher --epochs 5 --batch-size 4 --device mps
uv run tinyner cache-teacher runs/teacher/teacher.ckpt --device mps
for size in nano small base; do
  uv run tinyner train "$size" --epochs 25 --teacher data/teacher.npy --device mps
  uv run tinyner export "runs/$size/best.ckpt" --output "models/$size"
  uv run tinyner evaluate "models/$size" --precision fp32 --output "models/$size/eval.fp32.json"
  uv run tinyner evaluate "models/$size" --precision int8 --output "models/$size/eval.int8.json"
  uv run tinyner benchmark "models/$size" --precision int8
done
```

If Lightning adds a version suffix to a checkpoint on a repeat run, use the exact best checkpoint path printed by the preceding command, or use a fresh output directory. `train --resume runs/nano/last.ckpt` resumes a matching configuration.

The teacher defaults to the MIT-licensed multilingual `FacebookAI/xlm-roberta-base` with a newly trained token-classification head and frozen encoder to reduce memory load. This is a pragmatic baseline; use `teacher --unfreeze --batch-size 2` and evaluate if compute permits. The model must be trained on unified labels before caching. Cache contains float16 word-level teacher logits (not hidden states), with the ordered data SHA-256 and label schema stored alongside it. Distillation uses temperature-scaled KL on valid, teacher-compatible tokens plus the student's partial-annotation CRF loss. Rows beyond teacher subword truncation get no KD signal. Teacher quality needs independent evaluation before relying on its outputs.

## Data

`prepare --public` downloads EN and ID WikiANN from [unimelb-nlp/wikiann](https://huggingface.co/datasets/unimelb-nlp/wikiann), which annotates only person, location and organization. Review upstream dataset terms and source attribution before redistribution. The remaining label types initially use a limited synthetic generator with fictional or intentionally invalid identifiers, example.com and documentation IPs. Public data is imported using original split boundaries. Exact normalized duplicate texts are removed across splits, with evaluation reserved first. Synthetic splits reuse template and value families, so their scores are indicative only; they are not a robust generalization test. Create a separate realistic, source-disjoint and manually reviewed test file before release. Do not use actual customer PII.

Provide extra annotated training records as UTF-8 JSONL:

```json
{"text":"Maya bekerja di Jakarta.","spans":[{"start":0,"end":4,"type":"PERSON"},{"start":16,"end":23,"type":"LOCATION"}],"annotated_types":["PERSON","LOCATION"],"language":"id","source":"custom"}
```

Offsets are Python Unicode code-point offsets, start inclusive and end exclusive, not UTF-8 byte or UTF-16 offsets. Spans must align to tokenizer boundaries and cannot overlap (flat NER). The schema has 24 types and 49 BIO labels. Include `annotated_types` for partial annotation; omitted means all 24 classes are exhaustively annotated. For example WikiANN's unmarked text can still contain PII: the CRF sums over compatible label paths instead of forcing all unknown tags to O. Teacher training follows the same partial-label policy. Records over 256 tokens are skipped with counts in the manifest; pre-segment custom documents along sentence or entity-safe boundaries.

```sh
uv run tinyner prepare --public --extra my_train.jsonl
uv run tinyner evaluate models/small --data independent_reviewed_test.jsonl
```

## Runtime

```sh
uv sync --extra edge
uv run tinyner infer models/small "Email saya user@example.com"
```

The runtime is CPU-based, no PyTorch, network access, or teacher model required after export. All model variants use the same tokenizer and CRF decoder. Long texts use windowed convolution with full receptive-field overlap and a single global CRF decode. The entity output includes original text and exact character offsets.

```python
from tinyner.runtime import Runtime
ner = Runtime("models/small")
print(ner.extract("Email saya user@example.com"))
# Only use redaction after validating recall for your domain.
print(ner.redact("Email saya user@example.com", types={"EMAIL"}))
```

### Model format and size

Each exported bundle contains `encoder.fp32.onnx`, `encoder.int8.onnx`, `crf.npz` and `manifest.json`. The quantized format uses symmetric INT8 stored weights with DequantizeLinear, FP32 activations and FP32 CRF parameters. This is weight-only compression and makes no claim of integer-only execution or speedup. Quantized ONNX graph metadata and CRF storage count toward the bundle file size. The export reports the actual size and compares FP32 outputs against PyTorch over several sequence lengths. Always compare FP32/INT8 exact-span F1 and PII recall on an independent holdout; fail release if the drop breaches your chosen tolerance. Runtime binaries, tokenizer code and FP32 comparison file are outside the INT8 weight budgets.

Porting tokenizer, FNV-1a hashing and Viterbi decoding to Swift/Go is straightforward; native mobile bindings are not included in this prototype.

## Design

- Byte embeddings and 1D CNN, with max pooling over each token.
- FNV-1a hashed Unicode n-grams with learned embeddings and masked mean pooling.
- Residual depthwise-separable dilated convolutions, masked at every layer.
- Linear emissions and BIO-constrained CRF with a partially observed sequence loss.
- Same tokenization, weights schema and entity types for all variants.
- Exact-span precision, recall and F1 reported overall, by language, source and entity.
- General NER and PII test scores should be interpreted separately. Structured validators, nested entities and confidence calibration are future work.

## Known limitations

CPU training and ONNX export were validated for all three pilot variants; see PILOT.md. MPS memory usage, the pretrained-teacher distillation path, and real-world accuracy remain unverified. No production-quality guarantees are included.
