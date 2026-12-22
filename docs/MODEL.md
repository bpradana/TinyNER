# TinyNER model report

## Training

The encoder combines a UTF-8 byte CNN, hashed Unicode n-grams, residual depthwise dilated convolutions and local bidirectional attention. Nano, Small and Base use attention widths of 24, 32 and 48 respectively, with a radius of 16 tokens. A linear-chain CRF enforces BIO transitions during decoding.

The recorded experiment used 33,158 training records, 5,136 validation records and 5,332 test records. Each epoch sampled 14,000 records, including 40% contextual examples. Indonesian OpenPII records were oversampled. The model was initialized from earlier CNN checkpoints with zero-initialized attention output.

The objective combined partial-label CRF loss, token classification, confidence-filtered distillation from a frozen multilingual DistilBERT teacher with a trained head, and a margin penalty on explicitly annotated negative tokens. The teacher is only used during training.

Validation selection assigned 55% to a weighted F1 score across WikiANN, OpenPII and diverse synthetic data (50%, 35%, 15%), and 45% to contextual F0.75. This rewards precision and counts false detections in documents without entities.

## Exact-span results

| Model | WikiANN F1 | OpenPII F1 | Manual F1 | Full test FP32 F1 | Full test INT8 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano | 55.73% | 62.28% | 65.91% | 70.57% | 70.56% |
| Small | 60.27% | 74.84% | 68.82% | 75.72% | 75.72% |
| Base | 68.51% | 84.64% | 86.02% | 81.89% | 81.74% |

Source and manual columns use INT8. WikiANN covers only people, locations and organizations. OpenPII labels were mapped approximately, especially address and name components. The separately authored [manual suite](../evaluation/manual.jsonl) has just 24 examples.

## Contextual subset

The synthetic contextual subset contains 1,050 test documents. Of these, 150 have no annotated entities and include plausible distractors such as transaction numbers and software versions.

| Model | Precision | Recall | F1 | Negative documents flagged |
| --- | ---: | ---: | ---: | ---: |
| Nano | 78.80% | 84.81% | 81.70% | 75/150 |
| Small | 81.30% | 82.06% | 81.68% | 1/150 |
| Base | 83.44% | 85.28% | 84.35% | 0/150 |

Base still makes errors. In the first [diagnostic example](../releases/base/regressions.json), it tags “Monday” as a person. Those five prompts informed training data design and are excluded from independent accuracy claims.

These measurements reflect a single seed. Some test material was evaluated during earlier research. The synthetic splits share generator logic and identifier families. Validate each entity type and language on independent examples before deployment. See [data attribution](../NOTICES.md).

## Browser parity

Use `Runtime("releases/nano", portable=True)` for comparisons with WebAssembly.
This restricts ONNX Runtime to basic graph optimizations. Default CPU inference
can use fused quantized matrix operations. On the manual queue-number example,
Nano tagged “0012987” as CREDIT_CARD on the optimized CPU and NPWP in the
browser. Both are false positives. The tables above retain the original CPU measurements.
