# TinyNER

[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%E2%80%933.12-306998)](pyproject.toml)
[![MIT license](https://img.shields.io/badge/license-MIT-076b5c)](LICENSE)

TinyNER finds **24 types of entities in English and Indonesian**. It returns the original text, type and character offsets for each match. Run it on a CPU with Python or try the [browser playground](#browser-playground). All three trained models are included.

```text
Rizky Pratama bekerja di PT Nusantara Digital dan akan menghadiri konferensi teknologi di Bandung pada 12 Januari 2027.
└─ PERSON                └─ ORGANIZATION                                                 └─ LOCATION  └─ DATE
```

**Use fictional data when experimenting.** TinyNER can miss sensitive details and misclassify ordinary text. Review its output and measure recall on representative documents before using it in a redaction workflow.

## Quick start

From the repository root, install [uv](https://docs.astral.sh/uv/) and run the following commands. Inference needs only NumPy, ONNX Runtime and a local model bundle. After setup it works offline.

```bash
uv sync --locked --extra edge
uv run --no-sync tinyner infer releases/base "Rizky Pratama bekerja di PT Nusantara Digital dan akan menghadiri konferensi teknologi di Bandung pada 12 Januari 2027."
```

The CLI prints a JSON array. Omit the text argument to read standard input. Add `--precision fp32` to use the full-precision encoder.

### Python

Run with the environment created above. Reuse the runtime across requests.

```python
from tinyner.runtime import Runtime

ner = Runtime("releases/base")
text = (
    "Please contact Emma Wilson at emma.wilson@example.org or +1 202-555-0147. "
    "Send the package to 123 Example Street, Springfield."
)
for entity in ner.extract(text):
    print(entity.type, entity.start, entity.end, entity.text)
    assert text[entity.start : entity.end] == entity.text

print(ner.redact(text, types={"EMAIL", "PHONE"}))
```

```text
PERSON 15 26 Emma Wilson
EMAIL 30 53 emma.wilson@example.org
PHONE 57 72 +1 202-555-0147
ADDRESS 94 125 123 Example Street, Springfield
Please contact Emma Wilson at [REDACTED] or [REDACTED]. Send the package to 123 Example Street, Springfield.
```

Offsets count Unicode code points, start inclusive and end exclusive. Spans are flat and non-overlapping. Omit `types` to replace all detected entities, or pass `replacement` to customize the marker.

## Choose a model

Start with **Base** for the highest measured F1. Use **Small** for a smaller download or **Nano** for the lowest measured CPU latency.

| Bundle | Parameters | INT8 + CRF | Test F1 | CPU p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| [Nano](releases/nano) | 73,476 | 100 KiB | 70.56% | 2.83 / 3.43 ms |
| [Small](releases/small) | 288,164 | 315 KiB | 75.72% | 3.55 / 5.19 ms |
| [Base](releases/base) | 1,436,316 | 1.41 MiB | 81.74% | 5.01 / 9.06 ms |

Exact-span micro F1 covers 5,332 test records from WikiANN, OpenPII and synthetic examples. Scores include only annotated entity families. Synthetic templates overlap across splits. See the [model report](docs/MODEL.md) for source breakdowns and failure cases.

Latency measures end-to-end extraction of 128 tokens on an AMD EPYC CPU with one ONNX thread, 20 warmups and 100 timed runs. Browser and mobile performance will vary.

For deployment copy `manifest.json`, `crf.npz` and `encoder.int8.onnx` together. The wheel ships Python code only. INT8 compresses stored weights while activations and CRF parameters remain floating point. Sizes above exclude runtime libraries, metadata and the optional FP32 file.

## Supported entities

| Group | Labels |
| --- | --- |
| Names and places | PERSON, ORGANIZATION, LOCATION, PRODUCT, EVENT, LANGUAGE |
| Dates and measures | DATE, TIME, MONEY, PERCENT, QUANTITY, DURATION |
| Contact and online | EMAIL, PHONE, ADDRESS, USERNAME, IP_ADDRESS |
| Identity | NIK, NPWP, PASSPORT, DRIVER_LICENSE, DATE_OF_BIRTH |
| Financial | BANK_ACCOUNT, CREDIT_CARD |

NIK and NPWP refer to Indonesian national identity and taxpayer numbers. Detection identifies candidate spans without validating the identifiers.

## How it works

```mermaid
flowchart LR
    T[Unicode tokens] --> B[UTF-8 byte CNN]
    T --> H[Hashed character n-grams]
    B --> C[Dilated convolutions]
    H --> C
    C --> A[Local attention]
    A --> D[BIO-constrained CRF]
    D --> E[Entity spans]
```

Long inputs use overlapping windows of up to 256 tokens. The decoder combines the central scores from each window into a single sequence before choosing the best legal BIO tag path.

## Browser playground

[Desktop preview](docs/playground.png) · [Mobile preview](docs/mobile.png)

![TinyNER highlighting a person, organization, location and date in an Indonesian sentence](docs/playground.png)

Use Node.js 24 and the Python environment from the quick start.

```bash
source .venv/bin/activate
cd site
npm ci
npm run dev
```

Open the URL printed by Vite. Choose a model and sample, or paste up to 10,000 UTF-16 code units and select **Analyze**. A worker runs ONNX Runtime Web locally. The site downloads the runtime and selected model from its own origin. It does not upload or store the entered text.

To publish, select **Settings → Pages → Build and deployment → GitHub Actions** in the GitHub repository. Push to main or run the [CI workflow](.github/workflows/ci.yml) manually on main. The deployment job reports the site URL. Only the static build is deployed.

## Development

```bash
uv sync --locked --extra train
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q
uv run --no-sync tinyner evaluate releases/base --data evaluation/manual.jsonl
uv run --no-sync tinyner benchmark releases/base --data evaluation/manual.jsonl
```

The last command measures the short manual suite. Its input lengths differ from the fixed-length table above. For browser tests, activate the environment, enter `site/`, then run `npm ci`, `npm run build`, `npx playwright install chromium` and `npm test`.

See [training and export](docs/TRAINING.md) for the data format and research workflow. The [MIT license](LICENSE) covers project code and original weights. See [third-party notices](NOTICES.md) for datasets, teacher attribution and runtime terms.
