"""End-to-end warm latency at fixed 128 tokenizer tokens, single ORT thread."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from tinyner.runtime import Runtime
from tinyner.schema import tokenize

text = " ".join(
    (
        "Rina joined PT Arunika Digital in Jakarta and contacted support@example.org. "
        "Dimas bekerja di Bandung. Nomor referensi dokumen tersedia di kantor. "
    )
    * 20
)
tokens = tokenize(text)
text = text[: tokens[127].end]
assert len(tokenize(text)) == 128
for folder in sys.argv[1:]:
    p = Path(folder)
    rt = Runtime(p, "int8", threads=1)
    for _ in range(20):
        rt.extract(text)
    times = []
    for _ in range(100):
        start = time.perf_counter()
        rt.extract(text)
        times.append((time.perf_counter() - start) * 1000)
    r = {
        "tokens": 128,
        "repeats": 100,
        "warmups": 20,
        "ort_threads": 1,
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "mean_ms": float(np.mean(times)),
        "tokens_per_second": float(128000 / np.mean(times)),
    }
    (p / "benchmark.json").write_text(json.dumps(r, indent=2))
    print(p, r)
