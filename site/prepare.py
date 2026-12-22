"""Generate browser assets from the same model and Unicode tables as Python."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

out = Path("public")
out.mkdir(exist_ok=True)
runtime = Path("node_modules/onnxruntime-web/dist")
for file in ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
    shutil.copyfile(runtime / file, out / file)
for file in ("LICENSE", "NOTICES.md"):
    shutil.copyfile(Path("..") / file, out / file)
fold = {}
ranges = {"word": [], "space": []}
for i in range(sys.maxunicode + 1):
    c = chr(i)
    if c != c.casefold():
        fold[c] = c.casefold()
    kind = "word" if c.isalnum() or c == "_" else "space" if c.isspace() else None
    if kind:
        groups = ranges[kind]
        if groups and groups[-1][1] == i - 1:
            groups[-1][1] = i
        else:
            groups.append([i, i])
(out / "unicode.json").write_text(json.dumps(dict(**ranges, fold=fold)))
for name in ("nano", "small", "base"):
    source = Path("../releases") / name
    shutil.copyfile(source / "encoder.int8.onnx", out / f"{name}.onnx")
    meta = json.loads((source / "manifest.json").read_text())
    with np.load(source / "crf.npz") as crf:
        meta.update({k: crf[k].tolist() for k in crf})
    (out / f"{name}.json").write_text(json.dumps(meta))
