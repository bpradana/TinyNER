import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from tinyner.config import CONFIGS
from tinyner.runtime import Runtime
from tinyner.schema import LABELS


@pytest.mark.parametrize("variant", CONFIGS)
def test_release(variant):
    path = Path("releases") / variant
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["variant"] == variant
    size = sum((path / name).stat().st_size for name in ("encoder.int8.onnx", "crf.npz"))
    assert size == manifest["int8_bundle_bytes"] <= manifest["weight_budget_bytes"]
    assert (path / "encoder.fp32.onnx").stat().st_size == manifest["fp32_bytes"]
    assert Runtime(path, "fp32").extract("Rizky Pratama bekerja di Bandung.")
    model = Runtime(path)
    assert json.loads(json.dumps(asdict(CONFIGS[variant]))) == manifest["config"]
    n = len(LABELS)
    assert [a.shape for a in model.crf] == [(n,), (n,), (n, n)]
    assert all(np.isfinite(a).all() for a in model.crf)
    assert model.extract("") == []
    for suite in ("manual", "regressions"):
        for example in json.loads((path / f"{suite}.json").read_text())["examples"]:
            assert [asdict(e) for e in model.extract(example["input"])] == example["predictions"]
