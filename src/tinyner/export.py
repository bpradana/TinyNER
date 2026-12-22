import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import helper, numpy_helper

from .config import BUDGETS, CONFIGS
from .schema import LABELS
from .training import Student


def weight_only(src, dest):
    # Quantize large FP32 weight initializers; retain floating activations and CRF.
    # This reduces storage, but is not a promise of integer-only execution.
    graph = onnx.load(src)
    nodes = []
    for init in list(graph.graph.initializer):
        a = numpy_helper.to_array(init)
        if a.dtype != np.float32 or a.ndim < 2 or a.size < 128:
            continue
        scale = np.float32(max(float(np.abs(a).max()) / 127, 1e-12))
        q = np.clip(np.rint(a / scale), -127, 127).astype(np.int8)
        name = init.name
        graph.graph.initializer.remove(init)
        graph.graph.initializer.extend(
            [
                numpy_helper.from_array(q, name + "__q"),
                numpy_helper.from_array(np.asarray(scale), name + "__scale"),
            ]
        )
        nodes.append(
            helper.make_node(
                "DequantizeLinear", [name + "__q", name + "__scale"], [name], name=name + "__dq"
            )
        )
    original = list(graph.graph.node)
    del graph.graph.node[:]
    graph.graph.node.extend(nodes + original)
    onnx.checker.check_model(graph)
    onnx.save(graph, dest)


def export(checkpoint, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = Student.load_from_checkpoint(checkpoint, map_location="cpu").eval()
    variant = model.hparams.variant
    cfg = CONFIGS[variant]
    enc = model.model.encoder
    b = torch.ones((1, 12, cfg.byte_length), dtype=torch.long)
    g = torch.ones((1, 12, cfg.ngram_length), dtype=torch.long)
    m = torch.ones((1, 12), dtype=torch.bool)
    fp = out / "encoder.fp32.onnx"
    q = out / "encoder.int8.onnx"
    # Legacy exporter has mature dynamic-axis support for these conventional ops.
    torch.onnx.export(
        enc,
        (b, g, m),
        str(fp),
        opset_version=17,
        dynamo=False,
        input_names=["byte_ids", "ngram_ids", "mask"],
        output_names=["logits"],
        dynamic_axes={
            n: {0: "batch", 1: "tokens"} for n in ["byte_ids", "ngram_ids", "mask", "logits"]
        },
    )
    onnx.checker.check_model(onnx.load(fp))
    weight_only(fp, q)
    c = model.model.crf
    np.savez(
        out / "crf.npz",
        start=c.start.detach().numpy(),
        end=c.end.detach().numpy(),
        transitions=c.transitions.detach().numpy(),
    )
    manifest = {
        "variant": variant,
        "config": asdict(cfg),
        "labels": list(LABELS),
        "parameters": sum(x.numel() for x in model.parameters()),
        "quantization": "symmetric INT8 weight storage, float activations and CRF",
        "weight_budget_bytes": BUDGETS[variant],
    }
    # Verify variable sequence lengths and FP32 export against PyTorch.
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sessions = [
        ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
        for p in (fp, q)
    ]
    errors = []
    rng = np.random.default_rng(42)
    for length in (1, 7, 64):
        a = rng.integers(0, 257, (1, length, cfg.byte_length), dtype=np.int64)
        z = rng.integers(0, cfg.buckets, (1, length, cfg.ngram_length), dtype=np.int64)
        mask = np.ones((1, length), dtype=bool)
        inp = {"byte_ids": a, "ngram_ids": z, "mask": mask}
        with torch.no_grad():
            expected = enc(torch.from_numpy(a), torch.from_numpy(z), torch.from_numpy(mask)).numpy()
        original, quant = [s.run(None, inp)[0] for s in sessions]
        np.testing.assert_allclose(original, expected, rtol=1e-4, atol=1e-4)
        errors.append(float(np.max(np.abs(quant - original))))
    manifest["quantized_max_abs_logit_error"] = max(errors)
    manifest["fp32_bytes"] = fp.stat().st_size
    manifest["int8_bundle_bytes"] = q.stat().st_size + (out / "crf.npz").stat().st_size
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
