import json
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np

from .config import Config
from .decode import viterbi
from .features import encode_tokens
from .schema import LABELS, Entity, Token, spans_from_tags, tokenize


class Runtime:
    """Reuse one local ONNX session and CRF for a model bundle."""

    def __init__(
        self,
        bundle: str | Path,
        precision: str = "int8",
        threads: int = 1,
        *,
        portable: bool = False,
    ) -> None:
        import onnxruntime as ort

        path = Path(bundle)
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["labels"] != list(LABELS):
            raise ValueError("Incompatible label schema")
        self.cfg = Config(**manifest["config"])
        options = ort.SessionOptions()
        if portable:
            # Avoid CPU-specific fused kernels when comparing with WebAssembly.
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path / f"encoder.{precision}.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        with np.load(path / "crf.npz") as weights:
            self.crf = [weights[key].copy() for key in ("start", "end", "transitions")]

    def _encode_window(self, tokens: Sequence[Token]) -> np.ndarray:
        byte_ids, ngram_ids = encode_tokens(tokens, self.cfg)
        inputs = {
            "byte_ids": byte_ids[None],
            "ngram_ids": ngram_ids[None],
            "mask": np.ones((1, len(tokens)), dtype=bool),
        }
        (logits,) = self.session.run(None, inputs)
        return logits[0]

    def emissions(self, tokens: Sequence[Token]) -> np.ndarray:
        """Keep only scores with full context so the CRF can decode across window boundaries."""
        if not tokens:
            return np.empty((0, len(LABELS)), np.float32)
        radius = sum(self.cfg.dilations) + self.cfg.context_radius
        step = self.cfg.max_tokens - 2 * radius
        if step <= 0:
            raise ValueError("Context exceeds window")
        result = []
        for start in range(0, len(tokens), step):
            stop = min(start + step, len(tokens))
            left = max(0, start - radius)
            right = min(len(tokens), stop + radius)
            logits = self._encode_window(tokens[left:right])
            result.append(logits[start - left : stop - left])
        return np.concatenate(result)

    def extract(self, text: str) -> list[Entity]:
        tokens = tokenize(text)
        tags = viterbi(self.emissions(tokens), *self.crf)
        return spans_from_tags(text, tokens, tags)

    def redact(
        self, text: str, types: Collection[str] | None = None, replacement: str = "[REDACTED]"
    ) -> str:
        entities = self.extract(text)
        for entity in reversed(entities):
            if types is None or entity.type in types:
                text = text[: entity.start] + replacement + text[entity.end :]
        return text
