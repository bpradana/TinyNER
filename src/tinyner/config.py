from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    buckets: int
    subword_dim: int
    byte_dim: int
    char_dim: int
    hidden: int
    dilations: tuple[int, ...]
    byte_length: int = 32
    ngram_length: int = 24
    max_tokens: int = 256
    dropout: float = 0.10
    context_dim: int = 0
    context_radius: int = 0


CONFIGS = {
    "nano": Config(2048, 24, 8, 16, 48, (1, 2, 4, 8), context_dim=24, context_radius=16),
    "small": Config(4096, 48, 16, 32, 96, (1, 2, 4, 8, 16, 1), context_dim=32, context_radius=16),
    "base": Config(
        16384, 64, 24, 64, 192, (1, 2, 4, 8, 16, 1, 2, 4), context_dim=48, context_radius=16
    ),
}
BUDGETS = {"nano": 181596, "small": 605768, "base": 2870174}
