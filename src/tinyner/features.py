import numpy as np


def hash_ngram(ngram: str, buckets: int) -> int:
    """FNV-1a with bucket zero reserved for padding."""
    value = 2166136261
    for byte in ngram.encode("utf-8"):
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return 1 + value % (buckets - 1)


def encode_word(word, cfg):
    byte_ids = [byte + 1 for byte in word.encode("utf-8")[: cfg.byte_length]]
    surface = "^" + word.casefold() + "$"
    grams = [surface] + [surface[i : i + n] for n in (2, 3, 4) for i in range(len(surface) - n + 1)]
    # Keep deterministic coverage from both ends of long tokens.
    if len(grams) > cfg.ngram_length:
        prefix_length = cfg.ngram_length // 2
        grams = grams[:prefix_length] + grams[-(cfg.ngram_length - prefix_length) :]
    hashed = [hash_ngram(g, cfg.buckets) for g in grams]
    return (
        byte_ids + [0] * (cfg.byte_length - len(byte_ids)),
        hashed + [0] * (cfg.ngram_length - len(hashed)),
    )


def encode_tokens(tokens, cfg):
    byte_ids = np.zeros((len(tokens), cfg.byte_length), dtype=np.int64)
    ngram_ids = np.zeros((len(tokens), cfg.ngram_length), dtype=np.int64)
    for i, token in enumerate(tokens):
        byte_ids[i], ngram_ids[i] = encode_word(token.text, cfg)
    return byte_ids, ngram_ids
