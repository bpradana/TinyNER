import re
from dataclasses import dataclass

TYPES = (
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "PRODUCT",
    "EVENT",
    "LANGUAGE",
    "DATE",
    "TIME",
    "MONEY",
    "PERCENT",
    "QUANTITY",
    "DURATION",
    "EMAIL",
    "PHONE",
    "ADDRESS",
    "NIK",
    "NPWP",
    "PASSPORT",
    "DRIVER_LICENSE",
    "BANK_ACCOUNT",
    "CREDIT_CARD",
    "IP_ADDRESS",
    "DATE_OF_BIRTH",
    "USERNAME",
)
LABELS = ("O",) + tuple(f"{prefix}-{name}" for name in TYPES for prefix in ("B", "I"))
LABEL_ID = {tag: i for i, tag in enumerate(LABELS)}
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Entity:
    type: str
    text: str
    start: int
    end: int


def tokenize(text):
    return [Token(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def tags_from_spans(text, spans):
    tokens = tokenize(text)
    tags = ["O"] * len(tokens)
    end = 0
    for span in sorted(spans, key=lambda s: s["start"]):
        lo, hi, kind = span["start"], span["end"], span["type"]
        if kind not in TYPES or not (end <= lo < hi <= len(text)):
            raise ValueError(f"Invalid or overlapping span: {span}")
        ids = [i for i, t in enumerate(tokens) if t.start < hi and t.end > lo]
        if not ids or tokens[ids[0]].start != lo or tokens[ids[-1]].end != hi:
            raise ValueError(f"Span does not align to tokens: {span}")
        for j, i in enumerate(ids):
            tags[i] = ("B-" if j == 0 else "I-") + kind
        end = hi
    return tokens, tags


def spans_from_tags(text, tokens, tags):
    out = []
    active = None
    for token, tag in zip(tokens, tags, strict=True):
        if tag == "O":
            if active:
                out.append(active)
                active = None
            continue
        prefix, kind = tag.split("-", 1)
        if prefix == "I" and active and active.type == kind:
            active = Entity(kind, text[active.start : token.end], active.start, token.end)
        else:
            if active:
                out.append(active)
            active = Entity(kind, token.text, token.start, token.end)
    if active:
        out.append(active)
    return out


def allowed_labels(tags, annotated_types):
    annotated = set(annotated_types)
    if not annotated <= set(TYPES):
        raise ValueError("Unknown annotated entity type")
    out = []
    for tag in tags:
        if tag != "O":
            if tag[2:] not in annotated:
                raise ValueError("Positive tag outside annotated types")
            out.append([x == tag for x in LABELS])
        else:
            out.append([x == "O" or x[2:] not in annotated for x in LABELS])
    return out


def transition_masks():
    start = [not tag.startswith("I-") for tag in LABELS]
    transitions = [
        [not b.startswith("I-") or a in ("B-" + b[2:], b) for b in LABELS] for a in LABELS
    ]
    return start, transitions
