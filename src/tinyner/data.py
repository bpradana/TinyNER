import json
import random
from pathlib import Path

from .schema import TYPES, tags_from_spans

# Fictional or reserved-domain values, deliberately invalid identifiers where possible.
VALUES = {
    "PERSON": ["Raka Pramudya", "Maya Hartanto", "Alex Example", "Nadia Fiction"],
    "ORGANIZATION": ["PT Contoh Nusantara", "Example Research Group", "Studio Fiktif"],
    "LOCATION": ["Jakarta", "Surabaya", "Singapore", "Bandung", "London"],
    "PRODUCT": ["ExamplePhone X", "Nusantara Writer 2", "ContohPad"],
    "EVENT": ["Example Developer Conference", "Festival Contoh", "Sample Tech Expo"],
    "LANGUAGE": ["Bahasa Indonesia", "English", "Javanese", "Spanish"],
    "DATE": ["22 Desember 2026", "January 12, 2030", "2030-04-01"],
    "TIME": ["08:30 WIB", "7:45 PM", "14.15"],
    "MONEY": ["Rp 125.000", "$4.50", "IDR 98000"],
    "PERCENT": ["12%", "27.5 percent", "3 persen"],
    "QUANTITY": ["15 boxes", "3 kilogram", "24 unit"],
    "DURATION": ["3 months", "dua minggu", "45 minutes"],
    "ADDRESS": ["Jalan Contoh No. 99, Kota Fiktif", "99 Example Lane, Sample City"],
    "DATE_OF_BIRTH": ["31 January 1999", "12 Mei 2001", "2000-09-14"],
    "PASSPORT": ["X0000000", "Z9999999", "P0000000"],
    "DRIVER_LICENSE": ["0000-0000-000000", "DL-EXAMPLE-000"],
}
CONTEXT = {
    "PERSON": ("Contact {v} for details.", "Silakan hubungi {v} untuk informasi."),
    "ORGANIZATION": ("The contract was signed by {v}.", "Perjanjian ditandatangani oleh {v}."),
    "LOCATION": ("The team traveled to {v}.", "Tim berangkat ke {v}."),
    "PRODUCT": ("We tested {v} yesterday.", "Kami menguji {v} kemarin."),
    "EVENT": ("Attendees registered for {v}.", "Peserta mendaftar untuk {v}."),
    "LANGUAGE": ("The document is written in {v}.", "Dokumen ditulis dalam {v}."),
    "DATE": ("The meeting is scheduled for {v}.", "Rapat dijadwalkan pada {v}."),
    "TIME": ("The train leaves at {v}.", "Kereta berangkat pukul {v}."),
    "MONEY": ("The cost was {v}.", "Biayanya sebesar {v}."),
    "PERCENT": ("Revenue increased by {v}.", "Pendapatan meningkat sebesar {v}."),
    "QUANTITY": ("The warehouse received {v}.", "Gudang menerima {v}."),
    "DURATION": ("Delivery will take {v}.", "Pengiriman memerlukan {v}."),
    "EMAIL": ("Send the form to {v}.", "Kirim formulir ke {v}."),
    "PHONE": ("Call me at {v}.", "Hubungi saya di {v}."),
    "ADDRESS": ("Deliver the package to {v}.", "Kirim paket ke alamat {v}."),
    "NIK": ("Indonesian national ID: {v}.", "Nomor induk kependudukan: {v}."),
    "NPWP": ("Taxpayer number (NPWP): {v}.", "Nomor NPWP: {v}."),
    "PASSPORT": ("Passport number: {v}.", "Nomor paspor: {v}."),
    "DRIVER_LICENSE": ("Driver license number: {v}.", "Nomor SIM: {v}."),
    "BANK_ACCOUNT": ("Bank account number: {v}.", "Nomor rekening: {v}."),
    "CREDIT_CARD": ("Card number: {v}.", "Nomor kartu kredit: {v}."),
    "IP_ADDRESS": ("The client IP address is {v}.", "Alamat IP klien adalah {v}."),
    "DATE_OF_BIRTH": ("Date of birth: {v}.", "Tanggal lahir: {v}."),
    "USERNAME": ("Sign in as {v}.", "Masuk dengan nama pengguna {v}."),
}


def value_for(kind, rng):
    if kind in VALUES:
        return rng.choice(VALUES[kind])
    n = rng.randrange(100000, 999999)
    return {
        "EMAIL": f"user{n}@example.com",
        "PHONE": rng.choice([f"+1 202-555-01{n % 100:02d}", f"+62 000-{n}-000"]),
        "NIK": f"0000000000{n}",
        "NPWP": f"00.000.{n % 1000:03d}.0-000.000",
        "BANK_ACCOUNT": f"0000{n}0000",
        "CREDIT_CARD": f"0000 0000 {n % 10000:04d} 0000",
        "IP_ADDRESS": f"192.0.2.{n % 254 + 1}",
        "USERNAME": f"example_user_{n}",
    }[kind]


def synthetic(count, seed, split):
    rng = random.Random(seed)
    for i in range(count):
        lang = i % 2
        if i % 8 == 0:
            text = rng.choice(
                ["The request was received.", "Permintaan sudah diterima."]
                if lang
                else ["No additional information was provided.", "The record was updated."]
            )
            yield {
                "text": text,
                "spans": [],
                "annotated_types": list(TYPES),
                "source": "synthetic",
                "language": "id" if lang else "en",
            }
            continue
        pieces, spans, pos = [], [], 0
        kinds = rng.sample(list(TYPES), rng.randint(1, 3))
        for kind in kinds:
            value = value_for(kind, rng)
            prefix, suffix = CONTEXT[kind][lang].split("{v}")
            # Vary form layout; explicit key names are not required in every row.
            if rng.random() < 0.15:
                prefix = prefix.strip().rstrip(":") + "\n"
            piece = prefix + value + suffix
            spans.append(
                {"start": pos + len(prefix), "end": pos + len(prefix) + len(value), "type": kind}
            )
            pieces.append(piece)
            pos += len(piece) + 1
        yield {
            "text": " ".join(pieces),
            "spans": spans,
            "annotated_types": list(TYPES),
            "source": "synthetic",
            "language": "id" if lang else "en",
        }


def wikiann_rows(lang, split, limit):
    from datasets import load_dataset

    ds = load_dataset("unimelb-nlp/wikiann", lang, split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    names = ds.features["ner_tags"].feature.names
    mapping = {"PER": "PERSON", "ORG": "ORGANIZATION", "LOC": "LOCATION"}
    for r in ds:
        words = r["tokens"]
        text = " ".join(words)
        spans, current, pos = [], None, 0
        for word, label in zip(words, r["ner_tags"], strict=True):
            lab = names[label]
            if lab == "O":
                if current:
                    spans.append(current)
                    current = None
            else:
                prefix, short = lab.split("-", 1)
                kind = mapping[short]
                if prefix == "I" and current and current["type"] == kind:
                    current["end"] = pos + len(word)
                else:
                    if current:
                        spans.append(current)
                    current = {"type": kind, "start": pos, "end": pos + len(word)}
            pos += len(word) + 1
        if current:
            spans.append(current)
        yield {
            "text": text,
            "spans": spans,
            "annotated_types": list(mapping.values()),
            "source": "wikiann",
            "language": lang,
        }


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def prepare(output, count=12000, public=False, limit=5000, extra=None, seed=71):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    # Reserve evaluation texts first, then exclude exact duplicates from training.
    seen = set()
    manifest = {}
    for split, n, delta in (
        ("test", max(100, count // 10), 2),
        ("validation", max(100, count // 10), 1),
        ("train", count, 0),
    ):
        rows = list(synthetic(n, seed + delta, split))
        if public:
            for lang in ("en", "id"):
                rows.extend(wikiann_rows(lang, split, limit))
        if extra and split == "train":
            rows.extend(read_jsonl(extra))
        written, skipped = 0, 0
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                text = r["text"]
                try:
                    t, _tags = tags_from_spans(text, r["spans"])
                except ValueError:
                    if r.get("source") != "wikiann":
                        raise
                    skipped += 1
                    continue
                key = " ".join(text.casefold().split())
                if key in seen or not t or len(t) > 256:
                    skipped += 1
                    continue
                seen.add(key)
                r.setdefault("annotated_types", list(TYPES))
                r.setdefault("language", "unknown")
                r.setdefault("source", "custom")
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                written += 1
        manifest[split] = {"rows": written, "skipped": skipped}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
