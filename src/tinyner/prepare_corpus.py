"""Expanded bilingual dataset with source-aware partial annotations."""

import collections
import hashlib
import json
import random
import re
from pathlib import Path

from .data import read_jsonl, value_for, wikiann_rows
from .schema import TYPES, tags_from_spans

# Generic context variations, plus form layouts. All identifiers are fictional.
KEYS = {
    "PERSON": ("Full name", "Nama lengkap"),
    "ORGANIZATION": ("Organization", "Perusahaan"),
    "LOCATION": ("Location", "Lokasi"),
    "PRODUCT": ("Product", "Produk"),
    "EVENT": ("Event", "Acara"),
    "LANGUAGE": ("Language", "Bahasa"),
    "DATE": ("Date", "Tanggal"),
    "TIME": ("Time", "Waktu"),
    "MONEY": ("Amount", "Jumlah uang"),
    "PERCENT": ("Percentage", "Persentase"),
    "QUANTITY": ("Quantity", "Kuantitas"),
    "DURATION": ("Duration", "Durasi"),
    "EMAIL": ("Email address", "Alamat email"),
    "PHONE": ("Telephone", "Nomor telepon"),
    "ADDRESS": ("Mailing address", "Alamat pengiriman"),
    "NIK": ("National identity number (NIK)", "NIK"),
    "NPWP": ("Tax ID (NPWP)", "Nomor pajak NPWP"),
    "PASSPORT": ("Passport", "Nomor paspor"),
    "DRIVER_LICENSE": ("Driving licence", "Nomor SIM"),
    "BANK_ACCOUNT": ("Bank account", "Nomor rekening"),
    "CREDIT_CARD": ("Payment card", "Nomor kartu kredit"),
    "IP_ADDRESS": ("IP address", "Alamat IP"),
    "DATE_OF_BIRTH": ("Birth date", "Tanggal lahir"),
    "USERNAME": ("Username", "Nama pengguna"),
}
FORMATS = [
    ("{k}: {v}", "{k}: {v}"),
    ("Please confirm your {k}: {v}.", "Mohon konfirmasi {k} Anda: {v}."),
    ("The {k} entered was {v}.", "Data {k} yang tercatat adalah {v}."),
    ("[{k}] {v}", "[{k}] {v}"),
    ("We have updated the {k} to {v}.", "Kami telah mengubah {k} menjadi {v}."),
    ("For the {k}, use {v} instead.", "Untuk {k}, gunakan {v} sebagai pengganti."),
    ("The record includes {v} as the {k}.", "Catatan mencantumkan {v} sebagai {k}."),
    (
        "Ensure the {k} is recorded as {v} before submitting.",
        "Pastikan {k} tercatat sebagai {v} sebelum dikirim.",
    ),
    ("I noticed {v} in the {k} field.", "Saya menemukan {v} pada kolom {k}."),
    ("Could you verify {v}, the {k}?", "Tolong periksa {v}, yaitu {k}."),
    ("The correct {k} is\n{v}\nPlease save it.", "{k} yang benar adalah\n{v}\nMohon simpan."),
    ("{k} = {v}", "{k} = {v}"),
]
SPECIAL = {
    "PERSON": [
        ("Please ask {v} to review the draft.", "Tolong minta {v} meninjau draf."),
        ("The proposal came from {v}.", "Usulan itu berasal dari {v}."),
        ("{v} will handle the request.", "{v} akan menangani permintaan itu."),
    ],
    "ORGANIZATION": [
        ("The agreement with {v} was renewed.", "Perjanjian bersama {v} diperbarui."),
        ("{v} has announced a new initiative.", "{v} mengumumkan inisiatif baru."),
    ],
    "LOCATION": [
        ("A new branch opened in {v}.", "Cabang baru dibuka di {v}."),
        ("The package is already near {v}.", "Paket sudah berada dekat {v}."),
    ],
    "EMAIL": [
        ("Reply directly to {v} for assistance.", "Balas langsung ke {v} jika perlu bantuan."),
        ("You may reach our team via {v}.", "Tim dapat dihubungi melalui {v}."),
        ("A message from {v} arrived yesterday.", "Pesan dari {v} tiba kemarin."),
    ],
    "PHONE": [
        ("If the line is busy, try {v}.", "Jika saluran sibuk, coba {v}."),
        ("Reach the help desk on {v}.", "Hubungi meja bantuan melalui {v}."),
    ],
    "IP_ADDRESS": [
        ("The proxy redirected traffic to {v}.", "Proksi mengalihkan trafik ke {v}."),
        ("Connections from {v} were logged.", "Koneksi dari {v} tercatat."),
    ],
    "ADDRESS": [
        ("Please send the replacement to {v}.", "Mohon kirim pengganti ke {v}."),
        ("The return address is {v}.", "Alamat pengembalian adalah {v}."),
    ],
    "DATE_OF_BIRTH": [("The applicant was born on {v}.", "Pemohon lahir pada {v}.")],
    "USERNAME": [
        ("Log in using {v}.", "Masuk menggunakan {v}."),
        ("The account is registered as {v}.", "Akun tercatat sebagai {v}."),
    ],
    "DATE": [("The deadline has moved to {v}.", "Tenggat dipindah ke {v}.")],
    "MONEY": [("The replacement costs {v} in total.", "Total biaya penggantian mencapai {v}.")],
    "DURATION": [
        ("Allow approximately {v} to finish.", "Siapkan sekitar {v} untuk menyelesaikannya.")
    ],
}


def diverse_value(kind, r, lang):
    n = r.randrange(100000, 999999)
    if kind == "EMAIL":
        return r.choice(
            [
                f"staff.{n}@example.org",
                f"case-{n}@example.net",
                f"demo_{n}@example.com",
                f"support+{n}@example.org",
            ]
        )
    if kind == "IP_ADDRESS":
        return f"{r.choice(['192.0.2', '198.51.100', '203.0.113'])}.{r.randint(1, 254)}"
    if kind == "PHONE":
        return r.choice(
            [
                f"+1 {r.choice(['202', '212', '415', '305'])}-555-01{r.randrange(100):02d}",
                f"(202) 555-01{r.randrange(100):02d}",
                f"+62 000 {n} 000",
                f"000-{n}-0000",
            ]
        )
    if kind == "PERSON":
        return (
            r.choice(
                ["Rani", "Dewi", "Arif", "Fajar", "Putri", "Satria", "Nabila", "Rahmat"]
                if lang
                else ["Alex", "Jordan", "Morgan", "Taylor", "Riley", "Casey", "Robin", "Jamie"]
            )
            + " "
            + r.choice(
                [
                    "Fiktama",
                    "Samudraka",
                    "Contohana",
                    "Nusantara",
                    "Suryandika",
                    "Exampleton",
                    "Samplehurst",
                    "Fiction",
                    "Demo",
                ]
            )
        )
    if kind == "ORGANIZATION":
        return (
            r.choice(["PT", "CV", "Yayasan"] if lang else ["Example", "Sample", "Fictional"])
            + " "
            + r.choice(["Arunika", "Bintang", "Lintang", "Horizon", "Purnama", "Cakrawala"])
            + " "
            + r.choice(["Digital", "Consulting", "Teknologi", "Research", "Services", "Systems"])
        )
    if kind == "LOCATION":
        return r.choice(
            [
                "Medan",
                "Malang",
                "Samarinda",
                "Banjarmasin",
                "Yogyakarta",
                "Depok",
                "Palembang",
                "Bogor",
                "Denpasar",
                "Batam",
                "Tokyo",
                "Melbourne",
                "Stockholm",
                "Dublin",
                "Osaka",
                "Seoul",
                "Montreal",
            ]
        )
    if kind == "ADDRESS":
        return r.choice(
            [
                f"Jalan Fiktif No. {n % 300 + 1}, Kota Contoh",
                f"{n % 300 + 1} Sample Avenue, Fiction Town",
                f"Blok {r.choice('ABCDEF')} {n % 99 + 1}, Jalan Contoh",
                f"{n % 100 + 1} Example Street, Suite {n % 90 + 1}",
            ]
        )
    if kind in ("DATE", "DATE_OF_BIRTH"):
        year = r.randint(1960, 2005) if kind == "DATE_OF_BIRTH" else r.randint(2025, 2035)
        mo = r.randint(1, 12)
        d = r.randint(1, 28)
        months = (
            [
                "Januari",
                "Februari",
                "Maret",
                "April",
                "Mei",
                "Juni",
                "Juli",
                "Agustus",
                "September",
                "Oktober",
                "November",
                "Desember",
            ]
            if lang
            else [
                "January",
                "February",
                "March",
                "April",
                "May",
                "June",
                "July",
                "August",
                "September",
                "October",
                "November",
                "December",
            ]
        )
        return r.choice(
            [f"{d} {months[mo - 1]} {year}", f"{year}-{mo:02d}-{d:02d}", f"{d:02d}/{mo:02d}/{year}"]
        )
    if kind == "NIK":
        return r.choice(
            [f"000000{n:06d}{r.randrange(10000):04d}", f"000000 {n:06d} {r.randrange(10000):04d}"]
        )
    if kind == "NPWP":
        return r.choice(
            [f"00.{n % 1000:03d}.{r.randrange(1000):03d}.0-000.000", f"000000{n:06d}0000"]
        )
    if kind == "BANK_ACCOUNT":
        return r.choice([f"000{n:06d}", f"00-{n:06d}-00", f"000{n:06d}0000"])
    if kind == "CREDIT_CARD":
        return r.choice([f"0000 0000 {n % 10000:04d} 0000", f"0000-0000-{n % 10000:04d}-0000"])
    if kind == "PASSPORT":
        return f"{r.choice(['XX', 'ZZ', 'QX'])}{n:07d}"
    if kind == "DRIVER_LICENSE":
        return r.choice([f"DL-TEST-{n:06d}", f"0000-{n % 10000:04d}-000000"])
    if kind == "USERNAME":
        return r.choice([f"demo_{n}", f"test.user{n}", f"sample-{n}", f"example{n}"])
    if kind == "MONEY":
        return r.choice(
            [f"Rp {n:,}".replace(",", "."), f"USD {n % 10000}.{n % 100:02d}", f"IDR {n}"]
        )
    if kind == "PERCENT":
        return r.choice(
            [f"{n % 90 + 1}%", f"{n % 90 + 1}.{n % 10} percent", f"{n % 90 + 1} persen"]
        )
    if kind == "QUANTITY":
        return r.choice([f"{n % 100 + 1} kg", f"{n % 100 + 1} unit", f"{n % 100 + 1} boxes"])
    if kind == "DURATION":
        return r.choice(
            [
                f"{n % 60 + 1} minutes",
                f"{n % 60 + 1} hari",
                f"{n % 12 + 1} bulan",
                f"{n % 12 + 1} weeks",
            ]
        )
    if kind == "TIME":
        return r.choice(
            [
                f"{n % 24:02d}:{n % 60:02d} WIB",
                f"{n % 24:02d}.{n % 60:02d}",
                f"{n % 12 + 1}:{n % 60:02d} PM",
            ]
        )
    return value_for(kind, r)


def diverse_rows(n, seed, heldout=False):
    r = random.Random(seed)
    for i in range(n):
        lang = i % 2
        if i % 12 == 0:
            text = r.choice(
                [
                    "The request number is 1234567890. No contact details are available.",
                    "The server version is 2.3.4. This is a test.",
                    "The document has been filed.",
                ]
                if not lang
                else [
                    "Nomor tiket 1234567890 belum diproses.",
                    "Versi aplikasi 1.2.3 sudah tersedia.",
                    "Dokumen telah diterima.",
                ]
            )
            yield {
                "text": text,
                "spans": [],
                "annotated_types": list(TYPES),
                "source": "diverse_synthetic",
                "language": "id" if lang else "en",
            }
            continue
        pieces = []
        spans = []
        pos = 0
        for kind in r.sample(list(TYPES), r.choice([1, 1, 2, 2, 3])):
            v = diverse_value(kind, r, lang)
            if kind in SPECIAL and r.random() < 0.55:
                variants = SPECIAL[kind]
                template = r.choice(variants)[lang]
            else:
                template = (FORMATS[-3:] if heldout else FORMATS[:-3])[
                    r.randrange(3 if heldout else len(FORMATS) - 3)
                ][lang]
                template = template.replace("{k}", KEYS[kind][lang])
            if r.random() < 0.08:
                template = template.lower()
            pre, post = template.split("{v}")
            pieces.append(pre + v + post)
            spans.append({"start": pos + len(pre), "end": pos + len(pre) + len(v), "type": kind})
            pos += len(pieces[-1]) + 1
        yield {
            "text": " ".join(pieces),
            "spans": spans,
            "annotated_types": list(TYPES),
            "source": "diverse_synthetic",
            "language": "id" if lang else "en",
        }


PII_MAP = {
    "GIVENNAME": "PERSON",
    "SURNAME": "PERSON",
    "EMAIL": "EMAIL",
    "TELEPHONENUM": "PHONE",
    "PHONE": "PHONE",
    "CITY": "LOCATION",
    "STREET": "ADDRESS",
    "BUILDINGNUM": "ADDRESS",
    "ZIPCODE": "ADDRESS",
    "DATE": "DATE",
    "TIME": "TIME",
    "PASSPORTNUM": "PASSPORT",
    "DRIVERLICENSENUM": "DRIVER_LICENSE",
    "CREDITCARDNUMBER": "CREDIT_CARD",
    "USERNAME": "USERNAME",
    "IPADDRESS": "IP_ADDRESS",
    "ACCOUNTNUM": "BANK_ACCOUNT",
    "BANKACCOUNTNUM": "BANK_ACCOUNT",
}


def pii_rows(split):
    from datasets import load_dataset

    ds = load_dataset("ai4privacy/openpii-masking-micro-100k", split=split)
    for row in ds:
        lang = str(row.get("language", "")).lower().split("-")[0]
        if lang not in ("en", "id"):
            continue
        text = row["source_text"]
        spans = []
        privacy = row["privacy_mask"]
        if isinstance(privacy, str):
            privacy = json.loads(privacy)
        for a in privacy:
            key = a["label"]
            lo = int(a["start"])
            hi = int(a["end"])
            if not 0 <= lo < hi <= len(text):
                continue
            value = a.get("value")
            if value is not None and text[lo:hi] != str(value):
                continue
            kind = PII_MAP.get(key)
            if key == "IDCARDNUM" and lang == "id" and len(re.sub(r"\D", "", text[lo:hi])) == 16:
                kind = "NIK"
            if key == "TAXNUM" and lang == "id":
                kind = "NPWP"
            if key == "DATE":
                prefix = text[max(0, lo - 45) : lo].lower()
                if any(z in prefix for z in ("birth", "lahir", "dob")):
                    kind = "DATE_OF_BIRTH"
            if kind:
                spans.append({"start": lo, "end": hi, "type": kind})
        # Merge adjacent first/last names or address components.
        merged = []
        for x in sorted(spans, key=lambda x: x["start"]):
            if merged and x["start"] < merged[-1]["end"]:
                continue
            if (
                merged
                and merged[-1]["type"] == x["type"]
                and x["type"] in ("PERSON", "ADDRESS")
                and re.fullmatch(r"[\s,.-]*", text[merged[-1]["end"] : x["start"]])
            ):
                merged[-1]["end"] = x["end"]
            else:
                merged.append(x)
        # Only map annotated class families; generic NER labels are partially observed.
        types = {
            "PERSON",
            "EMAIL",
            "PHONE",
            "LOCATION",
            "ADDRESS",
            "DATE",
            "DATE_OF_BIRTH",
            "PASSPORT",
            "DRIVER_LICENSE",
            "CREDIT_CARD",
            "TIME",
        }
        if lang == "id":
            types |= {"NIK", "NPWP"}
        if merged:
            types.update(span["type"] for span in merged)
            yield {
                "text": text,
                "spans": merged,
                "annotated_types": sorted(types),
                "source": "openpii",
                "language": lang,
            }


def norm(text):
    return " ".join(text.casefold().split())


def prepare_corpus(out="data/corpus", wiki_limit=6500, extra_pii=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    original = Path("data/cpu")
    seen = set()
    stats = {}
    data = {}
    # Keep original heldout test unchanged, complement with unseen external PII rows.
    for split in ("test", "validation", "train"):
        data[split] = list(read_jsonl(original / f"{split}.jsonl"))
    if extra_pii:
        for row in pii_rows("validation"):
            (
                data["test"]
                if int(hashlib.sha256(row["text"].encode()).hexdigest(), 16) % 2
                else data["validation"]
            ).append(row)
        counts = collections.Counter()
        for row in pii_rows("train"):
            if counts[row["language"]] >= (3500 if row["language"] == "en" else 2000):
                continue
            counts[row["language"]] += 1
            data["train"].append(row)
    data["validation"].extend(diverse_rows(400, 170, True))
    data["test"].extend(diverse_rows(400, 171, True))
    data["train"].extend(diverse_rows(5500, 172))
    for lang in ("en", "id"):
        data["train"].extend(wikiann_rows(lang, "train", wiki_limit))
    for split in ("test", "validation", "train"):
        counts = collections.Counter()
        skipped = 0
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            rows = data[split]
            for row in rows:
                key = norm(row["text"])
                if not key or key in seen:
                    skipped += 1
                    continue
                try:
                    tok, _ = tags_from_spans(row["text"], row["spans"])
                except ValueError:
                    skipped += 1
                    continue
                if not tok or len(tok) > 256:
                    skipped += 1
                    continue
                seen.add(key)
                counts[(row["source"], row["language"])] += 1
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats[split] = {
            "rows": sum(counts.values()),
            "skipped": skipped,
            "sources": {"/".join(k): v for k, v in counts.items()},
        }
        print(split, stats[split], flush=True)
    (out / "manifest.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    prepare_corpus()
