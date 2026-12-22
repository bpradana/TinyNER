import json
import re
from pathlib import Path

from tinyner.schema import TYPES, tags_from_spans

examples = [
    ("en", "Receipt INV-2027-901 and correlation ID 0000001234567890 have been archived."),
    (
        "id",
        "Tiket TRX-9831 belum ditutup. Versi aplikasi 12.4.8 dan nomor berkas 0000001234567890 sudah dicatat.",
    ),
    (
        "en",
        "[[PERSON|Miriam Keith]] is due to arrive on [[DATE|8 March 2027]]; her date of birth is [[DATE_OF_BIRTH|8 March 1995]].",
    ),
    (
        "id",
        "Tanggal lahir [[PERSON|Farah Nirmala]] adalah [[DATE_OF_BIRTH|22 Mei 1998]], sedangkan masa berlaku berakhir [[DATE|22 Mei 2027]].",
    ),
    (
        "en",
        "The birth certificate lists [[DATE_OF_BIRTH|2001-04-03]], but the form was submitted on [[DATE|2001-04-03]].",
    ),
    (
        "id",
        "Pada [[DATE|12-08-2026]], data kelahiran [[PERSON|Dian Laksana]] diperbaiki menjadi [[DATE_OF_BIRTH|12-08-1998]].",
    ),
    (
        "en",
        "The package belongs to [[PERSON|Peter Langford]]. Write to [[EMAIL|peter.langford+support@example.org]]; don't include reference X-2027-55.",
    ),
    (
        "id",
        "Untuk pengaduan lanjutkan ke [[EMAIL|bunga_sari@example.net]], jangan sertakan kode DOC-7123.",
    ),
    (
        "en",
        "Ship to [[ADDRESS|48 Fiction Road, Unit 3, Cambridge]] and call [[PHONE|+1 415-555-0118]] upon arrival.",
    ),
    (
        "id",
        "Paket milik [[PERSON|Fani Darma]] ditujukan ke [[ADDRESS|Jalan Fiktif No. 27, Blok G, Padang]].",
    ),
    (
        "en",
        "[[PERSON|Malcolm Ford]] left [[ORGANIZATION|Ironbridge Ventures]] in [[LOCATION|Bristol]].",
    ),
    (
        "id",
        "[[ORGANIZATION|PT Karya Harmoni]] mengundang [[PERSON|Reza Wisesa]] ke [[LOCATION|Makassar]].",
    ),
    (
        "en",
        "The contract with [[ORGANIZATION|Frontier Capital]] was approved by [[PERSON|Joyce Adams]].",
    ),
    ("id", "[[PERSON|Nisa Halimah]] mengundurkan diri dari [[ORGANIZATION|Yayasan Cipta Mulia]]."),
    (
        "en",
        "Reference number 0000001122334455 differs from the applicant's national identity number (NIK) [[NIK|0000009988776655]].",
    ),
    (
        "id",
        "Nomor referensi 000123456789 berbeda dengan nomor rekening [[BANK_ACCOUNT|000987654321]]. NPWP: [[NPWP|00.111.222.0-000.000]].",
    ),
    (
        "en",
        "Invoice F-2027-200: [[MONEY|USD 540.20]] due [[DATE|25 May 2027]] after a [[PERCENT|15%]] discount.",
    ),
    (
        "id",
        "Bayar [[MONEY|Rp 350.000]] sebelum [[DATE|14 Februari 2027]], setelah potongan [[PERCENT|5%]]. Nomor invoice INV-2027-904.",
    ),
    (
        "en",
        "The source address was [[IP_ADDRESS|203.0.113.91]]. Release 3.12.8 succeeded; job JOB-2026-88 is complete.",
    ),
    (
        "id",
        "Alamat IP [[IP_ADDRESS|198.51.100.19]] terdeteksi. Nomor tiket T-4211 dan build 5.6.12 hanya referensi.",
    ),
    ("en", "The email field was left empty. The random identifier account-0001 is a test fixture."),
    (
        "id",
        "Kolom telepon dan nomor identitas belum diisi. Nomor antrian 0012987 bukan data pribadi.",
    ),
    (
        "en",
        "We received the application on [[DATE|June 7, 2025]]. In the birth-date field, enter [[DATE_OF_BIRTH|June 7, 1999]].",
    ),
    (
        "id",
        "Jangan salah mengirimkan surel ke [[EMAIL|helpdesk@example.com]]; nomor dokumen 0000001111111111 bukan NIK.",
    ),
]
rows = []
for lang, s in examples:
    text = ""
    spans = []
    pos = 0
    for m in re.finditer(r"\[\[(\w+)\|([^\]]+)\]\]", s):
        text += s[pos : m.start()]
        start = len(text)
        text += m[2]
        spans.append({"start": start, "end": len(text), "type": m[1]})
        pos = m.end()
    text += s[pos:]
    tags_from_spans(text, spans)
    rows.append(
        {
            "text": text,
            "spans": spans,
            "language": lang,
            "source": "manual",
            "annotated_types": list(TYPES),
        }
    )
Path("evaluation/manual.jsonl").write_text(
    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
)
print(len(rows))
