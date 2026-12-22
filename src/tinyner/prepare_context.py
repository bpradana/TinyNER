"""Contrastive synthetic business documents, with disjoint template and lexical pools."""

import collections
import hashlib
import json
import random
import re
from pathlib import Path

from .data import read_jsonl
from .prepare_corpus import diverse_value
from .schema import TYPES, tags_from_spans

# Each family has separate train/validation/test wording; use fictional identifiers.
T = {
    "negative": [
        [
            "Invoice {ref} is pending; transaction {digits} was reconciled. Build {version} passed.",
            "Ticket {ref} was closed and order {digits} was archived; release {version} is stable.",
            "The document reference is {ref}. Tracking code {digits}; software version {version}.",
            "Nomor invoice {ref} sedang diproses; transaksi {digits} berhasil. Versi {version} stabil.",
            "Tiket {ref} ditutup. Nomor dokumen {digits} sudah diverifikasi; rilis {version}.",
            "Kode pesanan {ref}, ID transaksi {digits}, dan versi aplikasi {version} tercatat.",
        ],
        [
            "Reconciliation key {digits} matches receipt {ref}; package revision {version}.",
            "Nomor arsip {ref} cocok dengan kode pelacakan {digits}; versi {version} tersedia.",
        ],
        [
            "The audit trail records {ref} as its correlation identifier, {digits} as its batch number and {version} as its revision.",
            "Untuk penelusuran sistem gunakan ID korelasi {ref}, nomor batch {digits}, serta revisi {version}.",
        ],
    ],
    "business": [
        [
            "Invoice {ref} was issued by {org} to {person} for {money}, with a {percent} discount. Payment is due on {date}.",
            "{person} submitted order {ref} to {org} for {money}. The {percent} discount expires {date}.",
            "Purchase request {ref} from {org} is approved by {person}. Total {money}; due {date}. Rebate {percent}.",
            "Tagihan {ref} dari {org} kepada {person} sebesar {money}, diskon {percent}. Jatuh tempo {date}.",
            "{person} menyetujui pesanan {ref} dari {org} senilai {money}. Potongan {percent} berlaku sampai {date}.",
            "Dokumen {ref} diterbitkan oleh {org}. Pemohon {person}; pembayaran {money} pada {date}, diskon {percent}.",
        ],
        [
            "Please settle {money} by {date} for receipt {ref}; {person} from {org} authorized a {percent} reduction.",
            "Bayar {money} selambatnya {date} untuk bukti {ref}; {person} dari {org} memberi potongan {percent}.",
        ],
        [
            "Under reference {ref}, {org} billed {person}; the balance of {money} reflects a {percent} rebate and becomes payable {date}.",
            "Berdasarkan referensi {ref}, {org} menagih {person}; saldo {money} sudah termasuk potongan {percent} dan harus lunas pada {date}.",
        ],
    ],
    "dates": [
        [
            "{person} was born on {dob}; the appointment is on {date}. Confirmation {ref}.",
            "Date of birth: {dob}. Contract signed {date}; reference {ref}. Contact {person}.",
            "On {date}, {person} registered their birth date as {dob}. Request {ref}.",
            "{person} lahir pada {dob}; jadwal verifikasi {date}. Nomor berkas {ref}.",
            "Tanggal lahir {dob}. Tanggal penerbitan {date}. Pemilik {person}. Dokumen {ref}.",
            "Pada {date}, {person} mengisi kolom tanggal lahir {dob}. Referensi {ref}.",
        ],
        [
            "Appointment {date} is unrelated to the applicant {person}'s birthday, {dob}; file {ref}.",
            "Jadwal {date} berbeda dengan hari kelahiran pemohon {person}, yaitu {dob}; arsip {ref}.",
        ],
        [
            "The application of {person} lists {dob} under birth information and {date} under review deadline (case {ref}).",
            "Formulir {person} mencatat {dob} pada data kelahiran dan {date} pada batas tinjauan (kasus {ref}).",
        ],
    ],
    "contact": [
        [
            "Contact {person} at {email} or {phone}. Deliver to {address}. Case {ref}.",
            "Please send the receipt to {email}; {person} can be reached on {phone}. Return address: {address}.",
            "{person} ({email}) requests shipment to {address}; callback {phone}; order {ref}.",
            "Hubungi {person} melalui {email} atau {phone}. Kirim ke {address}. Nomor tiket {ref}.",
            "Alamat pengiriman {address}; penerima {person}, surel {email}, telepon {phone}.",
            "{person} meminta pengiriman ke {address}. Email {email}; nomor kontak {phone}; pesanan {ref}.",
        ],
        [
            "For case {ref}, use {email} to notify {person}; their delivery point is {address} and callback is {phone}.",
            "Untuk kasus {ref}, beri kabar kepada {person} melalui {email}; tujuan paket {address} dan kontak {phone}.",
        ],
        [
            "Should delivery to {address} fail, reach {person} by {phone} or write to {email}, quoting {ref}.",
            "Jika pengiriman menuju {address} gagal, telepon {person} di {phone} atau kirim surel ke {email} dengan referensi {ref}.",
        ],
    ],
    "names": [
        [
            "{person} joined {org} in {location} on {date}.",
            "{org} hired {person} to oversee its branch in {location}.",
            "Representatives of {org} met {person} in {location} on {date}.",
            "{person} bekerja di {org} dan pindah ke {location} pada {date}.",
            "{org} menunjuk {person} untuk memimpin cabang di {location}.",
            "Perwakilan {org} bertemu {person} di {location} pada {date}.",
        ],
        [
            "The {location} office of {org} welcomed {person} on {date}.",
            "Kantor {org} di {location} menyambut {person} pada {date}.",
        ],
        [
            "Following a meeting in {location}, {person} accepted a role with {org}; start date {date}.",
            "Usai pertemuan di {location}, {person} menerima jabatan di {org}; mulai {date}.",
        ],
    ],
    "identity": [
        [
            "Applicant {person}: NIK {nik}, NPWP {tax}, account {bank}; case number {digits}.",
            "Identity record {ref} for {person}: national ID {nik}, tax ID {tax}, bank account {bank}.",
            "Document number {digits} is unrelated to NIK {nik}. Owner {person}; NPWP {tax}; rekening {bank}.",
            "Nama {person}, NIK {nik}, NPWP {tax}, rekening {bank}. Nomor transaksi {digits}.",
            "Data {person}: nomor identitas {nik}, nomor pajak {tax}, rekening {bank}; nomor dokumen {ref}.",
            "Nomor tiket {digits} bukan NIK. NIK {nik}, NPWP {tax}, rekening {bank}, pemilik {person}.",
        ],
        [
            "File {ref} identifies {person}; use NIK {nik}, NPWP {tax}, and account {bank}, not reference {digits}.",
            "Arsip {ref} milik {person}; NIK {nik}, NPWP {tax}, nomor rekening {bank}, kode referensi {digits}.",
        ],
        [
            "For identity verification, {person} provided NIK {nik} and NPWP {tax}; settlement account {bank}; submission ID {digits}.",
            "Dalam verifikasi identitas, {person} mencantumkan NIK {nik} dan NPWP {tax}; rekening pencairan {bank}; ID pengajuan {digits}.",
        ],
    ],
    "mixed": [
        [
            "Server IP {ip} processed transaction {ref} on {date}, amount {money}. Contact {email}.",
            "On {date} {org} logged request {ref} from {ip}; notify {email}.",
            "IP server {ip} memproses transaksi {ref} pada {date}, senilai {money}. Kontak {email}.",
            "Pada {date}, {org} mencatat permintaan {ref} dari {ip}; hubungi {email}.",
        ],
        [
            "Message from {ip} confirms job {ref} for {money} on {date}; reply to {email}.",
            "Pesan dari {ip} mengonfirmasi pekerjaan {ref} senilai {money} pada {date}; balas ke {email}.",
        ],
        [
            "The processing log identifies {ip} as the source, {ref} as the task key, {date} as the execution date and {email} as the notification address.",
            "Log pemrosesan mencatat {ip} sebagai sumber, {ref} sebagai kunci tugas, {date} sebagai tanggal pelaksanaan, dan {email} sebagai alamat notifikasi.",
        ],
    ],
}
LABEL = {
    "person": "PERSON",
    "org": "ORGANIZATION",
    "location": "LOCATION",
    "date": "DATE",
    "dob": "DATE_OF_BIRTH",
    "email": "EMAIL",
    "phone": "PHONE",
    "address": "ADDRESS",
    "money": "MONEY",
    "percent": "PERCENT",
    "nik": "NIK",
    "tax": "NPWP",
    "bank": "BANK_ACCOUNT",
    "ip": "IP_ADDRESS",
}
FIRST = [
    [
        "Maya",
        "Dimas",
        "Aditya",
        "Sari",
        "Raka",
        "Fitri",
        "Agus",
        "Nadia",
        "Hendra",
        "Intan",
        "Ayu",
        "Bayu",
        "Rizal",
        "Anita",
        "Tari",
        "Bima",
    ],
    ["Citra", "Naufal", "Aldo", "Laras", "Teguh", "Rina"],
    ["Fikri", "Siska", "Bagas", "Dinda", "Wahyu", "Yuni"],
]
EN_FIRST = [
    [
        "Alice",
        "Helen",
        "Marcus",
        "Henry",
        "Laura",
        "James",
        "Sophia",
        "Owen",
        "Thomas",
        "Emily",
        "Daniel",
        "Liam",
        "Grace",
        "Noah",
        "Hannah",
        "Isaac",
    ],
    ["Mila", "Ethan", "Oliver", "Ruby", "Felix", "Nora"],
    ["Clara", "Simon", "Leah", "Oscar", "Eva", "Arthur"],
]
LAST = [
    [
        "Pranoto",
        "Wijaya",
        "Maulana",
        "Sutanto",
        "Halim",
        "Kusuma",
        "Ramadhan",
        "Saputra",
        "Wibowo",
        "Hartono",
        "Prasetyo",
        "Utama",
        "Pangestu",
        "Rahayu",
    ],
    ["Kurniawan", "Santosa", "Nugraha", "Sari", "Permadi", "Putra"],
    ["Wicaksono", "Wardana", "Anggraini", "Mahendra", "Puspita", "Firdaus"],
]
EN_LAST = [
    [
        "Carter",
        "Brown",
        "Morgan",
        "Bennett",
        "Foster",
        "Evans",
        "Clark",
        "Young",
        "Harris",
        "Turner",
        "Scott",
        "Miller",
        "Green",
        "Reed",
    ],
    ["Brooks", "Fisher", "Wright", "Collins", "Cooper", "Bailey"],
    ["Parker", "Walsh", "Hayes", "Graham", "Reynolds", "Stone"],
]
ORG = [
    [
        "Cakrawala Sentosa",
        "Bumi Lestari",
        "Awan Teknologi",
        "Pusaka Mandiri",
        "Lintang Energi",
        "Sinar Utama",
        "Nusa Karya",
        "Mentari Sejahtera",
        "Northfield Analytics",
        "Evergreen Systems",
        "Silverline Research",
        "Bluewater Consulting",
        "Mapleworks Studio",
    ],
    ["Samudra Jaya", "Tunas Mandiri", "Pilar Kencana", "Redwood Logistics", "Oakridge Solutions"],
    ["Bintang Makmur", "Artha Perkasa", "Surya Abadi", "Cedarstone Partners", "Brightwell Labs"],
]
LOC = [
    [
        "Jakarta",
        "Bandung",
        "Surabaya",
        "Medan",
        "Bogor",
        "London",
        "Toronto",
        "Singapore",
        "Tokyo",
        "Paris",
    ],
    ["Semarang", "Depok", "Osaka", "Melbourne"],
    ["Malang", "Denpasar", "Dublin", "Vancouver"],
]


def row(family, split, r):
    templates = T[family][split]
    lang = r.randrange(2)
    half = len(templates) // 2
    template = (
        r.choice(templates[half:] if lang else templates[:half]) if split == 0 else templates[lang]
    )
    n = r.randrange(100000, 999999)
    p = (
        r.choice(FIRST[split] if lang else EN_FIRST[split])
        + " "
        + r.choice(LAST[split] if lang else EN_LAST[split])
    )
    org = r.choice(ORG[split])
    org = (
        (r.choice(["PT ", "CV ", "Yayasan ", ""]) + org)
        if lang
        else org + r.choice(["", " Ltd", " Group", " Inc."])
    )

    # shared date distribution for DOB and ordinary dates, independent of year.
    def date():
        y = r.choice([1972, 1986, 1995, 2001, 2004, 2019, 2024, 2026, 2027, 2030])
        m = r.randint(1, 12)
        d = r.randint(1, 28)
        months = (
            "Januari Februari Maret April Mei Juni Juli Agustus September Oktober November Desember"
            if lang
            else "January February March April May June July August September October November December"
        ).split()
        return r.choice(
            [f"{d} {months[m - 1]} {y}", f"{y}-{m:02d}-{d:02d}", f"{d:02d}-{m:02d}-{y}"]
        )

    # Prefixes and formats vary; held-out values are generated from independent RNG.
    ref = r.choice(
        [
            f"INV-{r.randint(2020, 2030)}-{n % 10000:04d}",
            f"TRX/{n}/{r.randint(1, 99)}",
            f"DOC-{n}-A",
            f"REQ-{n:06d}",
            f"{n:06d}-{r.randint(10, 999)}",
            f"{n:06d}{r.randrange(10**6):06d}",
        ]
    )
    local = p.lower().replace(" ", r.choice([".", "_", "-", "+"]))
    email = (
        local
        + r.choice(["", str(n % 100)])
        + "@"
        + r.choice(["example.org", "example.com", "example.net"])
    )
    loc = r.choice(LOC[split])
    address = r.choice(
        [
            f"Jalan Contoh No. {n % 500 + 1}, {loc}",
            f"Blok {r.choice('ABCDEF')} {n % 100}, Kota {loc}",
            f"{n % 500 + 1} Sample Avenue, {loc}",
        ]
        if lang
        else [
            f"{n % 500 + 1} Example Street, {loc}",
            f"{n % 500 + 1} Sample Avenue, Suite {n % 90 + 1}, {loc}",
        ]
    )
    values = {
        "person": p,
        "org": org,
        "location": loc,
        "date": date(),
        "dob": date(),
        "ref": ref,
        "digits": "000000" + str(n) + str(r.randrange(10000)).zfill(4),
        "version": f"{r.randint(1, 9)}.{r.randint(0, 99)}.{r.randint(0, 99)}",
        "email": email,
        "address": address,
        "phone": diverse_value("PHONE", r, lang),
        "money": diverse_value("MONEY", r, lang),
        "percent": f"{r.randint(1, 90)}%",
        "ip": diverse_value("IP_ADDRESS", r, lang),
        "nik": diverse_value("NIK", r, lang),
        "tax": diverse_value("NPWP", r, lang),
        "bank": diverse_value("BANK_ACCOUNT", r, lang),
    }
    text = ""
    spans = []
    start = 0
    for match in re.finditer(r"\{(\w+)\}", template):
        text += template[start : match.start()]
        k = match[1]
        v = values[k]
        lo = len(text)
        text += v
        if k in LABEL:
            spans.append({"start": lo, "end": len(text), "type": LABEL[k]})
        start = match.end()
    text += template[start:]
    return {
        "text": text,
        "spans": spans,
        "annotated_types": list(TYPES),
        "source": "hard_negative" if family == "negative" else "context_" + family,
        "language": "id" if lang else "en",
    }


def main():
    out = Path("data/context")
    out.mkdir(exist_ok=True, parents=True)
    seen = set()
    manifest = {}
    # Old corpus preserves original ordering, including training teacher cache alignment.
    for split, idx, count in [("train", 0, 8400), ("validation", 1, 1050), ("test", 2, 1050)]:
        rows = list(read_jsonl(Path("data/corpus") / (split + ".jsonl")))
        seen.update(x["text"] for x in rows)
        old = len(rows)
        rng = random.Random(451 + idx)
        added = 0
        families = list(T)
        while added < count:
            family = families[added % len(families)]
            x = row(family, idx, rng)
            if x["text"] in seen:
                continue
            tags_from_spans(x["text"], x["spans"])
            seen.add(x["text"])
            rows.append(x)
            added += 1
        p = out / (split + ".jsonl")
        with p.open("w") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        manifest[split] = {
            "rows": len(rows),
            "old": old,
            "sources": dict(collections.Counter(x["source"] for x in rows)),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
