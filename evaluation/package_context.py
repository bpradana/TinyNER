"""Build public archives from an explicit allowlist. Never include training state."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def package(edge=False):
    Path("dist").mkdir(exist_ok=True)
    target = Path("dist/tinyner-edge.zip" if edge else "dist/tinyner.zip")
    files = [
        Path(p)
        for p in (
            "pyproject.toml",
            "uv.lock",
            ".python-version",
            "README.md",
            "LICENSE",
            "NOTICES.md",
        )
    ]
    files.extend(Path("src/tinyner").glob("*.py"))
    files.extend(Path("docs").glob("*.md"))
    files.extend(Path("docs").glob("*.png"))
    if not edge:
        for pattern in ("tests/*.py", "evaluation/*.py", "evaluation/*.jsonl"):
            files.extend(Path().glob(pattern))
    for p in Path("releases").glob("*/*"):
        if edge and p.name not in ("manifest.json", "encoder.int8.onnx", "crf.npz"):
            continue
        if p.suffix in (".json", ".npz", ".onnx", ".txt"):
            files.append(p)
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for p in sorted(files):
            archive.write(p, Path("tinyner") / p)
    print(target)


if __name__ == "__main__":
    package()
    package(edge=True)
