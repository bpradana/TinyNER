"""Sequential context training and evaluation. Run from the repository root."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
VARIANTS = ("nano", "small", "base")


def run(module, *args, log=None):
    subprocess.run(
        [sys.executable, "-m", module, *map(str, args)],
        check=True,
        stdout=log,
        stderr=subprocess.STDOUT if log else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    runs = Path("runs/context")
    for name in VARIANTS:
        if (runs / name).exists():
            parser.error(f"Use a fresh run directory for {name}")
    runs.mkdir(parents=True, exist_ok=True)
    if not Path("data/cpu/train.jsonl").exists():
        run(
            "tinyner.cli",
            "prepare",
            "--output",
            "data/cpu",
            "--synthetic",
            6000,
            "--public",
            "--limit",
            1500,
        )
    if not Path("data/corpus/train.jsonl").exists():
        run("tinyner.prepare_corpus")
    if not all(Path("runs/corpus/teacher/teacher.npy" + ext).exists() for ext in ("", ".json")):
        run("tinyner.teacher_corpus")
    run("tinyner.prepare_context")
    for name in VARIANTS:
        out = runs / "exports" / name
        with (runs / f"{name}.log").open("w") as log:
            run(
                "tinyner.train_context",
                name,
                "--epochs",
                args.epochs,
                "--limit",
                14000,
                "--batch",
                48 if name == "base" else 64,
                "--device",
                args.device,
                log=log,
            )
        run("tinyner.cli", "export", runs / name / "best.ckpt", "--output", out)
        for suite in ("manual", "regressions"):
            run(
                "evaluation.evaluate_context",
                out,
                f"evaluation/{suite}.jsonl",
                "--examples",
                "--output",
                out / f"{suite}.json",
            )
        for precision in ("fp32", "int8"):
            run(
                "evaluation.evaluate_context",
                out,
                "data/context/test.jsonl",
                "--precision",
                precision,
                "--output",
                out / f"eval.{precision}.json",
            )
    run("evaluation.benchmark", *(runs / "exports" / v for v in VARIANTS))


if __name__ == "__main__":
    main()
