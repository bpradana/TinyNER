import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .config import CONFIGS
from .data import prepare, read_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tinyner")
    commands = parser.add_subparsers(dest="cmd", required=True)

    command = commands.add_parser("prepare")
    command.add_argument("--output", default="data")
    command.add_argument("--synthetic", type=int, default=12000)
    command.add_argument("--public", action="store_true")
    command.add_argument("--limit", type=int, default=5000)
    command.add_argument("--extra")

    command = commands.add_parser("teacher")
    command.add_argument("--data", default="data")
    command.add_argument("--output", default="runs/teacher")
    command.add_argument("--name", default="FacebookAI/xlm-roberta-base")
    command.add_argument("--epochs", type=int, default=3)
    command.add_argument("--batch-size", type=int, default=4)
    command.add_argument("--device", default="auto")
    command.add_argument("--unfreeze", action="store_true")

    command = commands.add_parser("cache-teacher")
    command.add_argument("checkpoint")
    command.add_argument("--data", default="data")
    command.add_argument("--output", default="data/teacher.npy")
    command.add_argument("--batch-size", type=int, default=4)
    command.add_argument("--device", default="auto")

    command = commands.add_parser("train")
    command.add_argument("variant", choices=CONFIGS)
    command.add_argument("--data", default="data")
    command.add_argument("--output")
    command.add_argument("--epochs", type=int, default=20)
    command.add_argument("--batch-size", type=int, default=16)
    command.add_argument("--device", default="auto")
    command.add_argument("--teacher")
    command.add_argument("--resume")

    command = commands.add_parser("export")
    command.add_argument("checkpoint")
    command.add_argument("--output", required=True)

    command = commands.add_parser("infer")
    command.add_argument("bundle")
    command.add_argument("text", nargs="?")
    command.add_argument("--precision", choices=["fp32", "int8"], default="int8")

    command = commands.add_parser("evaluate")
    command.add_argument("bundle")
    command.add_argument("--data", default="data/test.jsonl")
    command.add_argument("--precision", choices=["fp32", "int8"], default="int8")
    command.add_argument("--output")

    command = commands.add_parser("benchmark")
    command.add_argument("bundle")
    command.add_argument("--data", default="data/test.jsonl")
    command.add_argument("--precision", choices=["fp32", "int8"], default="int8")
    command.add_argument("--limit", type=int, default=200)
    command.add_argument("--threads", type=int, default=1)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "prepare":
        print(
            json.dumps(
                prepare(args.output, args.synthetic, args.public, args.limit, args.extra), indent=2
            )
        )
    elif args.cmd == "teacher":
        from .teacher import train_teacher

        print(
            train_teacher(
                args.data,
                args.output,
                args.epochs,
                args.batch_size,
                args.device,
                args.name,
                not args.unfreeze,
            )
        )
    elif args.cmd == "cache-teacher":
        from .teacher import cache_teacher

        print(cache_teacher(args.checkpoint, args.data, args.output, args.batch_size, args.device))
    elif args.cmd == "train":
        from .training import train

        print(
            train(
                args.variant,
                args.data,
                args.output or f"runs/{args.variant}",
                args.epochs,
                args.batch_size,
                args.device,
                args.teacher,
                resume=args.resume,
            )
        )
    elif args.cmd == "export":
        from .export import export

        print(json.dumps(export(args.checkpoint, args.output), indent=2))
    else:
        run_inference(args)


def run_inference(args: argparse.Namespace) -> None:
    from .metrics import Metrics
    from .runtime import Runtime

    runtime = Runtime(args.bundle, args.precision, getattr(args, "threads", 1))
    if args.cmd == "infer":
        text = args.text if args.text is not None else sys.stdin.read()
        predictions = [asdict(entity) for entity in runtime.extract(text)]
        print(json.dumps(predictions, ensure_ascii=False, indent=2))
        return

    if args.cmd == "benchmark":
        benchmark(runtime, args)
        return

    metrics = Metrics()
    for row in read_jsonl(args.data):
        metrics.update(runtime.extract(row["text"]), row)
    result = json.dumps(metrics.result(), indent=2)
    if args.output:
        Path(args.output).write_text(result)
    print(result)


def benchmark(runtime, args: argparse.Namespace) -> None:
    from itertools import islice

    import numpy as np

    from .schema import tokenize

    rows = list(islice(read_jsonl(args.data), args.limit))
    if not rows:
        raise ValueError("Empty benchmark data")
    for row in rows[:10]:
        runtime.extract(row["text"])
    elapsed = []
    token_count = 0
    for row in rows:
        start = time.perf_counter()
        runtime.extract(row["text"])
        elapsed.append(time.perf_counter() - start)
        token_count += len(tokenize(row["text"]))
    print(
        json.dumps(
            {
                "samples": len(rows),
                "tokens": token_count,
                "threads": args.threads,
                "p50_ms": float(np.percentile(elapsed, 50) * 1000),
                "p95_ms": float(np.percentile(elapsed, 95) * 1000),
                "tokens_per_second": token_count / sum(elapsed),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
