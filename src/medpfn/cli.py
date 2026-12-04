"""CSV command-line interface; no fitting context is serialized."""

import argparse
import json
import os
import sys
import tempfile
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from . import MedPFNGenerator, SamplerConfig, __version__, available_scorers


def parser():
    root = argparse.ArgumentParser(
        prog="medpfn", description="Generate local synthetic tables with frozen TabPFN v2.5."
    )
    root.add_argument("--version", action="version", version=f"MedPFN {__version__}")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="check installation without downloading model weights")
    gen = commands.add_parser("generate", help="generate a synthetic CSV from a training CSV")
    gen.add_argument("--input", type=Path, required=True, help="training rows only")
    gen.add_argument("--output", type=Path, required=True)
    gen.add_argument("--target", required=True, help="classification target column")
    gen.add_argument("--rows", type=int, required=True)
    gen.add_argument("--categorical", action="append", default=[], metavar="COLUMN")
    gen.add_argument("--drop-column", action="append", default=[], metavar="COLUMN")
    gen.add_argument("--class-balance", choices=["empirical", "balanced"], default="empirical")
    gen.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    gen.add_argument(
        "--scorer", choices=sorted(available_scorers()), default="tabpfn", help="default: tabpfn"
    )
    gen.add_argument(
        "--checkpoint", type=Path, help="local trusted classifier checkpoint for the scorer"
    )
    gen.add_argument("--max-context-rows", type=int, default=1024)
    gen.add_argument("--seed", type=int, default=42)
    defaults = asdict(SamplerConfig())
    gen.add_argument("--steps", type=int, default=defaults["steps"])
    gen.add_argument("--step-size", type=float, default=defaults["step_size"])
    gen.add_argument(
        "--regularization", type=float, default=None, help="default: 1 / encoded dimension"
    )
    gen.add_argument("--covariance-floor", type=float, default=defaults["covariance_floor"])
    gen.add_argument(
        "--initialization", choices=["gaussian", "class_gaussian", "bootstrap"], default="gaussian"
    )
    gen.add_argument("--noise-multiplier", type=float, default=defaults["noise_multiplier"])
    gen.add_argument("--bootstrap-jitter", type=float, default=defaults["bootstrap_jitter"])
    gen.add_argument("--batch-size", type=int, default=defaults["batch_size"])
    gen.add_argument(
        "--no-bounds", action="store_true", help="allow numeric outputs outside training bounds"
    )
    gen.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    gen.add_argument("--quiet", action="store_true", help="hide progress and success messages")
    return root


def _installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _write_csv(frame, path, overwrite):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".medpfn-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            frame.to_csv(stream, index=False)
        if overwrite:
            os.replace(temporary, path)
        else:
            # Atomic no-clobber publication on the same filesystem.
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    root = parser()
    args = root.parse_args(argv)
    if args.command == "doctor":
        print(
            json.dumps(
                {
                    "medpfn": __version__,
                    "backbone": "TabPFN v2.5",
                    "scorers": sorted(available_scorers()),
                    "tabpfn_package": _installed("tabpfn"),
                    "tabicl_package": _installed("tabicl"),
                    "torch": torch.__version__,
                    "cuda_available": torch.cuda.is_available(),
                },
                indent=2,
            )
        )
        return 0
    try:
        if args.rows < 1:
            raise ValueError("--rows must be positive")
        if args.input.resolve() == args.output.resolve():
            raise ValueError("input and output must be different files")
        if args.output.exists() and not args.overwrite:
            raise FileExistsError("output exists; choose another path or pass --overwrite")
        config = SamplerConfig(
            steps=args.steps,
            step_size=args.step_size,
            regularization=args.regularization,
            covariance_floor=args.covariance_floor,
            initialization=args.initialization,
            noise_multiplier=args.noise_multiplier,
            bootstrap_jitter=args.bootstrap_jitter,
            batch_size=args.batch_size,
            enforce_bounds=not args.no_bounds,
        )
        data = pd.read_csv(args.input)
        if args.target in args.drop_column:
            raise ValueError("cannot drop the target column")
        unknown = set(args.drop_column) - set(data.columns)
        if unknown:
            raise ValueError(f"unknown columns to drop: {sorted(unknown)}")
        data = data.drop(columns=args.drop_column)
        with MedPFNGenerator(
            config=config,
            device=args.device,
            random_state=args.seed,
            checkpoint=args.checkpoint,
            scorer=args.scorer,
            max_context_rows=args.max_context_rows,
        ) as model:
            model.fit(data, target=args.target, categorical_columns=args.categorical)
            with tqdm(total=0, desc="Generating", unit="step", disable=args.quiet) as bar:

                def update(done, total):
                    bar.total = total
                    bar.update(done - bar.n)

                result = model.sample(args.rows, class_balance=args.class_balance, progress=update)
        _write_csv(result, args.output, args.overwrite)
        if not args.quiet:
            print(f"Wrote {len(result)} synthetic rows to {args.output}", file=sys.stderr)
        return 0
    except KeyboardInterrupt:
        print("Generation interrupted.", file=sys.stderr)
        return 130
    except (ValueError, TypeError, OSError, RuntimeError, FloatingPointError) as error:
        print(f"medpfn: {error}", file=sys.stderr)
        return 1
