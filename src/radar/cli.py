"""Command-line entry point."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

from radar._version import __version__
from radar.calibrators import (
    BaseCalibrator,
    IsotonicCalibrator,
    PAICCalibrator,
    PlattCalibrator,
    TemperatureCalibrator,
    load_calibrator,
    save_calibrator,
)
from radar.config import load_config
from radar.errors import RadarError
from radar.inference.config import load_collection_config
from radar.inference.providers import provider_catalog
from radar.inference.workflow import execute_collection
from radar.io import (
    ColumnSpec,
    append_csv_predictions,
    load_dataset,
    read_columns_with_fingerprint,
)
from radar.pipeline import RadarPipeline


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="radar",
        description="Repair, Adopt, and Diagnose After Recalibration.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="validate a pipeline configuration")
    validate.add_argument("config", type=Path)

    run = subparsers.add_parser("run", help="run the complete RADAR workflow")
    run.add_argument("config", type=Path)
    run.add_argument("--output", type=Path, help="override output_dir without modifying YAML")

    fit = subparsers.add_parser("fit", help="fit one standalone recalibration map")
    fit.add_argument("input", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument(
        "--method",
        choices=("paic", "isotonic", "temperature", "platt"),
        default="paic",
    )
    fit.add_argument("--prompt-column", default="prompt_id")
    fit.add_argument("--score-column", default="score")
    fit.add_argument(
        "--target-column",
        default=None,
        help="probe column for PAIC; label column for supervised methods",
    )

    apply = subparsers.add_parser("apply", help="apply a saved map to a CSV table")
    apply.add_argument("model", type=Path)
    apply.add_argument("input", type=Path)
    apply.add_argument("output", type=Path)
    apply.add_argument("--score-column", default="score")
    apply.add_argument("--output-column", default="radar_score")

    collect = subparsers.add_parser(
        "collect",
        help="collect confidence signals from an explicit inference backend",
    )
    collect.add_argument("config", type=Path)

    subparsers.add_parser(
        "providers",
        help="list maintained inference providers and capabilities",
    )
    return parser


def _fit(args: argparse.Namespace) -> None:
    target_column = args.target_column or ("probe" if args.method == "paic" else "label")
    columns = ColumnSpec(
        prompt_id=args.prompt_column,
        score=args.score_column,
        label=target_column,
        probe=target_column,
        row_id=None,
    )
    if args.method == "paic":
        data = load_dataset(args.input, columns, include_probe=True)
        model: BaseCalibrator = PAICCalibrator().fit(
            data.scores,
            data.require_probe(),
            prompt_ids=data.prompt_ids,
        )
    else:
        data = load_dataset(args.input, columns, include_labels=True)
        model_class = {
            "isotonic": IsotonicCalibrator,
            "temperature": TemperatureCalibrator,
            "platt": PlattCalibrator,
        }[args.method]
        model = model_class().fit(
            data.scores,
            data.require_labels(),
            sample_weight=data.weights,
        )
    save_calibrator(model, args.output)
    print(json.dumps({"model": str(args.output), "method": args.method}, sort_keys=True))


def _apply(args: argparse.Namespace) -> None:
    model = load_calibrator(args.model)
    raw, fingerprint = read_columns_with_fingerprint(args.input, (args.score_column,))
    try:
        scores = np.asarray(raw[args.score_column], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RadarError(f"{args.input} contains a nonnumeric score") from exc
    predictions = model.predict(scores)
    append_csv_predictions(
        args.input,
        args.output,
        predictions,
        column_name=args.output_column,
        expected_fingerprint=fingerprint,
    )
    print(json.dumps({"output": str(args.output), "rows": len(predictions)}, sort_keys=True))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "validate":
            load_config(args.config)
            print(json.dumps({"config": str(args.config), "valid": True}, sort_keys=True))
        elif args.command == "run":
            run_result = RadarPipeline.from_yaml(args.config).run(output_dir=args.output)
            print(
                json.dumps(
                    {
                        "output_dir": str(run_result.output_dir),
                        "summary": run_result.summary,
                    },
                    sort_keys=True,
                )
            )
        elif args.command == "fit":
            _fit(args)
        elif args.command == "apply":
            _apply(args)
        elif args.command == "collect":
            collection_result = asyncio.run(execute_collection(load_collection_config(args.config)))
            print(
                json.dumps(
                    {
                        "output": str(collection_result.output_path),
                        "summary": collection_result.summary,
                    },
                    sort_keys=True,
                )
            )
        elif args.command == "providers":
            print(
                json.dumps(
                    {
                        "schema": "radar-provider-catalog-v1",
                        "providers": provider_catalog(),
                    },
                    sort_keys=True,
                )
            )
        return 0
    except RadarError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
