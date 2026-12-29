"""Command-line entry point."""

from __future__ import annotations

import argparse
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
from radar.demo import run_demo
from radar.doctor import DoctorReport, doctor
from radar.errors import RadarError
from radar.inference.config import load_collection_config
from radar.inference.providers import provider_catalog, provider_status_catalog
from radar.inference.workflow import collect
from radar.io import (
    ColumnSpec,
    append_csv_predictions,
    load_dataset,
    read_columns_with_fingerprint,
)
from radar.pipeline import RadarPipeline
from radar.runs import compare_runs, verify_run


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="radar",
        description="Repair, Adopt, and Diagnose After Recalibration.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--json-errors",
        action="store_true",
        help="emit expected failures as stable JSON objects",
    )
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
    collect.add_argument(
        "--resume",
        action="store_true",
        help="reuse an exact-matching private checkpoint and retry unfinished jobs",
    )
    collect.add_argument(
        "--keep-checkpoint",
        action="store_true",
        help="retain the private checkpoint after successful collection",
    )

    providers = subparsers.add_parser(
        "providers",
        help="list maintained inference providers and capabilities",
    )
    providers.add_argument(
        "--provider",
        choices=tuple(str(record["type"]) for record in provider_catalog()),
        help="show one provider type",
    )
    providers.add_argument(
        "--protocol",
        choices=(
            "openai_compatible",
            "azure_openai",
            "anthropic",
            "google",
            "bedrock",
            "sagemaker",
            "azure_ml",
            "vertex_endpoint",
            "transformers",
        ),
    )
    providers.add_argument(
        "--deployment",
        choices=("hosted_api", "managed_endpoint", "self_hosted", "local_model"),
        help="filter by deployment class",
    )
    providers.add_argument("--status", action="store_true", help="include local dependency status")
    providers.add_argument("--format", choices=("json", "table"), default="json")

    diagnose = subparsers.add_parser(
        "doctor",
        help="check configuration, data, dependencies, and credentials without network access",
    )
    diagnose.add_argument("config", type=Path)
    diagnose.add_argument("--format", choices=("text", "json"), default="text")

    demo = subparsers.add_parser(
        "demo",
        help="create and run a deterministic credential-free RADAR project",
    )
    demo.add_argument("directory", type=Path)
    demo.add_argument("--seed", type=int, default=2027)
    demo.add_argument("--quick", action="store_true", help="use a smaller smoke-test dataset")

    verify = subparsers.add_parser(
        "verify",
        help="verify an immutable RADAR run and all artifact digests",
    )
    verify.add_argument("run_directory", type=Path)

    compare = subparsers.add_parser(
        "compare",
        help="compare two verified RADAR runs descriptively",
    )
    compare.add_argument("baseline", type=Path)
    compare.add_argument("target", type=Path)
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


def _provider_records(args: argparse.Namespace) -> tuple[dict[str, object], ...]:
    records = (
        provider_status_catalog() if args.status or args.format == "table" else provider_catalog()
    )
    return tuple(
        record
        for record in records
        if (args.provider is None or record["type"] == args.provider)
        and (args.protocol is None or record["protocol"] == args.protocol)
        and (args.deployment is None or record["deployment"] == args.deployment)
    )


def _print_provider_table(records: tuple[dict[str, object], ...]) -> None:
    if not records:
        print("No providers matched.")
        return
    headers = (
        "TYPE",
        "DEPLOYMENT",
        "PROTOCOL",
        "INSTALLED",
        "LOGPROBS",
        "AIR-GAPPED",
        "NAME",
    )
    rows = [
        (
            str(record["type"]),
            str(record["deployment"]),
            str(record["protocol"]),
            "yes" if record["installed"] else "no",
            str(record["token_logprobs"]),
            "yes" if record["air_gapped"] else "no",
            str(record["display_name"]),
        )
        for record in records
    ]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    print("  ".join(value.ljust(widths[index]) for index, value in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def _print_doctor(report: DoctorReport, output_format: str) -> None:
    if output_format == "json":
        print(json.dumps(report.to_dict(), sort_keys=True))
        return
    print(f"RADAR doctor: {'ready' if report.ready else 'not ready'} ({report.kind})")
    labels = {"pass": "PASS", "warning": "WARN", "error": "FAIL"}
    for check in report.checks:
        print(f"[{labels[check.status]}] {check.name}: {check.message}")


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
            collection_result = collect(
                load_collection_config(args.config),
                resume=args.resume,
                keep_checkpoint=args.keep_checkpoint,
            )
            print(
                json.dumps(
                    {
                        "manifest": (
                            None
                            if collection_result.manifest_path is None
                            else str(collection_result.manifest_path)
                        ),
                        "output": str(collection_result.output_path),
                        "summary": collection_result.summary,
                    },
                    sort_keys=True,
                )
            )
        elif args.command == "providers":
            records = _provider_records(args)
            if args.format == "table":
                _print_provider_table(records)
            else:
                print(
                    json.dumps(
                        {
                            "schema": (
                                "radar-provider-status-v2"
                                if args.status
                                else "radar-provider-catalog-v2"
                            ),
                            "providers": records,
                        },
                        sort_keys=True,
                    )
                )
        elif args.command == "doctor":
            report = doctor(args.config)
            _print_doctor(report, args.format)
            return 0 if report.ready else 2
        elif args.command == "demo":
            result = run_demo(args.directory, seed=args.seed, quick=args.quick)
            print(
                json.dumps(
                    {
                        "config": str(result.config_path),
                        "output_dir": str(result.run.output_dir),
                        "project_dir": str(result.project_dir),
                        "summary": result.run.summary,
                    },
                    sort_keys=True,
                )
            )
        elif args.command == "verify":
            print(json.dumps(verify_run(args.run_directory).to_dict(), sort_keys=True))
        elif args.command == "compare":
            print(
                json.dumps(
                    compare_runs(args.baseline, args.target),
                    sort_keys=True,
                )
            )
        return 0
    except RadarError as exc:
        message = (
            json.dumps({"error": exc.to_dict()}, sort_keys=True)
            if args.json_errors
            else f"error: {exc}"
        )
        print(message, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
