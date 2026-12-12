"""Internal worker for expensive diagnostic rendering and report export."""

from __future__ import annotations

import io
import json
import math
import sys
from collections.abc import Mapping

from kinedym.estimation_result import EstimationResult, PosteriorColumn
from kinedym.gui.estimation_diagnostics import (
    EstimationDiagnosticKind,
    EstimationDiagnosticSpec,
    estimation_diagnostic_spec,
)


def diagnostic_request(
    result: EstimationResult, spec: EstimationDiagnosticSpec
) -> bytes:
    columns = {column.name: column for column in result.columns}
    return json.dumps(
        {
            "operation": "diagnostic",
            "run_id": result.run_id,
            "samples_artifact_id": result.samples_artifact_id,
            "task": result.task,
            "model": result.model,
            "specification": spec.to_json(),
            "columns": {name: columns[name].values for name in spec.variables},
        },
        allow_nan=False,
    ).encode("utf-8")


def _text(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"presentation {key} must be nonempty text")
    return value


def _mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError("presentation data must be an object")
    return value


def _matrix(value: object) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("posterior chains must be nonempty arrays")
    rows: list[tuple[float, ...]] = []
    for row in value:
        if not isinstance(row, list) or not row:
            raise ValueError("posterior draws must be nonempty arrays")
        numbers: list[float] = []
        for number in row:
            if (
                isinstance(number, bool)
                or not isinstance(number, (int, float))
                or not math.isfinite(number)
            ):
                raise ValueError("posterior draws must be finite numbers")
            numbers.append(float(number))
        rows.append(tuple(numbers))
    if len({len(row) for row in rows}) != 1:
        raise ValueError("posterior chains must have equal lengths")
    return tuple(rows)


def _render_diagnostic(payload: Mapping[str, object]) -> bytes:
    from kinedym.gui.estimation_diagnostic_view import EstimationDiagnosticRenderer

    raw = _mapping(payload.get("columns"))
    if not 1 <= len(raw) <= 4:
        raise ValueError("select between one and four diagnostic variables")
    columns = tuple(
        PosteriorColumn(name, _matrix(value)) for name, value in raw.items()
    )
    if len({(column.chain_count, column.draw_count) for column in columns}) != 1:
        raise ValueError("posterior variables must have equal dimensions")
    result = EstimationResult(
        _text(payload, "run_id"),
        "summary",
        _text(payload, "samples_artifact_id"),
        "checkpoint",
        _text(payload, "task"),
        _text(payload, "model"),
        "diagnostic",
        None,
        "unassessed",
        (),
        columns,
    )
    raw_spec = _mapping(payload.get("specification"))
    if (
        _text(raw_spec, "run_id") != result.run_id
        or _text(raw_spec, "samples_artifact_id") != result.samples_artifact_id
    ):
        raise ValueError("diagnostic identity differs from posterior input")
    variables = raw_spec.get("variables")
    probability = raw_spec.get("credible_probability")
    combined = raw_spec.get("combined_chains")
    if not isinstance(variables, list) or not all(
        isinstance(name, str) for name in variables
    ):
        raise ValueError("diagnostic variables must be names")
    if (
        isinstance(probability, bool)
        or not isinstance(probability, (int, float))
        or not isinstance(combined, bool)
    ):
        raise ValueError("invalid diagnostic options")
    spec = estimation_diagnostic_spec(
        result,
        EstimationDiagnosticKind(_text(raw_spec, "kind")),
        variables=tuple(variables),
        credible_probability=float(probability),
        combined_chains=combined,
    )
    figure = EstimationDiagnosticRenderer().render(result, spec)
    figure.set_size_inches(10, max(4, min(12, 3 * len(columns))))
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110)
    return buffer.getvalue()


def main(arguments: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if arguments is None else arguments
    if arguments != ["--request-stdin"]:
        print("presentation worker requires a local stdin request", file=sys.stderr)
        return 2
    try:
        payload = _mapping(json.loads(sys.stdin.buffer.read()))
        operation = _text(payload, "operation")
        if operation == "diagnostic":
            output = _render_diagnostic(payload)
        elif operation in {"html", "pdf"}:
            from PySide6.QtWidgets import QApplication

            from kinedym.gui.report_export import ReportHtmlExporter
            from kinedym.gui.report_pdf_export import ReportPdfExporter

            application = QApplication.instance() or QApplication([])
            root, report_id = _text(payload, "study_root"), _text(payload, "report_id")
            exported = (
                ReportHtmlExporter().export(root, report_id)
                if operation == "html"
                else ReportPdfExporter().export(root, report_id)
            )
            output = json.dumps(
                {"path": str(exported.path), "report_id": exported.report_id}
            ).encode("utf-8")
            application.processEvents()
        else:
            raise ValueError("unsupported presentation operation")
        sys.stdout.buffer.write(output)
        sys.stdout.buffer.flush()
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
