"""Export complete tables from typed, re-verified Run results."""

from collections.abc import Iterable
from pathlib import Path

from kinedym.analysis_export import CsvCell, write_study_csv
from kinedym.estimation_result import EstimationResult
from kinedym.gui.forward_result import ForwardResult
from kinedym.gui.morris_confirmation_view import HEADERS, confirmation_rows
from kinedym.gui.posterior_predictive_result import PosteriorPredictiveResult
from kinedym.gui.sensitivity_result import SensitivityResult, metric_indices
from kinedym.ir import SensitivityMethod

type TabularResult = (
    ForwardResult | EstimationResult | SensitivityResult | PosteriorPredictiveResult
)
type CsvTable = tuple[tuple[str, ...], Iterable[tuple[CsvCell, ...]]]


def result_artifact_id(result: TabularResult) -> str:
    if isinstance(result, EstimationResult):
        return result.samples_artifact_id
    return result.artifact_id


def write_analysis_csv(
    root: str, result: TabularResult, destination: Path
) -> tuple[Path, int]:
    """Write the complete primary result table with its artifact identity."""
    headers, rows = _result_table(result)
    identity = (result.run_id, result_artifact_id(result))
    return write_study_csv(
        root,
        destination,
        ("Run ID", "Artifact ID", *headers),
        ((*identity, *row) for row in rows),
    )


def _result_table(result: TabularResult) -> CsvTable:
    if isinstance(result, ForwardResult):
        columns = result.columns
        headers = (
            "Member",
            *(
                f"{item.kind.value}: {item.name} [{item.unit or 'unit not declared'}]"
                for item in columns
            ),
        )
        return headers, (
            (member, *row)
            for member, row in enumerate(
                zip(*(item.values for item in columns), strict=True), 1
            )
        )
    if isinstance(result, EstimationResult):
        return (
            (
                "Chain",
                "Draw",
                "Inference qualification",
                *(item.name for item in result.columns),
            ),
            (
                (
                    chain + 1,
                    draw + 1,
                    result.inference_qualification.value,
                    *(item.values[chain][draw] for item in result.columns),
                )
                for chain in range(result.chain_count)
                for draw in range(result.draw_count)
            ),
        )
    if isinstance(result, PosteriorPredictiveResult):
        return (
            (
                "Source Run ID",
                "Source posterior artifact ID",
                "Chain",
                "Draw",
                "Time",
                *(item.name for item in result.outputs),
            ),
            (
                (
                    result.source_run_id,
                    result.source_artifact_id,
                    chain + 1,
                    draw + 1,
                    time,
                    *(item.values[chain][draw][index] for item in result.outputs),
                )
                for chain in range(result.chain_count)
                for draw in range(result.draw_count)
                for index, time in enumerate(result.times)
            ),
        )
    level = "Group" if result.grouping is not None else "Parameter"
    if result.confirmation is not None:
        return (
            (HEADERS[0], level, *HEADERS[2:]),
            (row.cells for row in confirmation_rows(result.confirmation)),
        )
    quantities = (
        (
            "First-order index",
            "First-order half-width",
            "Total-order index",
            "Total-order half-width",
        )
        if result.method is SensitivityMethod.SOBOL
        else (
            "Mean absolute effect",
            "Mean absolute effect half-width",
            "Sigma",
            "Sigma half-width",
        )
    )
    return (
        ("Metric", level, "Confidence level", *quantities),
        (
            (
                metric.name,
                index.label,
                result.confidence_level,
                index.primary,
                index.primary_confidence,
                index.secondary,
                index.secondary_confidence,
            )
            for metric in result.metrics
            for index in metric_indices(metric)
        ),
    )
