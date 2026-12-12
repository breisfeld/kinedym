"""Immutable, renderer-neutral specifications for estimation diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from kinedym.gui.estimation_result import EstimationResult
from kinedym.study_models import StudyModelError

ESTIMATION_DIAGNOSTIC_SPEC_SCHEMA = "kinedym.estimation-diagnostic-spec/v1"


class EstimationDiagnosticKind(StrEnum):
    TRACE = "trace"
    POSTERIOR = "posterior"
    RANK = "rank"
    FOREST = "forest"
    AUTOCORRELATION = "autocorrelation"


@dataclass(frozen=True, slots=True)
class EstimationDiagnosticSpec:
    """A reproducible request that contains no plotting-library objects."""

    run_id: str
    samples_artifact_id: str
    kind: EstimationDiagnosticKind
    variables: tuple[str, ...]
    credible_probability: float = 0.94
    combined_chains: bool = False

    def to_json(self) -> dict[str, object]:
        return {
            "schema": ESTIMATION_DIAGNOSTIC_SPEC_SCHEMA,
            "run_id": self.run_id,
            "samples_artifact_id": self.samples_artifact_id,
            "kind": self.kind.value,
            "variables": list(self.variables),
            "credible_probability": self.credible_probability,
            "combined_chains": self.combined_chains,
        }


def estimation_diagnostic_spec(
    result: EstimationResult,
    kind: EstimationDiagnosticKind,
    *,
    variables: tuple[str, ...] | None = None,
    credible_probability: float = 0.94,
    combined_chains: bool = False,
) -> EstimationDiagnosticSpec:
    """Build a checked diagnostic request pinned to immutable sample evidence."""

    available = tuple(column.name for column in result.columns)
    selected = available if variables is None else variables
    if not selected:
        raise StudyModelError("an estimation diagnostic requires at least one variable")
    if len(set(selected)) != len(selected):
        raise StudyModelError("estimation diagnostic variables must be unique")
    unknown = set(selected) - set(available)
    if unknown:
        names = ", ".join(sorted(unknown))
        raise StudyModelError(f"unknown posterior variables: {names}")
    if not 0.0 < credible_probability < 1.0:
        raise StudyModelError(
            "credible probability must be strictly between zero and one"
        )
    return EstimationDiagnosticSpec(
        result.run_id,
        result.samples_artifact_id,
        kind,
        selected,
        credible_probability,
        combined_chains,
    )
