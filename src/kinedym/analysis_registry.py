"""Typed discovery boundary for engine-supported forward analyses."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

import numpy as np

from kinedym.analysis import DEFAULT_MONTE_CARLO_SEED, default_forward_integration
from kinedym.checker import check_document
from kinedym.compiler import build_program_ir
from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.ir import ForwardNumericalSettingIR, ProgramIR, SensitivityMethod
from kinedym.lexer.scanner import lex
from kinedym.morris_confirmation import (
    MORRIS_CONFIRMATION_STREAM_POLICY,
    MorrisConfirmationPlan,
    morris_population_confirmation_plan,
)
from kinedym.parser.parser import parse_tokens
from kinedym.result_bundle import sha256_bytes
from kinedym.sensitivity_groups import SensitivityGrouping, resolve_sensitivity_groups
from kinedym.sensitivity_options import (
    MorrisDesignPlan,
    MorrisDesignSettings,
    SensitivityUncertaintySettings,
    SobolDesignPlan,
    SobolDesignSettings,
)
from kinedym.sobol_replication import (
    REPLICATE_STREAM_POLICY,
    SobolReplicationPlan,
    sobol_replication_plan,
)
from kinedym.source import SourceFile, SourceSpan
from kinedym.stochastic_outputs import (
    ENSEMBLE_OUTPUT_STREAM_POLICY,
    MONTE_CARLO_OUTPUT_STREAM_POLICY,
    has_random_outputs,
)
from kinedym.study_models import AnalysisKind
from kinedym.study_repository import StudyRepository, StudyRepositoryError


class FailedMemberPolicy(StrEnum):
    """Current engine behavior when a forward member cannot be evaluated."""

    FAIL_RUN = "fail_run"


class SampleRetentionPolicy(StrEnum):
    """Scientific arrays retained by the current forward-analysis result."""

    ALL_PARAMETERS_AND_METRICS = "all_parameters_and_metrics"
    SENSITIVITY_DESIGN_METRICS_AND_INDICES = "sensitivity_design_metrics_and_indices"
    REPLICATED_SOBOL_DESIGNS_METRICS_AND_INDICES = (
        "replicated_sobol_designs_metrics_and_indices"
    )
    MORRIS_CONFIRMATION_DESIGNS_METRICS_AND_EFFECTS = (
        "morris_confirmation_designs_metrics_and_effects"
    )


@dataclass(frozen=True, slots=True)
class RandomnessContract:
    seed: int
    algorithm: str
    stream_assignment: str


@dataclass(frozen=True, slots=True)
class ForwardAnalysisDescriptor:
    kind: AnalysisKind
    name: str
    model: str
    member_count: int | None
    metrics: tuple[str, ...]
    dataset_paths: tuple[str, ...]
    randomness: RandomnessContract | None
    failed_member_policy: FailedMemberPolicy
    retention_policy: SampleRetentionPolicy
    default_integration: Literal["lsoda", "scipy"]
    method: str | None = None
    uncertainty: SensitivityUncertaintySettings | None = None
    morris_design: MorrisDesignPlan | None = None
    sobol_design: SobolDesignPlan | None = None
    grouping: SensitivityGrouping | None = None
    sobol_replication: SobolReplicationPlan | None = None
    sobol_workers: int = 1
    morris_confirmation: MorrisConfirmationPlan | None = None
    time_unit: str = "h"
    task_span: SourceSpan | None = None
    setting_sources: tuple[SourceFile, ...] = ()
    numerical_settings: tuple[ForwardNumericalSettingIR, ...] = ()


class AnalysisRegistry:
    """Discover checked analysis tasks without exposing compiler or Qt objects."""

    def discover(
        self,
        study_root: str | Path,
        model_revision_id: str,
        *,
        source_text: str | None = None,
    ) -> tuple[ForwardAnalysisDescriptor, ...]:
        documents: dict[str, str] = {}
        program = _load_program(
            study_root,
            model_revision_id,
            source_text=source_text,
            loaded_sources=documents,
        )
        sources = tuple(
            SourceFile(filename, text) for filename, text in documents.items()
        )
        clocks = {model.name: model.time_unit for model in program.models}
        models = {model.name: model for model in program.models}
        descriptors = [
            ForwardAnalysisDescriptor(
                kind=AnalysisKind.MONTE_CARLO,
                name=task.name,
                model=task.model,
                default_integration=default_forward_integration(
                    models[task.model], task.metrics
                ),
                member_count=task.samples,
                metrics=tuple(metric.name for metric in task.metrics),
                dataset_paths=(),
                time_unit=clocks[task.model],
                task_span=task.span,
                setting_sources=sources,
                numerical_settings=task.numerical_settings,
                randomness=_randomness(
                    task.seed if task.seed is not None else DEFAULT_MONTE_CARLO_SEED,
                    output_stream=MONTE_CARLO_OUTPUT_STREAM_POLICY
                    if has_random_outputs(models[task.model], task.metrics)
                    else None,
                ),
                failed_member_policy=FailedMemberPolicy.FAIL_RUN,
                retention_policy=SampleRetentionPolicy.ALL_PARAMETERS_AND_METRICS,
            )
            for task in program.montecarlo_tasks
        ]
        descriptors.extend(
            ForwardAnalysisDescriptor(
                kind=AnalysisKind.ENSEMBLE,
                name=task.name,
                model=task.model,
                default_integration=default_forward_integration(
                    models[task.model], task.metrics
                ),
                member_count=None,
                metrics=tuple(metric.name for metric in task.metrics),
                dataset_paths=(task.parameters_path,),
                time_unit=clocks[task.model],
                task_span=task.span,
                setting_sources=sources,
                numerical_settings=task.numerical_settings,
                randomness=_ensemble_randomness(
                    task.seed if task.seed is not None else DEFAULT_MONTE_CARLO_SEED,
                    vary=bool(task.variables),
                    stochastic=has_random_outputs(models[task.model], task.metrics),
                ),
                failed_member_policy=FailedMemberPolicy.FAIL_RUN,
                retention_policy=SampleRetentionPolicy.ALL_PARAMETERS_AND_METRICS,
            )
            for task in program.ensemble_tasks
        )
        descriptors.extend(
            ForwardAnalysisDescriptor(
                kind=AnalysisKind.SENSITIVITY,
                name=task.name,
                model=task.model,
                default_integration=default_forward_integration(
                    models[task.model], task.metrics
                ),
                member_count=task.samples,
                metrics=tuple(metric.name for metric in task.metrics),
                dataset_paths=(),
                time_unit=clocks[task.model],
                task_span=task.span,
                setting_sources=sources,
                numerical_settings=task.numerical_settings,
                randomness=(
                    RandomnessContract(
                        task.seed, "SeedSequence", REPLICATE_STREAM_POLICY
                    )
                    if task.sobol_replicates is not None and task.seed is not None
                    else RandomnessContract(
                        task.seed, "SeedSequence", MORRIS_CONFIRMATION_STREAM_POLICY
                    )
                    if task.morris_confirmation is not None and task.seed is not None
                    else _sensitivity_randomness(task.seed)
                ),
                failed_member_policy=FailedMemberPolicy.FAIL_RUN,
                retention_policy=(
                    SampleRetentionPolicy.REPLICATED_SOBOL_DESIGNS_METRICS_AND_INDICES
                    if task.sobol_replicates is not None
                    else (
                        SampleRetentionPolicy.MORRIS_CONFIRMATION_DESIGNS_METRICS_AND_EFFECTS
                    )
                    if task.morris_confirmation is not None
                    else SampleRetentionPolicy.SENSITIVITY_DESIGN_METRICS_AND_INDICES
                ),
                method=task.method.value,
                grouping=resolve_sensitivity_groups(
                    tuple(parameter.name for parameter in task.parameters), task.groups
                ),
                morris_design=(
                    (task.morris or MorrisDesignSettings()).resolve(
                        task.samples,
                        len(task.parameters),
                        len(task.metrics),
                        group_count=len(task.groups) or None,
                    )
                    if task.method is SensitivityMethod.MORRIS
                    else None
                ),
                sobol_design=(
                    (task.sobol or SobolDesignSettings()).resolve(
                        task.samples,
                        len(task.parameters),
                        len(task.metrics),
                        group_count=len(task.groups) or None,
                    )
                    if task.method is SensitivityMethod.SOBOL
                    else None
                ),
                sobol_workers=task.sobol_workers,
                morris_confirmation=(
                    morris_population_confirmation_plan(task, task.morris_confirmation)
                    if task.morris_confirmation is not None
                    else None
                ),
                sobol_replication=(
                    sobol_replication_plan(task, replicates=task.sobol_replicates)
                    if task.sobol_replicates is not None
                    else None
                ),
                uncertainty=SensitivityUncertaintySettings(
                    task.bootstrap_resamples, task.confidence_level
                ),
            )
            for task in program.sensitivity_tasks
        )
        return tuple(sorted(descriptors, key=lambda item: (item.kind.value, item.name)))

    def select(
        self,
        study_root: str | Path,
        model_revision_id: str,
        kind: AnalysisKind,
        task_name: str,
        *,
        source_text: str | None = None,
    ) -> ForwardAnalysisDescriptor:
        matches = tuple(
            descriptor
            for descriptor in self.discover(
                study_root, model_revision_id, source_text=source_text
            )
            if descriptor.kind is kind and descriptor.name == task_name
        )
        if len(matches) != 1:
            raise StudyRepositoryError(
                f"expected exactly one {kind.value} task named {task_name!r}"
            )
        return matches[0]


def _randomness(seed: int, *, output_stream: str | None = None) -> RandomnessContract:
    algorithm = type(np.random.default_rng(seed).bit_generator).__name__
    assignment = "single sequential draw stream"
    if output_stream is not None:
        assignment = f"{assignment} plus {output_stream}"
    return RandomnessContract(seed, algorithm, assignment)


def _ensemble_randomness(
    seed: int, *, vary: bool, stochastic: bool
) -> RandomnessContract | None:
    if vary:
        return _randomness(
            seed, output_stream=ENSEMBLE_OUTPUT_STREAM_POLICY if stochastic else None
        )
    if stochastic:
        return RandomnessContract(0, "PCG64", ENSEMBLE_OUTPUT_STREAM_POLICY)
    return None


def _sensitivity_randomness(seed: int | None) -> RandomnessContract | None:
    if seed is None:
        return None
    algorithm = type(np.random.default_rng(seed).bit_generator).__name__
    return RandomnessContract(
        seed,
        algorithm,
        "SALib design stream plus deterministic per-metric bootstrap streams",
    )


def _load_program(
    study_root: str | Path,
    revision_id: str,
    *,
    source_text: str | None = None,
    loaded_sources: dict[str, str] | None = None,
) -> ProgramIR:
    with StudyRepository.open(study_root) as repository:
        revision = repository.get_model_revision(revision_id)
        if revision is None:
            raise StudyRepositoryError(f"unknown model revision: {revision_id}")
        path = repository.root / revision.source_path
        if source_text is not None:
            return _compile_program(
                path, source_text.encode("utf-8"), loaded_sources=loaded_sources
            )
        data = path.read_bytes()
        if len(data) != revision.byte_count or sha256_bytes(data) != revision.sha256:
            raise StudyRepositoryError(
                f"model revision checksum mismatch: {revision.source_path}"
            )
    return _compile_program(path, data, loaded_sources=loaded_sources)


def _compile_program(
    path: Path, data: bytes, *, loaded_sources: dict[str, str] | None = None
) -> ProgramIR:
    """Compile verified source bytes without rereading a mutable input path."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise StudyRepositoryError("model revision is not UTF-8") from error
    if loaded_sources is not None:
        loaded_sources[str(path)] = text
    scanned = lex(SourceFile(str(path), text))
    diagnostics = list(scanned.diagnostics)
    if scanned.value is None:
        raise StudyRepositoryError("model source could not be tokenized")
    parsed = parse_tokens(scanned.value)
    diagnostics.extend(parsed.diagnostics)
    if parsed.value is None:
        raise StudyRepositoryError("model source could not be parsed")
    from kinedym.compiler.document_resolver import resolve_document

    resolution_diagnostics: list[Diagnostic] = []
    resolved = resolve_document(
        parsed.value,
        path.parent,
        diagnostics=resolution_diagnostics,
        loaded_sources=loaded_sources,
    )
    diagnostics.extend(resolution_diagnostics)
    if any(
        item.severity is DiagnosticSeverity.ERROR for item in resolution_diagnostics
    ):
        raise StudyRepositoryError("model source has resolution errors")
    checked = check_document(resolved)
    diagnostics.extend(checked.diagnostics)
    compiler_error = next(
        (item for item in diagnostics if item.severity is DiagnosticSeverity.ERROR),
        None,
    )
    if compiler_error is not None:
        raise StudyRepositoryError(
            f"model source has compiler errors. {compiler_error.message}"
        )
    built = build_program_ir(resolved)
    diagnostics.extend(built.diagnostics)
    if built.value is None or any(
        item.severity is DiagnosticSeverity.ERROR for item in diagnostics
    ):
        raise StudyRepositoryError("model source could not be lowered")
    return built.value
