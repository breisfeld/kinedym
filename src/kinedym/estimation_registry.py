"""Typed discovery boundary for checked estimation tasks."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from kinedym.analysis_registry import _load_program
from kinedym.backends.native_ode import NativeValueSolverOptions
from kinedym.backends.scipy import ScipySolverOptions
from kinedym.capabilities import ExecutionSurface, execution_contract
from kinedym.effective_setting import EffectiveSetting
from kinedym.estimation_preflight import estimation_input_roles
from kinedym.estimation_validation import (
    INFERENCE_PROFILES,
    EstimationSolverOptions,
    sampler_arguments,
    task_integration_solver_options,
)
from kinedym.hierarchical import DEFAULT_ESTIMATION_SEED, random_effects_from_task
from kinedym.ir import EstimationTaskIR, ModelIR
from kinedym.native_inference_numerics import resolve_native_inference_numerics
from kinedym.native_nuts import NativeNutsSolverOptions
from kinedym.result_bundle import canonical_json_bytes
from kinedym.source import SourceFile, SourceSpan
from kinedym.study_repository import StudyRepositoryError


@dataclass(frozen=True, slots=True)
class EstimationObservationDescriptor:
    output: str
    column: str
    unit: str | None


@dataclass(frozen=True, slots=True)
class EstimationDataSourceDescriptor:
    logical_path: str
    time_column: str
    time_unit: str | None
    observations: tuple[EstimationObservationDescriptor, ...]
    level_mappings: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class EstimationAnalysisDescriptor:
    name: str
    model: str
    sampler: str
    sampler_options: tuple[tuple[str, int | float | bool | str], ...]
    solver: str
    data_sources: tuple[EstimationDataSourceDescriptor, ...]
    dataset_paths: tuple[str, ...]
    seed: int
    native_numerics_json: str | None = None
    native_tolerance_summary: tuple[str, ...] = ()
    integrator: str = "LSODA"
    effective_settings: tuple[EffectiveSetting, ...] = ()
    setting_sources: tuple[SourceFile, ...] = ()
    numerical_guidance: tuple[str, ...] = ()


class EstimationRegistry:
    """Discover executable estimation contracts without exposing compiler IR."""

    def discover(
        self,
        study_root: str | Path,
        model_revision_id: str,
        *,
        source_text: str | None = None,
        legacy_implicit_scipy: bool = False,
    ) -> tuple[EstimationAnalysisDescriptor, ...]:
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
        models = {model.name: model for model in program.models}
        descriptors = tuple(
            self._descriptor(
                task,
                models[task.model],
                sources,
                legacy_implicit_scipy=legacy_implicit_scipy,
            )
            for task in program.estimation_tasks
        )
        return tuple(sorted(descriptors, key=lambda item: item.name))

    def select(
        self,
        study_root: str | Path,
        model_revision_id: str,
        task_name: str,
        *,
        source_text: str | None = None,
        legacy_implicit_scipy: bool = False,
    ) -> EstimationAnalysisDescriptor:
        matches = tuple(
            descriptor
            for descriptor in self.discover(
                study_root,
                model_revision_id,
                source_text=source_text,
                legacy_implicit_scipy=legacy_implicit_scipy,
            )
            if descriptor.name == task_name
        )
        if len(matches) != 1:
            raise StudyRepositoryError(
                f"expected exactly one estimation task named {task_name!r}"
            )
        return matches[0]

    @staticmethod
    def _descriptor(
        task: EstimationTaskIR,
        model: ModelIR,
        sources: tuple[SourceFile, ...],
        *,
        legacy_implicit_scipy: bool,
    ) -> EstimationAnalysisDescriptor:
        options = sampler_arguments(task.sampler.options, task.sampler.name)
        integration = task_integration_solver_options(
            task,
            model,
            legacy_implicit_scipy=legacy_implicit_scipy,
        )
        solver = (
            "native-lsoda"
            if isinstance(
                integration, (NativeValueSolverOptions, NativeNutsSolverOptions)
            )
            else "scipy"
        )
        integrator = (
            ("Euler" if integration.fixed_step is not None else integration.method)
            if isinstance(integration, ScipySolverOptions)
            else "LSODA"
        )
        seed_value = options.get("seed", DEFAULT_ESTIMATION_SEED)
        if isinstance(seed_value, bool) or not isinstance(seed_value, int):
            raise StudyRepositoryError("resolved estimation seed must be an integer")
        native_json: str | None = None
        native_summary: tuple[str, ...] = ()
        # Scalar legacy Runs retain their captured configuration shape. Structured
        # requests are new source syntax and always capture their resolved layout.
        if isinstance(
            integration, (NativeValueSolverOptions, NativeNutsSolverOptions)
        ) and (
            not isinstance(integration.atol, (int, float))
            or (
                isinstance(integration, NativeNutsSolverOptions)
                and not isinstance(integration.sensitivity_atol, (int, float))
            )
        ):
            effects = random_effects_from_task(task, model)
            numerics = resolve_native_inference_numerics(
                model,
                tuple(
                    effect.parameter for effect in effects if not effect.inference_only
                ),
                integration,
            )
            native_json = canonical_json_bytes(numerics.to_json()).decode("utf-8")
            native_summary = numerics.summary_lines()
        integration_span = None if task.integration is None else task.integration.span
        return EstimationAnalysisDescriptor(
            task.name,
            task.model,
            task.sampler.name,
            tuple(sorted(options.items())),
            solver,
            tuple(
                EstimationDataSourceDescriptor(
                    source.path,
                    source.time_column,
                    source.time_unit,
                    tuple(
                        EstimationObservationDescriptor(
                            mapping.output, mapping.column, mapping.unit
                        )
                        for mapping in source.observations
                    ),
                    tuple(
                        (mapping.level, mapping.column)
                        for mapping in source.level_mappings
                    ),
                )
                for source in task.data.sources
            ),
            tuple(estimation_input_roles(task, model)),
            seed_value,
            native_json,
            native_summary,
            integrator,
            (
                _setting("solver", solver, integration_span),
                *_estimation_settings(
                    task, model.time_unit, integration, integrator, options, seed_value
                ),
            ),
            sources,
            _numerical_guidance(task.sampler.name),
        )


def _setting(
    name: str,
    value: str | int | float | bool,
    span: SourceSpan | None,
    *,
    unit: str | None = None,
    default_origin: str = "Engine default",
) -> EffectiveSetting:
    return EffectiveSetting(
        name,
        value,
        "Model declaration" if span is not None else default_origin,
        unit,
        span,
    )


def _estimation_settings(
    task: EstimationTaskIR,
    time_unit: str,
    solver: EstimationSolverOptions,
    integrator: str,
    sampler: dict[str, int | float | bool | str],
    seed: int,
) -> tuple[EffectiveSetting, ...]:
    authored = task.integration.options if task.integration is not None else {}
    step = solver.max_step
    atol = (
        solver.atol if isinstance(solver.atol, float | int) else "Per-state tolerances"
    )
    integration: list[tuple[str, str | float]] = [
        ("method", integrator),
        ("rtol", solver.rtol),
        ("atol", atol),
        ("max_step", step if step is not None and isfinite(step) else "infinity"),
    ]
    if isinstance(solver, ScipySolverOptions):
        integration.append(("fixed_step", solver.fixed_step or "adaptive"))
    if isinstance(solver, NativeNutsSolverOptions):
        if solver.sensitivity_rtol is not None:
            integration.append(("sensitivity_rtol", solver.sensitivity_rtol))
        integration.extend(
            (
                (
                    "sensitivity_atol",
                    solver.sensitivity_atol
                    if isinstance(solver.sensitivity_atol, float | int)
                    else "Per-sensitivity tolerances",
                ),
                ("sensitivity_linear_solver", solver.sensitivity_linear_solver),
            )
        )
    rows: list[EffectiveSetting] = []
    for key, value in integration:
        source_key = "fixed_step" if key == "method" and integrator == "Euler" else key
        expression = authored.get(source_key)
        rows.append(
            _setting(
                key,
                value,
                None if expression is None else expression.span,
                unit=time_unit if key in {"max_step", "fixed_step"} else None,
            )
        )
    rows.append(_setting("sampler", task.sampler.name, task.sampler.span))
    profile = INFERENCE_PROFILES[str(sampler.get("profile", "smoke"))]
    budget = (
        ("profile", profile.name),
        ("chains", profile.chains),
        ("draws", profile.draws),
        ("tune", profile.tune),
        ("seed", seed),
    )
    resolved: dict[str, int | float | bool | str] = dict(budget)
    resolved.update(sampler)
    for key, value in resolved.items():
        expression = task.sampler.options.get(key)
        default_origin = (
            f"{profile.name} profile"
            if key in {"chains", "draws", "tune"}
            else "Engine default"
        )
        rows.append(
            _setting(
                f"sampler.{key}",
                value,
                None if expression is None else expression.span,
                default_origin=default_origin,
            )
        )
    return tuple(rows)


def _numerical_guidance(sampler: str) -> tuple[str, ...]:
    contract = execution_contract(ExecutionSurface.SAMPLER, sampler)
    lines: list[str] = []
    for feature, label in (
        ("parallel_chains", "Parallel chains"),
        ("joint_adaptation", "Joint adaptation"),
    ):
        guidance = contract.feature_guidance(feature)
        if guidance:
            lines.append(f"{label} · {guidance}")
    return tuple(lines)
