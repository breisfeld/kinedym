"""Inspectable inputs shared by named estimation preview and execution."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from kinedym.backends import ScipySolverOptions
from kinedym.backends.native_ode import NativeValueSolverOptions
from kinedym.diagnostics import (
    InputBindingError,
    MissingInputError,
    SolverConfigurationError,
)
from kinedym.estimation_validation import sampler_arguments, validate_estimation_workers
from kinedym.hierarchical import (
    DEFAULT_ESTIMATION_SEED,
    PreparedEstimationTask,
    prepare_estimation_task,
)
from kinedym.ir import EstimationSourceIR, EstimationTaskIR, EventDoseImportIR, ModelIR
from kinedym.native_nuts import NativeNutsSolverOptions
from kinedym.provenance import model_sha256, numerical_settings_json
from kinedym.result_bundle import sha256_file


@dataclass(frozen=True, slots=True)
class EstimationInputBinding:
    logical_path: str
    roles: tuple[str, ...]
    sha256: str
    byte_count: int
    revision_id: str | None

    def to_json(self) -> dict[str, object]:
        return {
            "path": self.logical_path,
            "roles": list(self.roles),
            "sha256": self.sha256,
            "byte_count": self.byte_count,
            "revision_id": self.revision_id,
        }


@dataclass(frozen=True, slots=True)
class EstimationDoseSchedule:
    event: str
    source: EventDoseImportIR
    row_count: int


@dataclass(frozen=True, slots=True)
class EstimationPreflight:
    """A validated model, numerical route, and data binding for a named fit."""

    task: str
    model: str
    model_sha256: str
    time_unit: str
    sampler: str
    sampler_options: tuple[tuple[str, int | float | bool | str], ...]
    solver: str
    integrator: str
    max_step: float | None
    inputs: tuple[EstimationInputBinding, ...]
    observation_sources: tuple[EstimationSourceIR, ...]
    observed_outputs: tuple[str, ...]
    observation_count: int
    observation_times: tuple[float, ...]
    groups: tuple[tuple[str, int], ...]
    dose_schedules: tuple[EstimationDoseSchedule, ...] = ()
    effective_settings: Mapping[str, object] = field(default_factory=dict)

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "kinedym.estimation-preflight/v2",
            "task": self.task,
            "model": self.model,
            "model_sha256": self.model_sha256,
            "time_unit": self.time_unit,
            "sampler": self.sampler,
            "sampler_options": dict(self.sampler_options),
            "solver": self.solver,
            "integrator": self.integrator,
            "result_shape": "posterior",
            "effective_settings": dict(self.effective_settings),
            "max_step": self.max_step,
            "inputs": [source.to_json() for source in self.inputs],
            "observation_sources": [
                {
                    "path": source.path,
                    "time_column": source.time_column,
                    "time_unit": source.time_unit or self.time_unit,
                    "observations": [
                        {
                            "output": mapping.output,
                            "column": mapping.column,
                            "unit": mapping.unit,
                        }
                        for mapping in source.observations
                    ],
                    "groups": {
                        mapping.level: mapping.column
                        for mapping in source.level_mappings
                    },
                }
                for source in self.observation_sources
            ],
            "observed_outputs": list(self.observed_outputs),
            "observation_count": self.observation_count,
            "observation_times": list(self.observation_times),
            "groups": dict(self.groups),
        }
        if self.dose_schedules:
            payload["dose_schedules"] = [
                {
                    "event": schedule.event,
                    "path": schedule.source.path,
                    "row_count": schedule.row_count,
                    "time_column": schedule.source.time_column,
                    "time_unit": schedule.source.time_unit or self.time_unit,
                    "value_column": schedule.source.value_column,
                    "individual_column": schedule.source.level_mapping.column,
                }
                for schedule in self.dose_schedules
            ]
        return payload


def _dose_imports(model: ModelIR) -> tuple[tuple[str, EventDoseImportIR], ...]:
    return tuple(
        (event.name, event.dose_import)
        for event in model.events
        if event.dose_import is not None
    )


def estimation_input_roles(
    task: EstimationTaskIR, model: ModelIR
) -> dict[str, set[str]]:
    """List required logical files once, in observation then dose declaration order."""
    roles: dict[str, set[str]] = {}
    for source in task.data.sources:
        roles.setdefault(source.path, set()).add("observations")
    for _, spec in _dose_imports(model):
        roles.setdefault(spec.path, set()).add("dose_schedule")
    return roles


def prepare_estimation_preflight(
    task: EstimationTaskIR,
    model: ModelIR,
    *,
    data_root: str | Path,
    dataset_revisions: Mapping[str, str] | None = None,
    sampler_overrides: Mapping[str, int | float | bool | str] | None = None,
    sampler_override_names: Collection[str] = (),
    workers: int | None = None,
    legacy_implicit_scipy: bool = False,
) -> tuple[PreparedEstimationTask, EstimationPreflight]:
    """Validate data and track option origins without integrating or sampling."""
    root = Path(data_root)
    roles = estimation_input_roles(task, model)
    if dataset_revisions is not None:
        missing = roles.keys() - dataset_revisions.keys()
        if missing:
            raise InputBindingError(
                "estimation requires captured dataset bindings for "
                + ", ".join(sorted(missing))
            )
    bindings = []
    for path, kinds in roles.items():
        input_path = root / path
        try:
            digest = sha256_file(input_path)
            byte_count = input_path.stat().st_size
        except FileNotFoundError as error:
            raise MissingInputError(
                f"required estimation input {path!r} is missing"
            ) from error
        except OSError as error:
            raise InputBindingError(
                f"required estimation input {path!r}: {error}"
            ) from error
        bindings.append(
            EstimationInputBinding(
                path,
                tuple(sorted(kinds)),
                digest,
                byte_count,
                None if dataset_revisions is None else dataset_revisions.get(path),
            )
        )
    prepared = prepare_estimation_task(
        task, model, data_root=root, legacy_implicit_scipy=legacy_implicit_scipy
    )
    authored_sampler = sampler_arguments(task.sampler.options, task.sampler.name)
    sampler_options = {
        "profile": "smoke",
        **authored_sampler,
        **(sampler_overrides or {}),
    }
    if workers is not None:
        validate_estimation_workers(workers, sampler_options)
        sampler_options["workers"] = workers
    if sampler_overrides or workers is not None:
        prepared = replace(prepared, sampler_options=sampler_options)
    for binding in bindings:
        input_path = root / binding.logical_path
        if (
            sha256_file(input_path) != binding.sha256
            or input_path.stat().st_size != binding.byte_count
        ):
            raise InputBindingError(
                f"estimation input changed while preparing {binding.logical_path!r}"
            )
    solver = prepared.solver_options
    if isinstance(solver, ScipySolverOptions):
        solver_name = "scipy"
        integrator = solver.method if solver.fixed_step is None else "euler"
    elif isinstance(solver, (NativeValueSolverOptions, NativeNutsSolverOptions)):
        solver_name, integrator = "native-lsoda", "LSODA"
    else:
        raise SolverConfigurationError(
            "estimation solver does not have an inspectable integration route"
        )
    step = solver.max_step
    dataset = prepared.dataset
    overridden = set(sampler_override_names).union(sampler_overrides or ())
    if workers is not None:
        overridden.add("workers")
    seed_source = (
        "run_options"
        if "seed" in overridden
        else "task"
        if "seed" in authored_sampler
        else "default"
    )
    settings = {
        "integration": {
            "source": "task" if task.integration is not None else "default",
            "consumer": "likelihood_trajectory",
            "value": (
                prepared.native_numerics.effective_options()
                if prepared.native_numerics is not None
                else numerical_settings_json(solver)
            ),
        },
        "sampler": {
            "source": "task",
            "consumer": "posterior_chains",
            "value": prepared.sampler,
            "option_sources": {
                name: "run_options"
                if name in overridden
                else "task"
                if name in authored_sampler
                else "default"
                for name in sampler_options
            },
        },
        "seed": {
            "source": seed_source,
            "consumers": ["initialization", "chain_streams", "posterior_predictive"],
            "value": sampler_options.get("seed", DEFAULT_ESTIMATION_SEED),
        },
    }
    return prepared, EstimationPreflight(
        task.name,
        model.name,
        model_sha256(model),
        model.time_unit,
        prepared.sampler,
        tuple(sorted(sampler_options.items())),
        solver_name,
        integrator,
        step if step is not None and math.isfinite(step) else None,
        tuple(bindings),
        task.data.sources,
        dataset.observed_outputs,
        len(dataset.observations),
        tuple(float(time) for time in dataset.unique_times),
        tuple((factor.name, factor.num_groups) for factor in dataset.factors),
        tuple(
            EstimationDoseSchedule(event, spec, dataset.dose_events[event].times.size)
            for event, spec in _dose_imports(model)
        ),
        settings,
    )
