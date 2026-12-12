"""Experimental independent population confirmation of observed Morris screens.

Population intervals are centered on unselected confirmation estimates. The
optimized screen remains a separate statistic. Existing analysis is unchanged.
"""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from importlib.metadata import version
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from SALib.sample import morris
from SALib.sample.morris.brute import BruteForce
from SALib.sample.morris.local import LocalOptimisation
from scipy.stats import t as student_t

from kinedym.analysis import (
    _analysis_run_metadata,
    _evaluate_parameter_table,
    _forward_task_numerics,
    _preflight_task_metrics,
    _prepare_task_native_model,
    _salib_problem,
)
from kinedym.ir import ModelIR, SensitivityMethod, SensitivityTaskIR
from kinedym.metric_resolution import MetricGridOptions
from kinedym.morris_design import (
    MorrisDesignProvenance,
    MorrisRowRole,
    morris_design_provenance,
)
from kinedym.provenance import RunMetadata, json_ready
from kinedym.result_table import ResultTable, result_table
from kinedym.sensitivity_groups import (
    GroupedMorrisDesign,
    GroupedMorrisRowRole,
    SensitivityGrouping,
    grouped_morris_design,
    resolve_sensitivity_groups,
)
from kinedym.sensitivity_options import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    MorrisDesignPlan,
    MorrisDesignSettings,
    SensitivityUncertaintySettings,
)
from kinedym.sensitivity_options import (
    MorrisPopulationConfirmationRequest as MorrisPopulationConfirmationRequest,
)
from kinedym.stochastic_outputs import has_random_outputs

if TYPE_CHECKING:
    from kinedym.backends.native_ode import NativeOdeModel
    from kinedym.backends.numeric_plan import NumericPlan
    from kinedym.metric_resolution import MetricSolverOptions

MORRIS_CONFIRMATION_SCHEMA = "kinedym.morris-population-confirmation/v1"
MORRIS_CONFIRMATION_STREAM_POLICY = "morris-independent-confirmation-seedsequence-64/v1"
MORRIS_CONFIRMATION_ESTIMATOR = "mean-of-unselected-morris-batch-means/v1"
MORRIS_CONFIRMATION_INTERVAL = "between-confirmation-batch-student-t/v1"
_STREAM_DOMAIN = 41041
_WARNINGS = (
    "Experimental independent Morris confirmation; overall D1 qualification is open.",
    "Population intervals describe finite-grid mean absolute elementary effects, "
    "conditional on the model, grid, independent uniform inputs and solver settings.",
    "Approximate pointwise Student-t intervals are not simultaneous "
    "or ranking intervals.",
    "The observed screening error is not expected trajectory-selection bias.",
    "D1e8 evidence is bounded to three-input analytic fixtures, four/six levels "
    "and eight random trajectories in 32/128 confirmation batches.",
    "Zero observed confirmation spread does not establish exactness or coverage.",
    "Intervals do not bound numerical solver error. Defaults remain unchanged.",
)


@dataclass(frozen=True, slots=True)
class MorrisConfirmationPlan:
    screening: MorrisDesignPlan
    per_confirmation_batch: MorrisDesignPlan
    batches: int
    metric_count: int

    @property
    def confirmation_rows(self) -> int:
        return self.batches * self.per_confirmation_batch.evaluated_rows

    @property
    def evaluated_rows(self) -> int:
        return self.screening.evaluated_rows + self.confirmation_rows

    @property
    def retained_array_bytes(self) -> int:
        # Raw designs/values, all trajectory effects and confirmation batch means.
        raw = (
            self.screening.retained_array_bytes
            + self.batches * self.per_confirmation_batch.retained_array_bytes
        )
        effects = (
            (
                self.screening.retained_trajectories
                + self.batches * (self.per_confirmation_batch.retained_trajectories + 1)
            )
            * self.metric_count
            * self.screening.effective_group_count
            * 8
        )
        # Preserve both optimizer coordinates and physical candidate coordinates;
        # reconstructing one from the other can change floating-point tie scores.
        return raw + 2 * self.screening.candidate_design_bytes + effects

    @property
    def summary(self) -> tuple[str, ...]:
        return (
            f"Morris screen: {self.screening.evaluated_rows} model rows.",
            f"Independent confirmation: {self.batches} batches of "
            f"{self.per_confirmation_batch.retained_trajectories} random trajectories; "
            f"{self.confirmation_rows} additional model rows.",
            f"Total model rows: {self.evaluated_rows}; retained numeric arrays: "
            f"{self.retained_array_bytes} bytes (excludes summary/JSON/provenance).",
        )


@dataclass(frozen=True, slots=True)
class MorrisConfirmationStream:
    batch: int
    spawn_key: tuple[int, ...]
    seed: int


@dataclass(frozen=True, slots=True)
class MorrisPopulationEstimate:
    estimate: float
    standard_error: float
    confidence_half_width: float
    lower: float
    upper: float
    batch_estimates: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MorrisObservedScreenError:
    estimate: float
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class MorrisConfirmedEffect:
    screen_mean_absolute: float
    population: MorrisPopulationEstimate
    observed_screen_error: MorrisObservedScreenError


@dataclass(frozen=True, slots=True)
class MorrisEvaluatedDesign:
    samples: NDArray[np.float64]
    metric_values: dict[str, NDArray[np.float64]]
    effects: dict[str, NDArray[np.float64]]
    design: MorrisDesignProvenance | GroupedMorrisDesign


@dataclass(frozen=True, slots=True)
class MorrisCandidateGeometry:
    """Generated candidate rows; these are not asserted to have been evaluated."""

    num_levels: int
    candidate_trajectories: int
    generated_rows: int
    parameter_names: tuple[str, ...]
    bounds: tuple[tuple[float, float], ...]
    grouping: SensitivityGrouping | None
    row_roles: tuple[MorrisRowRole | GroupedMorrisRowRole, ...]
    schema: str = "kinedym.morris-candidate-geometry/v1"


@dataclass(frozen=True, slots=True)
class MorrisPopulationConfirmationResult:
    task_name: str
    parameter_names: tuple[str, ...]
    grouping: SensitivityGrouping | None
    plan: MorrisConfirmationPlan
    root_seed: int
    streams: tuple[MorrisConfirmationStream, ...]
    confidence_level: float
    candidate_samples: NDArray[np.float64]
    normalized_candidate_samples: NDArray[np.float64]
    candidate_design: MorrisCandidateGeometry
    selected_positions: tuple[int, ...]
    screen: MorrisEvaluatedDesign
    confirmation: tuple[MorrisEvaluatedDesign, ...]
    metrics: dict[str, dict[str, MorrisConfirmedEffect]]
    run_metadata: RunMetadata
    packages: dict[str, str]
    warnings: tuple[str, ...] = _WARNINGS

    def table(self) -> ResultTable:
        """View screening and confirmed population estimates for each effect."""
        return result_table(
            (
                "metric",
                "input",
                "screen_mean_absolute",
                "population_mean_absolute",
                "standard_error",
                "confidence_half_width",
                "population_lower",
                "population_upper",
                "screen_error",
                "screen_error_lower",
                "screen_error_upper",
            ),
            (
                (
                    name,
                    label,
                    effect.screen_mean_absolute,
                    effect.population.estimate,
                    effect.population.standard_error,
                    effect.population.confidence_half_width,
                    effect.population.lower,
                    effect.population.upper,
                    effect.observed_screen_error.estimate,
                    effect.observed_screen_error.lower,
                    effect.observed_screen_error.upper,
                )
                for name, effects in self.metrics.items()
                for label, effect in effects.items()
            ),
        )

    def to_json(self) -> dict[str, object]:
        return {
            "schema": MORRIS_CONFIRMATION_SCHEMA,
            "point_estimator": MORRIS_CONFIRMATION_ESTIMATOR,
            "interval_method": MORRIS_CONFIRMATION_INTERVAL,
            "interval_scope": "pointwise",
            "target": "finite-grid-population-mean-absolute-elementary-effect",
            "screen_error_target": "error-of-this-observed-screen",
            "coverage_qualified": False,
            "task_name": self.task_name,
            "parameter_names": list(self.parameter_names),
            "grouping": json_ready(self.grouping),
            "plan": json_ready(self.plan),
            "sample_count": self.plan.evaluated_rows,
            "retained_array_bytes": self.plan.retained_array_bytes,
            "root_seed": self.root_seed,
            "screen_seed": self.root_seed,
            "stream_policy": MORRIS_CONFIRMATION_STREAM_POLICY,
            "streams": json_ready(self.streams),
            "confidence_level": self.confidence_level,
            "degrees_of_freedom": self.plan.batches - 1,
            "candidate_samples": json_ready(self.candidate_samples),
            "normalized_candidate_samples": json_ready(
                self.normalized_candidate_samples
            ),
            "candidate_design": json_ready(self.candidate_design),
            "selected_positions": list(self.selected_positions),
            "screen": json_ready(self.screen),
            "confirmation": json_ready(self.confirmation),
            "metrics": json_ready(self.metrics),
            "run_metadata": self.run_metadata.to_json(),
            "packages": dict(self.packages),
            "warnings": list(self.warnings),
        }


def morris_population_confirmation_plan(
    task: SensitivityTaskIR, request: MorrisPopulationConfirmationRequest
) -> MorrisConfirmationPlan:
    if task.morris_confirmation is not None and task.morris_confirmation != request:
        raise ValueError("Morris confirmation conflicts with the declared task budgets")
    if (
        task.method is not SensitivityMethod.MORRIS
        or task.sobol is not None
        or task.sobol_replicates is not None
        or task.sobol_workers != 1
    ):
        raise ValueError(
            "population confirmation requires Morris without Sobol controls"
        )
    if task.seed is not None and (
        isinstance(task.seed, bool) or not isinstance(task.seed, int) or task.seed < 0
    ):
        raise ValueError("Morris seed must be a nonnegative integer or None")
    SensitivityUncertaintySettings(task.bootstrap_resamples, task.confidence_level)
    if task.bootstrap_resamples != DEFAULT_BOOTSTRAP_RESAMPLES:
        raise ValueError(
            "bootstrap_resamples applies only to legacy uncertainty; leave it at "
            "its default for independent confirmation"
        )
    names, metrics = (
        tuple(p.name for p in task.parameters),
        tuple(m.name for m in task.metrics),
    )
    if (
        not names
        or not metrics
        or len(set(names)) != len(names)
        or len(set(metrics)) != len(metrics)
    ):
        raise ValueError("confirmation requires nonempty unique parameters and metrics")
    if any(p.distribution != "uniform" for p in task.parameters):
        raise ValueError("confirmation requires independent uniform physical inputs")
    grouping = resolve_sensitivity_groups(names, task.groups)
    groups = len(grouping.names) if grouping is not None else None
    settings = task.morris or MorrisDesignSettings()
    screening = settings.resolve(
        task.samples, len(names), len(metrics), group_count=groups
    )
    confirmation = MorrisDesignSettings(num_levels=settings.num_levels).resolve(
        request.trajectories_per_batch, len(names), len(metrics), group_count=groups
    )
    return MorrisConfirmationPlan(
        screening, confirmation, request.batches, len(metrics)
    )


def _streams(root: int, count: int) -> tuple[MorrisConfirmationStream, ...]:
    children = np.random.SeedSequence(root, spawn_key=(_STREAM_DOMAIN,)).spawn(count)
    result = tuple(
        MorrisConfirmationStream(
            index, child.spawn_key, int(child.generate_state(1, dtype=np.uint64)[0])
        )
        for index, child in enumerate(children)
    )
    if len({stream.seed for stream in result}) != count or any(
        stream.seed == root for stream in result
    ):
        raise ValueError("screen and confirmation seeds collide; no designs executed")
    return result


def _design(
    samples: NDArray[np.float64],
    names: tuple[str, ...],
    plan: MorrisDesignPlan,
    bounds: tuple[tuple[float, float], ...],
    grouping: SensitivityGrouping | None,
) -> MorrisDesignProvenance | GroupedMorrisDesign:
    return (
        grouped_morris_design(samples, names, plan, bounds, grouping)
        if grouping is not None
        else morris_design_provenance(samples, names, plan, bounds)
    )


def _select(normalized: NDArray[np.float64], plan: MorrisDesignPlan) -> tuple[int, ...]:
    if plan.optimization == "none":
        return tuple(range(plan.candidate_trajectories))
    strategy = LocalOptimisation() if plan.local_optimization else BruteForce()
    value: object = strategy._sample(
        normalized,
        plan.candidate_trajectories,
        plan.physical_parameter_count,
        plan.retained_trajectories,
        num_groups=plan.effective_group_count,
    )
    if not isinstance(value, list) or len(value) != plan.retained_trajectories:
        raise ValueError("invalid Morris selected-position list")
    selected: list[int] = []
    for item in value:
        if (
            isinstance(item, bool)
            or not isinstance(item, (int, np.integer))
            or not 0 <= int(item) < plan.candidate_trajectories
        ):
            raise ValueError("invalid Morris selected position")
        selected.append(int(item))
    return tuple(selected)


def _effects(
    values: NDArray[np.float64],
    design: MorrisDesignProvenance | GroupedMorrisDesign,
    labels: tuple[str, ...],
) -> NDArray[np.float64]:
    plan = design.plan
    if values.shape != (plan.evaluated_rows,) or not np.all(np.isfinite(values)):
        raise ValueError("Morris outputs must retain every finite design row")
    result = np.empty((plan.retained_trajectories, len(labels)), dtype=float)
    delta = plan.num_levels / (2 * (plan.num_levels - 1))
    width = len(labels) + 1
    moves = (
        ((role.trajectory, role.step, role.group) for role in design.row_roles)
        if isinstance(design, GroupedMorrisDesign)
        else (
            (role.trajectory, role.step, role.changed_parameter)
            for role in design.row_roles
        )
    )
    for trajectory, step, label in moves:
        if step == 0:
            continue
        if label is None:
            raise ValueError("Morris changed row has no parameter/group identity")
        index = trajectory * width + step
        result[trajectory, labels.index(label)] = (
            abs(float(values[index]) - float(values[index - 1])) / delta
        )
    if not np.all(np.isfinite(result)):
        raise ValueError(
            "Morris elementary effects are not representable as finite values"
        )
    return result


def _mean(values: NDArray[np.float64]) -> float:
    scale = float(np.max(np.abs(values)))
    return 0.0 if scale == 0 else float(np.mean(values / scale)) * scale


def preflight_morris_confirmation(
    model: ModelIR,
    task: SensitivityTaskIR,
    request: MorrisPopulationConfirmationRequest,
    *,
    dose: float | None = None,
) -> MorrisConfirmationPlan:
    """Validate a confirmation request before allocating a tracked Run or bundle."""
    plan = morris_population_confirmation_plan(task, request)
    if has_random_outputs(model, task.metrics):
        raise ValueError(
            "Morris population confirmation requires deterministic outputs"
        )
    model_names = {parameter.name for parameter in model.parameters}
    if any(parameter.name not in model_names for parameter in task.parameters):
        raise ValueError("Morris varied parameters must belong to the supplied model")
    _preflight_task_metrics(task.metrics, dose)
    return plan


def run_morris_population_confirmation(
    model: ModelIR,
    task: SensitivityTaskIR,
    *,
    request: MorrisPopulationConfirmationRequest,
    dose: float | None = None,
    metric_options: MetricGridOptions | None = None,
    solver_options: MetricSolverOptions | None = None,
    use_prepared_rhs: bool = False,
    compile_metrics: bool = True,
) -> MorrisPopulationConfirmationResult:
    """Evaluate the observed screen and independent random confirmation serially.

    The declared seed preserves the screening design. Separate recorded child
    streams are allocated before any evaluation. Complete candidate geometry
    and every evaluated row, response and coherent effect are retained; failures
    and interruptions
    propagate without dropping or retrying a batch. Population intervals and
    translated observed-screen errors remain distinct from legacy bootstrap.
    This direct Python entry point returns evidence. Tracked Study execution
    uses the same engine through forward_execution. General coverage
    qualification remains false.
    """
    plan = preflight_morris_confirmation(model, task, request, dose=dose)
    critical = float(
        student_t.isf((1 - task.confidence_level) / 2, request.batches - 1)
    )
    if not math.isfinite(critical):
        raise ValueError(
            "confidence_level produces a nonfinite Student-t critical value"
        )
    root = task.seed if task.seed is not None else secrets.randbits(128)
    streams = _streams(root, request.batches)
    names = tuple(p.name for p in task.parameters)
    grouping = resolve_sensitivity_groups(names, task.groups)
    labels = grouping.names if grouping is not None else names
    problem = _salib_problem(model, task)
    if grouping is not None:
        problem["groups"] = list(grouping.parameter_groups)
    bounds = tuple((row[0], row[1]) for row in problem["bounds"])
    if any(
        not math.isfinite(lower)
        or not math.isfinite(upper)
        or not math.isfinite(upper - lower)
        or lower >= upper
        for lower, upper in bounds
    ):
        raise ValueError("Morris bounds require finite ordered endpoints and widths")
    solver_options, metric_options = _forward_task_numerics(
        model, task, solver_options, metric_options, use_prepared_rhs=use_prepared_rhs
    )
    numeric_plan: NumericPlan | None = None
    if use_prepared_rhs:
        from kinedym.backends.numeric_plan import build_prepared_rhs_plan

        numeric_plan = build_prepared_rhs_plan(model)

    def evaluate(
        samples: NDArray[np.float64],
        current: MorrisDesignPlan,
        native: NativeOdeModel | None,
    ) -> MorrisEvaluatedDesign:
        design = _design(samples, names, current, bounds, grouping)
        raw_values = _evaluate_parameter_table(
            model,
            task.metrics,
            {name: samples[:, index] for index, name in enumerate(names)},
            metric_times=task.metric_times,
            dose=dose,
            metric_options=metric_options,
            solver_options=solver_options,
            numeric_plan=numeric_plan,
            compile_metrics=compile_metrics,
            native_model=native,
        )
        if set(raw_values) != {metric.name for metric in task.metrics}:
            raise ValueError("Morris evaluation did not return every declared metric")
        values = {
            name: np.asarray(array, dtype=np.float64)
            for name, array in raw_values.items()
        }
        effects = {
            name: _effects(array, design, labels) for name, array in values.items()
        }
        return MorrisEvaluatedDesign(samples, values, effects, design)

    random_screen_plan = MorrisDesignSettings(
        num_levels=plan.screening.num_levels
    ).resolve(task.samples, len(names), len(task.metrics), group_count=len(labels))
    normalized_problem = problem.copy()
    normalized_problem["bounds"] = [[0.0, 1.0] for _ in names]
    normalized = np.asarray(
        morris.sample(
            normalized_problem,
            task.samples,
            num_levels=plan.screening.num_levels,
            seed=root,
        ),
        dtype=float,
    )
    limits = np.asarray(bounds, dtype=float)
    candidates = normalized * (limits[:, 1] - limits[:, 0]) + limits[:, 0]
    validated_candidates = _design(
        candidates, names, random_screen_plan, bounds, grouping
    )
    candidate_design = MorrisCandidateGeometry(
        plan.screening.num_levels,
        plan.screening.candidate_trajectories,
        len(candidates),
        names,
        bounds,
        grouping,
        validated_candidates.row_roles,
    )
    positions = _select(normalized, plan.screening)
    width = len(labels) + 1
    with _prepare_task_native_model(model, solver_options, numeric_plan) as native:
        screen = evaluate(
            candidates.reshape(-1, width, len(names))[list(positions)].reshape(
                -1, len(names)
            ),
            plan.screening,
            native,
        )
        confirmation = tuple(
            evaluate(
                np.asarray(
                    morris.sample(
                        problem,
                        request.trajectories_per_batch,
                        num_levels=plan.screening.num_levels,
                        seed=stream.seed,
                    ),
                    dtype=float,
                ),
                plan.per_confirmation_batch,
                native,
            )
            for stream in streams
        )
    metrics: dict[str, dict[str, MorrisConfirmedEffect]] = {}
    for metric in task.metrics:
        effects: dict[str, MorrisConfirmedEffect] = {}
        for index, label in enumerate(labels):
            points = np.asarray(
                [_mean(batch.effects[metric.name][:, index]) for batch in confirmation],
                dtype=float,
            )
            estimate = _mean(points)
            scale = float(np.max(points))
            se = (
                0.0
                if scale == 0
                else float(np.std(points / scale, ddof=1) / math.sqrt(request.batches))
                * scale
            )
            half_width = critical * se
            lower, upper = estimate - half_width, estimate + half_width
            observed = _mean(screen.effects[metric.name][:, index])
            error = MorrisObservedScreenError(
                observed - estimate, observed - upper, observed - lower
            )
            if not all(
                math.isfinite(value)
                for value in (
                    estimate,
                    se,
                    half_width,
                    lower,
                    upper,
                    observed,
                    error.estimate,
                    error.lower,
                    error.upper,
                )
            ):
                raise ValueError(
                    "Morris aggregation produced a nonfinite estimate or interval"
                )
            population = MorrisPopulationEstimate(
                estimate,
                se,
                half_width,
                lower,
                upper,
                tuple(float(point) for point in points),
            )
            effects[label] = MorrisConfirmedEffect(observed, population, error)
        metrics[metric.name] = effects
    return MorrisPopulationConfirmationResult(
        task.name,
        names,
        grouping,
        plan,
        root,
        streams,
        task.confidence_level,
        candidates,
        normalized,
        candidate_design,
        positions,
        screen,
        confirmation,
        metrics,
        _analysis_run_metadata(
            model,
            solver_options=solver_options,
            prepared_rhs=use_prepared_rhs,
            seed=root,
            extra_packages=("SALib",),
        ),
        {name: version(name) for name in ("numpy", "scipy", "SALib")},
    )
