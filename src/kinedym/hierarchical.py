"""Hierarchical (multi-level) Bayesian parameter estimation.

Nested-first, factor-set-based. The data model describes observations
plus a *set* of named grouping factors arranged as a nested tree
(e.g. population -> species -> sex -> study -> individual). Between-group
variability (omega) at each factor is an *estimated* parameter with its
own prior -- not a fixed constant -- which is the defining difference
from Monte Carlo forward propagation.

The factor set and result types are deliberately general so crossed
factors and additional random-effect parameters slot in later without
reworking the data model or the reported posteriors.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
from functools import lru_cache, partial
from itertools import pairwise
from pathlib import Path
from time import perf_counter, process_time
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kinedym.sampled_noise import SampledNoise, apply_sampled_noise, sampled_noise

if TYPE_CHECKING:
    from kinedym.backends.native_compiler import NativeCompilerChoice
    from kinedym.backends.native_ode import NativeOdeModel
    from kinedym.backends.numeric_plan import NumericPlan
    from kinedym.demetropolisz import DEMetropolisZRun
    from kinedym.native_inference_numerics import NativeInferenceNumerics
    from kinedym.native_nuts import NativeNutsRun
    from kinedym.prepared_target import PreparedTargetInputs
    from kinedym.sampling import RandomWalkRun

from kinedym.analysis import (
    default_forward_integration,
)
from kinedym.conditional import ConditionalDistributionSpec, ConditionalPlan
from kinedym.conditional_units import prepare_conditional_distribution
from kinedym.dataclass_identity import identity_fields
from kinedym.distributions import (
    normalize_lognormal_parameters,
    normalize_truncated_lognormal_parameters,
)
from kinedym.estimation_qualification import (
    EventOccupancyEvidence,
    EventSignatureRecorder,
    InferenceQualification,
    PrecisionDecision,
    inference_qualified,
    posterior_root_event_occupancy,
    precision_stop_reason,
)
from kinedym.estimation_qualification import (
    SamplerHealth as SamplerHealth,
)
from kinedym.estimation_qualification import (
    _arviz_diagnostics as _arviz_diagnostics,
)
from kinedym.estimation_qualification import (
    _assess_sampler_health as _assess_sampler_health,
)
from kinedym.estimation_qualification import (
    _ConvergenceDiagnostics as _ConvergenceDiagnostics,
)
from kinedym.estimation_qualification import (
    _flatten_site_diagnostic_samples as _flatten_site_diagnostic_samples,
)
from kinedym.estimation_qualification import (
    consecutive_precision_met as consecutive_precision_met,
)
from kinedym.estimation_validation import (
    BOUNDED_PRIOR_FAMILIES,
    ResolvedInferenceProfile,
    estimation_prior_parameters,
    estimation_prior_support,
    resolve_inference_profile,
    resolve_prior_support,
    sampler_arguments,
    task_integration_solver_options,
)
from kinedym.instrumentation import (
    record_native_predictions_call,
    record_output_extraction,
    record_prior_construction_call,
    record_prior_distribution_construction,
    record_target_evaluation,
    record_target_group_cache_hit,
    record_target_solver_failure,
)
from kinedym.ir import (
    CovariateIR,
    ErrorModelIR,
    ErrorModelKind,
    EstimationTaskIR,
    ExpressionIR,
    FunctionCallIR,
    HierarchicalParameterIR,
    HierarchicalSpecIR,
    LikelihoodIR,
    ModelIR,
    NameIR,
    NoiseModelIR,
    NumberIR,
    ObservationMappingIR,
    UnaryOperator,
    UnaryOpIR,
)
from kinedym.joint_diagnostics import (
    JOINT_DIAGNOSTICS_POLICY,
    JointDiagnosticSummary,
    joint_diagnostic_samples,
)
from kinedym.likelihood_families import (
    DISCRETE_ERROR_KINDS,
    PROPORTIONAL_LIKELIHOOD_SEMANTICS,
    family_policy,
    lognormal_logpdf_log_space,
    pointwise_log_likelihood_by_output_numpy,
    pointwise_log_likelihood_numpy,
    validate_observations_numpy,
)
from kinedym.prior_expressions import PriorExpressionContext
from kinedym.result_table import ResultTable, TableCell, result_table
from kinedym.run_outcome import RunOutcome, estimation_outcome
from kinedym.units import UnitSystem, default_unit_system

_native_pointwise_log_likelihood = pointwise_log_likelihood_numpy
_native_pointwise_log_likelihood_by_output = pointwise_log_likelihood_by_output_numpy

__all__ = [
    "ESTIMATION_RESULT_SCHEMA",
    "ESTIMATION_SAMPLES_SCHEMA",
    "RESOLVED_ESTIMATION_SCHEMA",
    "SUPPORTED_ESTIMATION_RESULT_SCHEMAS",
    "SUPPORTED_ESTIMATION_SAMPLES_SCHEMAS",
    "SUPPORTED_RESOLVED_ESTIMATION_SCHEMAS",
    "EstimationQuality",
    "FactorIR",
    "HierarchicalDataset",
    "HierarchicalEstimateResult",
    "HierarchicalNodePosterior",
    "HierarchicalParameterPosterior",
    "InitializationDiagnostics",
    "LevelEffectSpec",
    "PreparedEstimationTask",
    "PriorSpec",
    "RandomEffectSpec",
    "SamplerHealth",
    "assemble_hierarchical_log_values",
    "assemble_hierarchical_values",
    "assess_estimation_quality",
    "check_estimation_result_schema",
    "check_estimation_samples_schema",
    "check_resolved_estimation_schema",
    "estimate_hierarchical_parameters",
    "estimate_task_parameters",
    "generate_deep_decay_dataset",
    "generate_nested_decay_dataset",
    "load_estimation_dataset",
    "load_flat_dataset",
    "load_hierarchical_dataset",
    "noise_spec_from_task",
    "prepare_estimation_task",
    "random_effects_from_task",
    "validate_spine_containment",
]

#: Schema identifier for ``HierarchicalEstimateResult.to_json()``. Bump this
#: (and add the prior value to ``SUPPORTED_ESTIMATION_RESULT_SCHEMAS``) only
#: for a change that removes or repurposes an existing field, or otherwise
#: changes how an existing field must be interpreted -- purely additive new
#: fields do not require a bump. See ``check_estimation_result_schema``.
#:
#: v2 removed the dense ``final_proposal_covariance`` field. It held the
#: fully scaled block-diagonal proposal covariance and grew with the square of
#: the parameter count, while the information it carried is recoverable from
#: ``final_block_covariance`` (block-local, already scaled by
#: ``final_block_multiplier``) and from the marginals in
#: ``final_marginal_proposal_sd``. v1 payloads remain readable and are
#: validated against ``SUPPORTED_ESTIMATION_RESULT_SCHEMAS``.
#: v3 drops the single-valued ``backend`` field.
ESTIMATION_RESULT_SCHEMA = "kinedym.estimation-result/v3"
SUPPORTED_ESTIMATION_RESULT_SCHEMAS = frozenset(
    {
        "kinedym.estimation-result/v1",
        "kinedym.estimation-result/v2",
        ESTIMATION_RESULT_SCHEMA,
    }
)

#: Schema identifiers for the fully lowered task description and the NPZ
#: sample archive. These are independent of both the enclosing result-bundle
#: manifest and the summary result above: each durable artifact can therefore
#: be validated before a reader interprets its fields or array names.
#: v5 drops the single-valued ``backend`` field.
RESOLVED_ESTIMATION_SCHEMA = "kinedym.resolved-estimation/v5"
SUPPORTED_RESOLVED_ESTIMATION_SCHEMAS = frozenset(
    {
        "kinedym.resolved-estimation/v1",
        "kinedym.resolved-estimation/v2",
        "kinedym.resolved-estimation/v3",
        "kinedym.resolved-estimation/v4",
        RESOLVED_ESTIMATION_SCHEMA,
    }
)
ESTIMATION_SAMPLES_SCHEMA = "kinedym.estimation-samples/v1"
SUPPORTED_ESTIMATION_SAMPLES_SCHEMAS = frozenset({ESTIMATION_SAMPLES_SCHEMA})
_ESTIMATION_SAMPLES_METADATA_KEY = "__kinedym_metadata__"


def _check_estimation_schema(
    payload: Mapping[str, object],
    supported: frozenset[str],
    component: str,
) -> None:
    schema = payload.get("schema")
    if schema not in supported:
        supported_text = ", ".join(sorted(supported))
        raise ValueError(
            f"unsupported {component} schema {schema!r}; supported: {supported_text}"
        )


def check_estimation_result_schema(payload: Mapping[str, object]) -> None:
    """Raise ``ValueError`` if ``payload``'s declared schema is unsupported.

    Intended for any future code that reads back a ``results/result.json``
    (or an equivalent estimation-result payload) written by a possibly older
    revision -- e.g. LOO/WAIC or posterior-predictive tooling loading an
    archived bundle. Call this before attempting to interpret ``payload``'s
    fields, so an incompatible artifact fails with a precise, actionable
    error naming the schema rather than a KeyError partway through use.
    """
    _check_estimation_schema(
        payload, SUPPORTED_ESTIMATION_RESULT_SCHEMAS, "estimation result"
    )


def check_resolved_estimation_schema(payload: Mapping[str, object]) -> None:
    """Validate a serialized :class:`PreparedEstimationTask` payload."""
    _check_estimation_schema(
        payload, SUPPORTED_RESOLVED_ESTIMATION_SCHEMAS, "resolved estimation"
    )


def check_estimation_samples_schema(archive: Any) -> None:
    """Validate an open estimation sample NPZ before interpreting array names.

    ``archive`` is normally the ``NpzFile`` returned by ``numpy.load``. The
    metadata is a scalar JSON string so loading never requires pickle support.
    """
    if _ESTIMATION_SAMPLES_METADATA_KEY not in archive:
        raise ValueError("estimation samples archive is missing schema metadata")
    encoded = np.asarray(archive[_ESTIMATION_SAMPLES_METADATA_KEY])
    if encoded.shape != () or encoded.dtype.kind not in {"S", "U"}:
        raise ValueError("estimation samples metadata must be a scalar JSON string")
    value = encoded.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    try:
        payload = json.loads(value)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError("estimation samples metadata is not valid JSON") from error
    if not isinstance(payload, Mapping):
        raise ValueError("estimation samples metadata must be a JSON object")
    _check_estimation_schema(
        payload, SUPPORTED_ESTIMATION_SAMPLES_SCHEMAS, "estimation samples"
    )
    declared = payload.get("arrays")
    if not isinstance(declared, Mapping):
        raise ValueError("estimation samples metadata arrays must be an object")
    actual_names = set(archive.files) - {_ESTIMATION_SAMPLES_METADATA_KEY}
    if set(declared) != actual_names:
        raise ValueError("estimation samples metadata does not match archive arrays")
    for name, description in declared.items():
        if not isinstance(name, str) or not isinstance(description, Mapping):
            raise ValueError("estimation samples array metadata must be objects")
        values = np.asarray(archive[name])
        if description.get("shape") != list(values.shape):
            raise ValueError(
                f"estimation samples metadata has wrong shape for {name!r}"
            )
        if description.get("dtype") != str(values.dtype):
            raise ValueError(
                f"estimation samples metadata has wrong dtype for {name!r}"
            )


@dataclass(frozen=True, slots=True)
class PriorSpec:
    """A named distribution with keyword parameters, consumed by a backend.

    ``distribution`` matches the DSL / checker vocabulary ("lognormal",
    "normal", "halfnormal", "uniform", "student_t"). ``parameters`` are the
    named arguments already reduced to plain floats. A ``lognormal`` spec is
    normalized on construction to the canonical ``{"meanlog", "sdlog"}`` pair,
    whichever of the accepted keyword spellings (``meanlog``/``gm`` and
    ``sdlog``/``gsd``) the caller passed. ``support`` is canonical inference
    metadata: unbounded Normal and Student-t, and bounded priors whose lower
    bound is negative, default to ``real``; other forms default to ``positive``.
    """

    distribution: str
    parameters: Mapping[str, float]
    support: str | None = None

    def __post_init__(self) -> None:
        family = self.distribution.lower()
        support = resolve_prior_support(family, self.parameters, self.support)
        object.__setattr__(self, "distribution", family)
        object.__setattr__(self, "support", support)
        if family == "lognormal":
            object.__setattr__(
                self,
                "parameters",
                normalize_lognormal_parameters(dict(self.parameters)),
            )
        elif family == "trunclognormal":
            object.__setattr__(
                self,
                "parameters",
                normalize_truncated_lognormal_parameters(dict(self.parameters)),
            )


@dataclass(frozen=True, slots=True)
class LevelEffectSpec:
    """Between-group variability (omega) contributed by one factor.

    ``factor`` names the grouping factor this random effect varies over
    (e.g. "study", "individual"). ``omega_prior`` is the prior on the
    standard deviation of the group offsets at this level; it is estimated,
    not fixed. Non-centered reparameterization samples raw offsets and
    scales them by the drawn omega.
    """

    factor: str
    omega_prior: PriorSpec = field(
        default_factory=lambda: PriorSpec("halfnormal", {"sd": 1.0})
    )
    conditional_on_parent: bool = True
    parent_parameter: str | None = None
    variability_parameter: str | None = None
    conditional: ConditionalDistributionSpec | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.conditional_on_parent, bool):
            raise TypeError("conditional_on_parent must be a bool")
        if self.conditional is not None and (
            self.parent_parameter is not None or self.variability_parameter is not None
        ):
            raise ValueError(
                "explicit conditional distributions cannot also use "
                "legacy parent/variance fields"
            )


@dataclass(frozen=True, slots=True)
class RandomEffectSpec:
    """A statistical parameter that can vary hierarchically across factors.

    ``mu_prior`` is the optional prior on the population-level typical value.
    Without it, every ``levels`` entry must specify an explicit conditional
    distribution for the group value. Legacy levels estimate a between-group
    spread: positive population priors use multiplicative effects in log space;
    real-support priors use additive effects on the natural scale. A parameter
    can vary at several nested levels at once. ``inference_only`` keeps an
    explicitly declared latent parameter out of solver overrides while retaining
    its prior, conditional dependencies, and posterior summaries. ``unit`` records
    its declaration unit in prepared-task metadata.
    """

    parameter: str
    mu_prior: PriorSpec | None = None
    levels: tuple[LevelEffectSpec, ...] = ()
    inference_only: bool = False
    unit: str | None = None

    def __post_init__(self) -> None:
        if self.mu_prior is None and (
            not self.levels or any(level.conditional is None for level in self.levels)
        ):
            raise ValueError(
                "a group-only parameter requires explicit conditional distributions "
                "at every declared level"
            )


def _validate_effect_support(effects: Sequence[RandomEffectSpec]) -> None:
    """Require positive scales while allowing signed additive hierarchies."""
    real_parameters = {
        effect.parameter
        for effect in effects
        if effect.mu_prior is not None and effect.mu_prior.support == "real"
    }
    for effect in effects:
        for level in effect.levels:
            if (
                level.variability_parameter is None
                and level.conditional is None
                and level.omega_prior.support != "positive"
            ):
                raise ValueError(
                    f"omega prior for {effect.parameter!r} at {level.factor!r} "
                    "requires positive support"
                )
            if level.variability_parameter in real_parameters:
                raise ValueError(
                    f"hierarchical variability parameter "
                    f"{level.variability_parameter!r} for {effect.parameter!r} "
                    "requires positive support"
                )
            if (
                effect.mu_prior is not None
                and effect.mu_prior.support == "positive"
                and level.parent_parameter in real_parameters
            ):
                raise ValueError(
                    f"positive hierarchical parameter {effect.parameter!r} "
                    f"cannot use real-support parent "
                    f"{level.parent_parameter!r} with a log link"
                )


def _conditional_plan(
    effects: Sequence[RandomEffectSpec], factors: Mapping[str, FactorIR]
) -> ConditionalPlan | None:
    if any(
        level.conditional is not None for effect in effects for level in effect.levels
    ):
        return ConditionalPlan(effects, factors)
    return None


def _evaluate_conditional_plan(
    plan: ConditionalPlan,
    population_values: Mapping[str, Any],
    sites: Mapping[str, Any],
    finest: str,
    xp: Any = np,
    *,
    density: bool = True,
) -> tuple[dict[str, Any], Any, dict[tuple[str, str], Any]]:
    return plan.evaluate(
        population_values,
        {
            (p, f): sites[f"{p}_omega_{f}"]
            for (p, f), (_, level) in plan.nodes.items()
            if level.conditional is None and level.variability_parameter is None
        },
        {(p, f): sites[f"{p}_eta_{f}"] for p, f in plan.nodes},
        finest,
        xp,
        density=density,
    )


def assemble_hierarchical_log_values(
    population_value: Any,
    effect: RandomEffectSpec,
    omega_values: Mapping[str, Any],
    eta_values: Mapping[str, Any],
    ancestor_maps: Mapping[str, Any],
    num_finest_groups: int,
    population_values: Mapping[str, Any] | None = None,
) -> Any:
    """Assemble finest-level values from population and conditional effects.

    A level effect is conditional on the value assembled at its parent level
    by default. With the log link used by positive hierarchical parameters,
    this is the MCSim-style construction

    ``log(child) = log(parent) + omega * eta``.

    ``conditional_on_parent=False`` makes that level independent of earlier
    level effects while retaining the population value as its reference. The
    function deliberately accepts NumPy and JAX-like arrays so both the
    gradient and random-walk samplers use the same hierarchy semantics.
    """
    if any(level.conditional is not None for level in effect.levels):
        raise ValueError("explicit conditional levels require the full ConditionalPlan")
    assert effect.mu_prior is not None
    base = np.log(population_value)
    if ancestor_maps:
        template = next(iter(ancestor_maps.values()))
        log_values = base + 0.0 * template
    else:
        log_values = base + np.zeros(num_finest_groups)
    for level in effect.levels:
        if level.parent_parameter is not None:
            if level.parent_parameter == effect.parameter:
                parent_log_values = log_values
            elif (
                population_values is not None
                and level.parent_parameter in population_values
            ):
                parent = population_values[level.parent_parameter]
                parent_log_values = np.log(parent) + 0.0 * log_values
            else:
                raise ValueError(
                    f"conditional hierarchy parent {level.parent_parameter!r} "
                    f"for {effect.parameter!r} is unavailable"
                )
            log_values = parent_log_values
        elif not level.conditional_on_parent:
            log_values = base + 0.0 * next(iter(ancestor_maps.values()))
        if level.variability_parameter is not None:
            if (
                population_values is None
                or level.variability_parameter not in population_values
            ):
                raise ValueError(
                    f"conditional hierarchy variability parameter "
                    f"{level.variability_parameter!r} for {effect.parameter!r} "
                    "is unavailable"
                )
            variance = population_values[level.variability_parameter]
            omega = np.sqrt(variance)
        else:
            omega = omega_values[level.factor]
        offsets = omega * eta_values[level.factor]
        log_values = log_values + offsets[ancestor_maps[level.factor]]
    return log_values


def _factor_ancestor_indices(
    factor_name: str,
    ancestor_name: str,
    factors: Mapping[str, FactorIR],
) -> np.ndarray:
    """Map groups to an included ancestor, allowing skipped factor levels."""
    indices = np.arange(factors[factor_name].num_groups)
    current = factor_name
    visited: set[str] = set()
    while current != ancestor_name:
        if current in visited or factors[current].parent is None:
            raise ValueError("effect levels must follow the dataset's nested hierarchy")
        visited.add(current)
        factor = factors[current]
        indices = np.asarray(factor.parent_of_group, dtype=int)[indices]
        assert factor.parent is not None
        current = factor.parent
    return indices


def assemble_centered_hierarchical_values(
    population_value: Any,
    effect: RandomEffectSpec,
    omega_values: Mapping[str, Any],
    level_values: Mapping[str, Any],
    factors_by_name: Mapping[str, FactorIR],
) -> tuple[Any, Any]:
    """Centered nested-hierarchy assembly for positive additive effects.

    Each level's sampled coordinate is that group's own log-value directly,
    with prior ``Normal(parent_log_value, omega)`` -- unlike the non-centered
    form in ``assemble_hierarchical_log_values``, whose eta offsets carry a
    fixed standard-normal prior independent of the sampled omega. Returns the
    finest-level natural-scale values and this effect's total log-prior
    contribution from its level coordinates, including the omega-dependent
    normalizing term (``-log(omega)`` per group) the non-centered form does
    not need: the two parameterizations differ by exactly this Jacobian term
    for the affine map ``x = parent + omega * eta``.

    Experimental, native-random-walk-only (``coordinated_location_shifts``'s
    caller enforces the same scope): positive-support population priors,
    conditional levels with no cross-parameter dependencies, so every
    level's parent is simply the previous level's own sampled value (or the
    population value, for the first included level). Effects may skip factors
    or end above the finest factor; returned values are broadcast to leaves.
    """
    xp = np
    previous_values = xp.log(population_value)
    previous_factor: str | None = None
    log_prior: Any = 0.0
    for level in effect.levels:
        omega = omega_values[level.factor]
        this_values = level_values[level.factor]
        if previous_factor is None:
            parent_broadcast = previous_values + 0.0 * this_values
        else:
            parent_of_group = _factor_ancestor_indices(
                level.factor, previous_factor, factors_by_name
            )
            parent_broadcast = previous_values[parent_of_group]
        residual = (this_values - parent_broadcast) / omega
        log_prior = (
            log_prior - this_values.shape[0] * xp.log(omega) - 0.5 * xp.sum(residual**2)
        )
        previous_values = this_values
        previous_factor = level.factor
    parents = {factor.parent for factor in factors_by_name.values()}
    leaves = [name for name in factors_by_name if name not in parents]
    if len(leaves) != 1:
        raise ValueError("centered effects require a single finest dataset factor")
    if previous_factor is None:
        return xp.exp(previous_values) + xp.zeros(
            factors_by_name[leaves[0]].num_groups
        ), log_prior
    indices = _factor_ancestor_indices(leaves[0], previous_factor, factors_by_name)
    return xp.exp(previous_values[indices]), log_prior


def _center_native_initial_position(
    position: np.ndarray,
    effects: Sequence[RandomEffectSpec],
    slices: Mapping[str, slice],
    factors: Mapping[str, FactorIR],
) -> np.ndarray:
    """Convert a non-centered starting draw without changing its physical state."""
    centered = position.copy()
    for effect in effects:
        parent_values = position[slices[f"{effect.parameter}_mu"]][0]
        parent_factor: str | None = None
        for level in effect.levels:
            if parent_factor is not None:
                parent_values = parent_values[
                    _factor_ancestor_indices(level.factor, parent_factor, factors)
                ]
            site = slices[f"{effect.parameter}_eta_{level.factor}"]
            omega = np.exp(
                position[slices[f"{effect.parameter}_omega_{level.factor}"]][0]
            )
            centered[site] = parent_values + omega * position[site]
            parent_values = centered[site]
            parent_factor = level.factor
    return centered


def assemble_hierarchical_values(
    population_value: Any,
    effect: RandomEffectSpec,
    omega_values: Mapping[str, Any],
    eta_values: Mapping[str, Any],
    ancestor_maps: Mapping[str, Any],
    num_finest_groups: int,
    population_values: Mapping[str, Any] | None = None,
) -> Any:
    """Assemble natural-scale finest-group values using support-aware links.

    Positive parameters retain the multiplicative log link. Real-support
    parameters use ``child = parent + omega * eta``, which permits negative
    population and group values without weakening the positivity requirement
    on the standard-deviation parameter ``omega``.
    """
    if any(level.conditional is not None for level in effect.levels):
        raise ValueError("explicit conditional levels require the full ConditionalPlan")
    assert effect.mu_prior is not None
    if effect.mu_prior.support == "positive":
        log_values = assemble_hierarchical_log_values(
            population_value,
            effect,
            omega_values,
            eta_values,
            ancestor_maps,
            num_finest_groups,
            population_values,
        )
        return np.exp(log_values)

    if ancestor_maps:
        template = next(iter(ancestor_maps.values()))
        values = population_value + 0.0 * template
    else:
        values = np.full(num_finest_groups, population_value)
    base = values
    for level in effect.levels:
        if level.parent_parameter is not None:
            if level.parent_parameter == effect.parameter:
                parent_values = values
            elif (
                population_values is not None
                and level.parent_parameter in population_values
            ):
                parent_values = population_values[level.parent_parameter] + 0.0 * values
            else:
                raise ValueError(
                    f"conditional hierarchy parent {level.parent_parameter!r} "
                    f"for {effect.parameter!r} is unavailable"
                )
            values = parent_values
        elif not level.conditional_on_parent:
            values = base
        if level.variability_parameter is not None:
            if (
                population_values is None
                or level.variability_parameter not in population_values
            ):
                raise ValueError(
                    f"conditional hierarchy variability parameter "
                    f"{level.variability_parameter!r} for {effect.parameter!r} "
                    "is unavailable"
                )
            variance = population_values[level.variability_parameter]
            omega = np.sqrt(variance)
        else:
            omega = omega_values[level.factor]
        offsets = omega * eta_values[level.factor]
        values = values + offsets[ancestor_maps[level.factor]]
    return values


def _hierarchical_node_posteriors(
    effects: Sequence[RandomEffectSpec],
    dataset: HierarchicalDataset,
    site_samples: Mapping[str, np.ndarray],
    centered: bool = False,
) -> tuple[HierarchicalNodePosterior, ...]:
    """Recover posterior draws for each factor node from sampled sites.

    In centered mode, each level's eta site already holds that group's own
    natural-scale-log value directly (see
    ``assemble_centered_hierarchical_values``), so no parent/omega
    reconstruction is needed -- only a broadcast from that level's own
    groups out to the finest groups, matching how non-centered offsets are
    already broadcast via ``ancestor_maps``.
    """
    plan = _conditional_plan(
        effects, {factor.name: factor for factor in dataset.factors}
    )
    if plan is not None:
        _, _, group_values = _evaluate_conditional_plan(
            plan,
            {
                effect.parameter: site_samples[f"{effect.parameter}_mu"]
                for effect in effects
                if effect.mu_prior is not None
            },
            site_samples,
            dataset.finest_factor.name,
            density=False,
        )
        return tuple(
            HierarchicalNodePosterior(
                parameter=parameter,
                factor=factor,
                group=group,
                samples=values[..., group].reshape(-1),
                chain_samples=values[..., group],
                label=(
                    plan.factors[factor].labels[group]
                    if len(plan.factors[factor].labels)
                    == plan.factors[factor].num_groups
                    else None
                ),
            )
            for (parameter, factor), values in group_values.items()
            for group in range(plan.factors[factor].num_groups)
        )
    ancestor_maps = _ancestor_maps(dataset)
    finest_groups = dataset.finest_factor.num_groups
    nodes: list[HierarchicalNodePosterior] = []
    for effect in effects:
        if not effect.levels:
            continue
        population = site_samples[f"{effect.parameter}_mu"]
        assert effect.mu_prior is not None
        positive = effect.mu_prior.support == "positive"
        population_reference = np.log(population) if positive else population
        linked_values = np.broadcast_to(
            population_reference[..., None],
            (*population.shape, finest_groups),
        ).copy()
        base = linked_values.copy()
        for level in effect.levels:
            if centered:
                level_values = site_samples[f"{effect.parameter}_eta_{level.factor}"]
                linked_values = level_values[..., ancestor_maps[level.factor]]
                factor = next(
                    item for item in dataset.factors if item.name == level.factor
                )
                for group in range(factor.num_groups):
                    descendants = np.flatnonzero(ancestor_maps[level.factor] == group)
                    group_samples = linked_values[..., descendants[0]]
                    if positive:
                        group_samples = np.exp(group_samples)
                    nodes.append(
                        HierarchicalNodePosterior(
                            parameter=effect.parameter,
                            factor=level.factor,
                            group=group,
                            samples=group_samples.reshape(-1),
                            chain_samples=group_samples,
                            label=(
                                factor.labels[group]
                                if len(factor.labels) == factor.num_groups
                                else None
                            ),
                        )
                    )
                continue
            if level.parent_parameter is not None:
                if level.parent_parameter == effect.parameter:
                    parent_values = linked_values
                else:
                    parent = site_samples[f"{level.parent_parameter}_mu"]
                    parent_reference = np.log(parent) if positive else parent
                    parent_values = np.broadcast_to(
                        parent_reference[..., None],
                        (*parent.shape, finest_groups),
                    )
                linked_values = parent_values
            elif not level.conditional_on_parent:
                linked_values = base.copy()
            if level.variability_parameter is None:
                omega = site_samples[f"{effect.parameter}_omega_{level.factor}"]
            else:
                omega = np.sqrt(site_samples[f"{level.variability_parameter}_mu"])
            offsets = (
                omega[..., None]
                * site_samples[f"{effect.parameter}_eta_{level.factor}"]
            )
            linked_values = linked_values + offsets[..., ancestor_maps[level.factor]]
            factor = next(item for item in dataset.factors if item.name == level.factor)
            for group in range(factor.num_groups):
                descendants = np.flatnonzero(ancestor_maps[level.factor] == group)
                group_samples = linked_values[..., descendants[0]]
                if positive:
                    group_samples = np.exp(group_samples)
                nodes.append(
                    HierarchicalNodePosterior(
                        parameter=effect.parameter,
                        factor=level.factor,
                        group=group,
                        samples=group_samples.reshape(-1),
                        chain_samples=group_samples,
                        label=(
                            factor.labels[group]
                            if len(factor.labels) == factor.num_groups
                            else None
                        ),
                    )
                )
    return tuple(nodes)


def _float_value(expression: ExpressionIR) -> float | None:
    """Reduce a numeric prior argument to a plain float, if it is one."""
    if isinstance(expression, NumberIR):
        return float(expression.value)
    if isinstance(expression, UnaryOpIR) and isinstance(expression.operand, NumberIR):
        value = float(expression.operand.value)
        return -value if expression.operator is UnaryOperator.MINUS else value
    return None


def _prior_spec_from_ir(
    distribution: str,
    named_arguments: Mapping[str, ExpressionIR],
    arguments: Sequence[ExpressionIR] = (),
    *,
    parameter_unit: str | None = None,
    unit_system: UnitSystem | None = None,
    context: PriorExpressionContext | None = None,
) -> PriorSpec:
    parameters = estimation_prior_parameters(
        distribution,
        arguments,
        named_arguments,
        parameter_unit=parameter_unit,
        unit_system=unit_system,
        context=context,
    )
    support = estimation_prior_support(
        distribution, named_arguments, parameters=parameters
    )
    return PriorSpec(
        distribution=distribution.lower(), parameters=parameters, support=support
    )


def _prior_expression_context(
    task: EstimationTaskIR, model: ModelIR | None
) -> PriorExpressionContext:
    excluded = {prior.parameter for prior in task.priors} | {
        covariate.parameter for covariate in task.covariates
    }
    if task.hierarchical_spec is not None:
        excluded.update(
            parameter.parameter for parameter in task.hierarchical_spec.parameters
        )
    return PriorExpressionContext(
        {}
        if model is None
        else {parameter.name: parameter for parameter in model.parameters},
        frozenset(excluded),
        model_units=True,
    )


def random_effects_from_task(
    task: EstimationTaskIR,
    model: ModelIR | None = None,
    *,
    unit_system: UnitSystem | None = None,
) -> tuple[RandomEffectSpec, ...]:
    """Lower an estimation task's priors + hierarchical spec into engine specs.

    Each hierarchical parameter uses its population ``mu`` prior when declared;
    a parameter with only explicit group distributions can omit it. Levels are
    emitted in the declared coarse->fine spine order so ancestor maps line up.
    Pure and side-effect free -- the execution bridge calls this to feed
    ``estimate_hierarchical_parameters``.

    A task with no ``hierarchical { }`` spec is a flat (fully pooled)
    estimation: every declared prior becomes a population-level
    ``RandomEffectSpec`` with no levels, so it is fit as one shared value
    with no between-group variation.
    """
    latent_units = _latent_parameter_units(task, model, unit_system)
    context = _prior_expression_context(task, model)
    parameter_units = (
        {parameter.name: parameter.unit for parameter in model.parameters}
        if model is not None
        else {}
    )
    parameter_units.update(latent_units)
    mu_priors = {
        prior.parameter: _prior_spec_from_ir(
            prior.distribution,
            prior.named_arguments,
            prior.arguments,
            parameter_unit=parameter_units.get(prior.parameter),
            unit_system=unit_system,
            context=context,
        )
        for prior in task.priors
    }
    spec = task.hierarchical_spec
    if spec is None:
        return tuple(
            RandomEffectSpec(
                parameter=parameter,
                mu_prior=mu_prior,
                inference_only=parameter in latent_units,
                unit=latent_units.get(parameter),
            )
            for parameter, mu_prior in mu_priors.items()
        )
    hierarchy_by_parameter = {
        parameter.parameter: parameter for parameter in spec.parameters
    }
    group_only = {
        name
        for name, parameter in hierarchy_by_parameter.items()
        if parameter.levels and all(level.conditional for level in parameter.levels)
    }
    missing = sorted(set(hierarchy_by_parameter) - set(mu_priors) - group_only)
    if missing:
        missing_parameter = missing[0]
        msg = (
            f"hierarchical parameter {missing_parameter!r} has no population "
            "prior declared in the priors block"
        )
        raise ValueError(msg)
    effects: list[RandomEffectSpec] = []
    for name in dict.fromkeys((*mu_priors, *hierarchy_by_parameter)):
        mu_prior = mu_priors.get(name)
        parameter = hierarchy_by_parameter.get(name)
        if parameter is None:
            effects.append(
                RandomEffectSpec(
                    parameter=name,
                    mu_prior=mu_prior,
                    inference_only=name in latent_units,
                    unit=latent_units.get(name),
                )
            )
            continue
        omega_by_level = {level.level: level for level in parameter.levels}
        levels = tuple(
            LevelEffectSpec(
                factor=name,
                # An explicit conditional level gets its scale from the
                # named variance parameter. Its distribution marker is only
                # a compiler-level representation and must not be lowered as
                # an ordinary standalone prior.
                omega_prior=(
                    PriorSpec("halfnormal", {"sd": 1.0})
                    if omega_by_level[name].variability_parameter is not None
                    or omega_by_level[name].conditional
                    else _prior_spec_from_ir(
                        omega_by_level[name].distribution,
                        omega_by_level[name].named_arguments,
                        omega_by_level[name].arguments,
                        parameter_unit="unitless",
                        context=context,
                        unit_system=unit_system,
                    )
                ),
                parent_parameter=omega_by_level[name].parent_parameter,
                variability_parameter=omega_by_level[name].variability_parameter,
                conditional=(
                    prepare_conditional_distribution(
                        FunctionCallIR(
                            omega_by_level[name].distribution,
                            named_arguments=omega_by_level[name].named_arguments,
                        ),
                        parameter=parameter.parameter,
                        parameter_units=parameter_units,
                        unit_system=unit_system,
                    )
                    if omega_by_level[name].conditional
                    and (model is not None or latent_units)
                    else ConditionalDistributionSpec(
                        omega_by_level[name].distribution,
                        omega_by_level[name].named_arguments,
                    )
                    if omega_by_level[name].conditional
                    else None
                ),
            )
            for name in parameter.spine
            if name in omega_by_level
        )
        effects.append(
            RandomEffectSpec(
                parameter=name,
                mu_prior=mu_prior,
                levels=levels,
                inference_only=name in latent_units,
                unit=latent_units.get(name),
            )
        )
    _validate_effect_support(effects)
    return _apply_hierarchy_coordinates(task, tuple(effects))


def _apply_hierarchy_coordinates(
    task: EstimationTaskIR, effects: tuple[RandomEffectSpec, ...]
) -> tuple[RandomEffectSpec, ...]:
    """Mark the levels selected by ``coordinates { }`` as non-centered."""
    from kinedym.hierarchy_coordinates import (
        hierarchy_levels,
        resolve_hierarchy_coordinates,
    )

    if not task.hierarchy_coordinates:
        return effects
    if task.hierarchical_spec is None:
        raise ValueError("coordinates { } requires a hierarchical { } block")
    chosen, problems = resolve_hierarchy_coordinates(
        task.hierarchy_coordinates, hierarchy_levels(task.hierarchical_spec)
    )
    if problems:
        raise ValueError(problems[0].message)
    return tuple(
        replace(
            effect,
            levels=tuple(
                replace(
                    level,
                    conditional=replace(level.conditional, coordinate="noncentered"),
                )
                if level.conditional is not None
                and (effect.parameter, level.factor) in chosen
                else level
                for level in effect.levels
            ),
        )
        for effect in effects
    )


def _latent_parameter_units(
    task: EstimationTaskIR, model: ModelIR | None, unit_system: UnitSystem | None
) -> dict[str, str]:
    """Repeat declaration checks for callers constructing task IR directly."""
    from kinedym.parser.latent import validate_latent_name

    system = unit_system or default_unit_system()
    occupied = (
        set()
        if model is None
        else {
            item.name
            for items in (
                model.parameters,
                model.states,
                model.derived_values,
                model.compartments,
            )
            for item in items
        }
    )
    prior_names = {prior.parameter for prior in task.priors}
    covariates = {covariate.parameter for covariate in task.covariates}
    units: dict[str, str] = {}
    for declaration in task.latent_parameters:
        name = declaration.name
        validate_latent_name(name)
        if name in occupied or name in units:
            raise ValueError(f"latent parameter {name!r} duplicates an existing name")
        if name in covariates:
            raise ValueError(f"latent parameter {name!r} cannot be a model covariate")
        grouped = task.hierarchical_spec is not None and any(
            parameter.parameter == name
            and parameter.levels
            and all(level.conditional for level in parameter.levels)
            for parameter in task.hierarchical_spec.parameters
        )
        if name not in prior_names and not grouped:
            raise ValueError(f"latent parameter {name!r} has no declared prior")
        if not declaration.unit.strip():
            raise ValueError(f"latent parameter {name!r} requires an explicit unit")
        units[name] = system.parse(declaration.unit).canonical
    return units


def _model_parameter_values(
    values: Mapping[str, Any], effects: Sequence[RandomEffectSpec]
) -> dict[str, Any]:
    """Only physical parameters cross the inference-to-model boundary."""
    latent = {effect.parameter for effect in effects if effect.inference_only}
    return {name: value for name, value in values.items() if name not in latent}


def noise_spec_from_task(
    task: EstimationTaskIR,
    model: ModelIR | None = None,
    *,
    proportional: bool = False,
    unit_system: UnitSystem | None = None,
) -> PriorSpec | float | None:
    """Lower a task's optional noise model into an engine noise argument.

    ``None`` (no ``noise`` in the DSL) means estimate sigma with the engine's
    default prior; a fixed ``noise = <value>`` becomes that float constant; a
    ``noise ~ dist(...)`` becomes a PriorSpec overriding the default prior.
    With ``proportional=True`` the ``noise_proportional`` model is lowered
    instead (the proportional scale of a ``combined`` error model).
    """
    context = _prior_expression_context(task, model)
    noise = task.noise_proportional if proportional else task.noise
    if noise is None:
        return None
    error_model = (
        task.error_model.kind if task.error_model is not None else ErrorModelKind.NORMAL
    )
    inheriting_outputs: dict[str, ErrorModelKind] = {}
    if not proportional:
        for source in task.data.sources:
            for mapping in source.observations:
                if (
                    mapping.likelihood is not None
                    and mapping.likelihood.noise is not None
                ):
                    continue
                kind = task.likelihood_for(mapping).error_model.kind
                if kind in DISCRETE_ERROR_KINDS:
                    continue
                if (
                    ErrorModelKind.PROPORTIONAL in {error_model, kind}
                    and family_policy(error_model).relative_noise
                    != family_policy(kind).relative_noise
                ):
                    raise ValueError(
                        f"output {mapping.output!r} requires its own noise declaration "
                        "when switching between proportional and absolute noise"
                    )
                inheriting_outputs[mapping.output] = kind
    target_unit: str | None
    if proportional or family_policy(error_model).relative_noise:
        target_unit = "unitless"
    elif model is not None:
        target_units = tuple(
            _observed_output_unit(model, output) for output in inheriting_outputs
        )
        if len(set(target_units)) > 1:
            raise ValueError(
                "a shared additive noise model requires observed outputs with the "
                "same model unit"
            )
        target_unit = target_units[0] if target_units else None
    else:
        target_unit = None
    if noise.value is not None:
        try:
            value = estimation_prior_parameters(
                "halfnormal",
                (),
                {"sd": noise.value},
                parameter_unit=target_unit,
                context=context,
                unit_system=unit_system,
            )["sd"]
        except ValueError as error:
            msg = (
                "fixed noise must be a positive finite expression compatible with "
                "the observation-noise unit"
            )
            raise ValueError(msg) from error
        return value
    if noise.distribution is not None:
        prior = _prior_spec_from_ir(
            noise.distribution,
            noise.named_arguments,
            noise.arguments,
            parameter_unit=target_unit,
            context=context,
            unit_system=unit_system,
        )
        if prior.support != "positive":
            raise ValueError("observation-noise priors require positive support")
        return prior
    return None


def validate_spine_containment(
    spine: Sequence[str], assignments: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Check a declared coarse->fine spine against real data containment.

    ``assignments`` is one mapping per observation row, binding each level
    name to that row's group label. Returns a list of human-readable error
    messages (empty when the data is strictly nested in the declared order):
    a declared level absent from the data, or a finer group that descends
    from more than one coarser group (a crossing the spine cannot express).
    This is pure and file-IO free so the CSV execution bridge can call it
    once the grouping columns have been read.
    """
    levels = list(spine)
    errors: list[str] = []
    present = {level for row in assignments for level in row}
    for level in levels:
        if level not in present:
            errors.append(f"declared level {level!r} is absent from the data")
    for coarse, fine in pairwise(levels):
        if coarse not in present or fine not in present:
            continue
        parent_of: dict[Any, Any] = {}
        reported: set[Any] = set()
        for row in assignments:
            if coarse not in row or fine not in row:
                continue
            child = row[fine]
            parent = row[coarse]
            if child not in parent_of:
                parent_of[child] = parent
            elif parent_of[child] != parent and child not in reported:
                errors.append(
                    f"level {fine!r} group {child!r} is nested under multiple "
                    f"{coarse!r} groups ({parent_of[child]!r} and {parent!r}); the "
                    f"declared spine {' -> '.join(levels)} is not satisfied"
                )
                reported.add(child)
    return errors


@dataclass(frozen=True, slots=True)
class FactorIR:
    """One grouping factor in the nested hierarchy.

    ``codes`` holds, per group at this factor, the integer index of its
    parent group at the immediately coarser factor (``parent is None`` for
    the coarsest factor, whose single implicit parent is the population).
    ``num_groups`` is the number of distinct groups at this factor. ``labels``
    retains source-data identifiers in code order when available.
    """

    name: str
    num_groups: int
    parent: str | None = None
    parent_of_group: tuple[int, ...] = ()
    labels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RaggedDoseSchedule:
    """A CSR-style, per-individual ragged dose table for one dose-import event.

    Individual ``g``'s rows are ``times[offsets[g]:offsets[g+1]]``/
    ``values[offsets[g]:offsets[g+1]]``, sorted by time within each
    individual. ``offsets`` has length ``num_individuals + 1``. This mirrors
    the CSR shape `target_codegen.py` already builds internally for event
    buffers -- a genuinely variable row count per individual is the point,
    not an edge case (see `docs/developer/jax_hierarchical_schedule_investigation.md`).
    """

    offsets: np.ndarray
    times: np.ndarray
    values: np.ndarray


@dataclass(frozen=True, slots=True)
class HierarchicalDataset:
    """Observations plus a nested set of grouping factors.

    Factors are ordered coarse -> fine (population-adjacent first, the
    individual-level last). ``individual_of_observation`` maps each
    observation row to a group index at the *finest* factor, i.e. the
    entity whose ODE trajectory produced it. All arrays are vmap-friendly:
    the model builder solves one ODE per finest-level group with a
    per-group parameter vector assembled from the sampled effects.
    """

    times: np.ndarray
    observations: np.ndarray
    initial_amount: float
    sigma: float | None
    factors: tuple[FactorIR, ...]
    individual_of_observation: np.ndarray
    time_index_of_observation: np.ndarray
    unique_times: np.ndarray
    observed_output: str = "amount"
    truth: Mapping[str, float] = field(default_factory=dict)
    #: Per-observation trial counts, for a `binomial` error model only.
    trials: np.ndarray | None = None
    #: Per-finest-group fixed parameter overrides (`covariates { }`). Each
    #: value is a length-``num_individuals`` array indexed like
    #: ``individual_of_observation``.
    covariates: Mapping[str, np.ndarray] = field(default_factory=dict)
    observed_outputs: tuple[str, ...] = ()
    output_index_of_observation: np.ndarray = field(
        default_factory=lambda: np.asarray([], dtype=int)
    )
    #: Optional positive multiplicative scales for outputs with different
    #: units or assay precision. Missing outputs use a scale of one.
    noise_scales_by_output: Mapping[str, float] = field(default_factory=dict)
    #: Provenance for ``sigma`` when it seeds the default noise prior.
    sigma_source: str = "provided"
    #: Robust scale estimate for each observed output, when available.
    sigma_by_output: tuple[float, ...] = ()
    #: Resolved likelihood configuration for each observed output.
    likelihood_by_output: Mapping[str, LikelihoodIR] = field(default_factory=dict)
    #: Explicit fixed additive noise values from per-output likelihood blocks.
    fixed_noise_by_output: Mapping[str, float] = field(default_factory=dict)
    #: Explicit fixed proportional noise values from per-output likelihood blocks.
    fixed_noise_proportional_by_output: Mapping[str, float] = field(
        default_factory=dict
    )
    #: Explicit inferred additive noise priors from per-output likelihood blocks.
    noise_prior_by_output: Mapping[str, PriorSpec] = field(default_factory=dict)
    #: Scales referencing an existing model-parameter sampling site.
    sampled_noise_by_output: Mapping[str, SampledNoise] = field(default_factory=dict)
    #: Explicit inferred proportional noise priors from per-output likelihood blocks.
    noise_proportional_prior_by_output: Mapping[str, PriorSpec] = field(
        default_factory=dict
    )
    #: Ragged per-individual dose tables for `at = import(...)` events,
    #: keyed by event name. Empty unless the model declares such an event.
    dose_events: Mapping[str, RaggedDoseSchedule] = field(default_factory=dict)

    def likelihood_for_output(self, output: str, default: LikelihoodIR) -> LikelihoodIR:
        """Resolve an output likelihood, falling back to task defaults."""
        return self.likelihood_by_output.get(output, default)

    def proportional_likelihood_semantics(self, default: ErrorModelKind) -> str | None:
        fallback = LikelihoodIR(ErrorModelIR(kind=default))
        if any(
            self.likelihood_for_output(output, fallback).error_model.kind
            is ErrorModelKind.PROPORTIONAL
            for output in self.observed_outputs or (self.observed_output,)
        ):
            return PROPORTIONAL_LIKELIHOOD_SEMANTICS
        return None

    @property
    def prediction_outputs(self) -> tuple[str, ...]:
        """Observed quantities first, followed by auxiliary noise predictions."""
        return tuple(
            dict.fromkeys(
                (
                    *(self.observed_outputs or (self.observed_output,)),
                    *(
                        noise.parameter
                        for noise in self.sampled_noise_by_output.values()
                        if noise.source == "prediction"
                    ),
                )
            )
        )

    @property
    def finest_factor(self) -> FactorIR:
        return self.factors[-1]

    @property
    def num_individuals(self) -> int:
        return self.finest_factor.num_groups


@dataclass(frozen=True, slots=True)
class HierarchicalParameterPosterior:
    """Posterior summary for one parameter at one hierarchy level.

    ``samples`` is the pooled draw vector. ``chain_samples`` keeps the same
    draws with their ``(chains, draws)`` shape when the sampler exposed it,
    so trace / running-mean diagnostics can be plotted per chain;
    it is ``None`` for backends that only return pooled draws.
    """

    parameter: str
    level: str
    posterior_mean: float
    credible_interval: tuple[float, float]
    samples: np.ndarray
    chain_samples: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class HierarchicalNodePosterior:
    """Natural-value draws for one named group node, in its parameter's units.

    These are reconstructed group values, never standardized offsets or logs,
    regardless of the sampler's coordinate system.
    """

    parameter: str
    factor: str
    group: int
    samples: np.ndarray
    chain_samples: np.ndarray | None = None
    label: str | None = None


@dataclass(frozen=True, slots=True)
class HierarchicalCoordinate:
    """Meaning of one vector sampling site and its natural group outputs.

    ``standard_normal`` is a legacy standardized offset; reconstruction needs
    its parent and spread. ``standardized_offset`` is an explicit conditional
    sampled non-centered: its coordinate is ``(c - location) / scale`` for the
    group's value or, for lognormal, log value ``c``. ``value`` is the group
    value itself. ``log_value`` is the log of its numeric value in
    ``parameter_unit`` (not a logarithm of a unit).
    ``native_slice`` identifies a half-open range in native proposal coordinates.
    NumPyro has named vector sites instead, so its slice is absent.
    """

    parameter: str
    factor: str
    coordinate: Literal["standard_normal", "standardized_offset", "value", "log_value"]
    parameter_unit: str | None
    inference_only: bool
    group_labels: tuple[str | None, ...]
    native_slice: tuple[int, int] | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "parameter": self.parameter,
            "factor": self.factor,
            "coordinate": self.coordinate,
            "parameter_unit": self.parameter_unit,
            "inference_only": self.inference_only,
            "node_sample_scale": "natural",
            "groups": [
                {
                    "index": index,
                    "label": label,
                    "samples": f"nodes/{self.parameter}/{self.factor}/{index}",
                }
                for index, label in enumerate(self.group_labels)
            ],
            **(
                {"native_slice": list(self.native_slice)}
                if self.native_slice is not None
                else {}
            ),
        }


def _hierarchy_coordinates(
    model: ModelIR,
    dataset: HierarchicalDataset,
    effects: Sequence[RandomEffectSpec],
    *,
    centered: bool = False,
    slices: Mapping[str, slice] | None = None,
) -> dict[str, HierarchicalCoordinate]:
    units = {parameter.name: parameter.unit for parameter in model.parameters}
    factors = {factor.name: factor for factor in dataset.factors}
    coordinates = {}
    for effect in effects:
        for level in effect.levels:
            factor = factors[level.factor]
            site = f"{effect.parameter}_eta_{level.factor}"
            kind: Literal[
                "standard_normal", "standardized_offset", "value", "log_value"
            ]
            if level.conditional is not None:
                kind = (
                    "standardized_offset"
                    if level.conditional.coordinate == "noncentered"
                    else "log_value"
                    if level.conditional.positive
                    else "value"
                )
            else:
                kind = "log_value" if centered else "standard_normal"
            coordinates[site] = HierarchicalCoordinate(
                parameter=effect.parameter,
                factor=level.factor,
                coordinate=kind,
                parameter_unit=effect.unit
                if effect.inference_only
                else units.get(effect.parameter),
                inference_only=effect.inference_only,
                group_labels=tuple(
                    factor.labels[index]
                    if len(factor.labels) == factor.num_groups
                    else None
                    for index in range(factor.num_groups)
                ),
                native_slice=(
                    (slices[site].start, slices[site].stop)
                    if slices is not None
                    else None
                ),
            )
    return coordinates


def _coordinate_metadata(
    coordinates: Mapping[str, HierarchicalCoordinate],
) -> dict[str, object]:
    # Omission means unknown/not applicable, preserving older/manual results.
    return (
        {
            "hierarchy_coordinates": {
                site: spec.to_json() for site, spec in coordinates.items()
            }
        }
        if coordinates
        else {}
    )


@dataclass(frozen=True, slots=True)
class EstimationQuality:
    """Interpretation of sampler diagnostics for a completed fit.

    This is intentionally advisory.  A fit can be returned with warnings so
    callers can decide whether the result is appropriate for their use case.
    "failed" is reserved for diagnostics that cannot support interpretation;
    it is not a synonym for a sampler proposal being rejected.
    """

    status: str
    warnings: tuple[str, ...] = ()
    max_r_hat: float | None = None
    min_ess: float | None = None
    min_tail_ess: float | None = None
    max_mcse_mean: float | None = None
    solver_failures: int | None = None
    solver_failure_rate: float | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "status": self.status,
            "warnings": list(self.warnings),
            "max_r_hat": self.max_r_hat,
            "min_ess": self.min_ess,
            "min_tail_ess": self.min_tail_ess,
            "max_mcse_mean": self.max_mcse_mean,
            "solver_failures": self.solver_failures,
            "solver_failure_rate": self.solver_failure_rate,
        }


@dataclass(frozen=True, slots=True)
class InitializationDiagnostics:
    """Cost and optimizer outcome for sampler initialization."""

    method: str
    success: bool
    status: int
    message: str
    objective_evaluations: int
    logdensity_evaluations: int
    model_evaluations: int
    elapsed_seconds: float
    #: "autodiff" when a JAX/jax.grad Jacobian was supplied to the optimizer,
    #: "finite_difference" when SciPy estimated it numerically (the only
    #: option for a SciPy-integration or discrete-error-model task).
    gradient_source: str = "finite_difference"


@dataclass(frozen=True, slots=True)
class HierarchicalEstimateResult:
    """Per-level, per-parameter posteriors from a hierarchical fit.

    ``noise`` carries the observation-noise (sigma) posterior when sigma was
    estimated; it is ``None`` when sigma was fixed to a constant.
    """

    population: tuple[HierarchicalParameterPosterior, ...]
    omega: tuple[HierarchicalParameterPosterior, ...]
    r_hat: Mapping[str, float]
    ess: Mapping[str, float]
    divergences: int | None
    nodes: tuple[HierarchicalNodePosterior, ...] = ()
    noise: HierarchicalParameterPosterior | None = None
    #: The proportional-scale posterior for a `combined` error model.
    noise_proportional: HierarchicalParameterPosterior | None = None
    #: Independent per-output additive noise posteriors.
    noise_by_output: Mapping[str, HierarchicalParameterPosterior] = field(
        default_factory=dict
    )
    #: Independent per-output proportional noise posteriors.
    noise_proportional_by_output: Mapping[str, HierarchicalParameterPosterior] = field(
        default_factory=dict
    )
    sampler: str = "nuts"
    acceptance_rate: tuple[float, ...] | None = None
    warmup_acceptance_rate: tuple[float, ...] | None = None
    demetropolisz_noise_scale: tuple[float, ...] | None = None
    demetropolisz_history_size: tuple[int, ...] | None = None
    acceptance_rate_by_block: tuple[tuple[float, ...], ...] | None = None
    proposal_blocks: tuple[tuple[int, ...], ...] | None = None
    block_target_acceptance: tuple[float, ...] | None = None
    warmup_acceptance_rate_by_block: tuple[tuple[float, ...], ...] | None = None
    retained_attempted_by_block: tuple[tuple[int, ...], ...] | None = None
    retained_accepted_by_block: tuple[tuple[int, ...], ...] | None = None
    retained_support_rejected_by_block: tuple[tuple[int, ...], ...] | None = None
    retained_solver_failed_by_block: tuple[tuple[int, ...], ...] | None = None
    final_block_multiplier: tuple[tuple[float, ...], ...] | None = None
    final_block_covariance: (
        tuple[tuple[tuple[tuple[float, ...], ...], ...], ...] | None
    ) = None
    final_marginal_proposal_sd: tuple[tuple[float, ...], ...] | None = None
    covariance_samples_by_block: tuple[tuple[int, ...], ...] | None = None
    covariance_fallback_by_block: tuple[tuple[str | None, ...], ...] | None = None
    warmup_schedule: tuple[int, int, int] | None = None
    kernel_frozen_before_retained: bool | None = None
    nonfinite_proposals: tuple[int, ...] | None = None
    #: Legacy compatibility field. For coordinate-wise kernels this is the
    #: adapted coordinate scale; for block kernels it is the same value as
    #: ``final_marginal_proposal_sd``. New consumers should use the explicit
    #: block fields above.
    final_proposal_scale: tuple[tuple[float, ...], ...] | None = None
    integration_steps: tuple[int, ...] | None = None
    adapted_step_size: tuple[float, ...] | None = None
    adapted_inverse_mass_matrix: Mapping[tuple[str, ...], np.ndarray] | None = None
    max_tree_depth_saturations: tuple[int, ...] | None = None
    model_evaluations: tuple[int, ...] | None = None
    model_cache_hits: tuple[int, ...] | None = None
    logdensity_evaluations: tuple[int, ...] | None = None
    initialization: InitializationDiagnostics | None = None
    health: SamplerHealth | None = None
    event_occupancy: Mapping[str, int] = field(default_factory=dict)
    event_occupancy_evidence: EventOccupancyEvidence | None = None
    location_shift_stats: Mapping[str, Mapping[str, np.ndarray]] | None = None
    noise_scale_source: str | None = None
    noise_scale_by_output: tuple[float, ...] = ()
    tail_ess: Mapping[str, float] = field(default_factory=dict)
    mcse_mean: Mapping[str, float] = field(default_factory=dict)
    chain_method: str | None = None
    #: Per-draw sampler statistics, each a ``(chains, draws)`` array under an
    #: ArviZ-recognized name. Used by ``kinedym.to_inference_data`` to build the
    #: ``sample_stats`` group. ``None`` for backends that don't expose them.
    sample_stats: Mapping[str, np.ndarray] | None = None
    solver_failures: int | None = None
    solver_failure_rate: float | None = None
    #: Pointwise observation log likelihood under the retained posterior draws.
    #: Each value has shape ``(chains, draws, observations)``.
    log_likelihood: Mapping[str, np.ndarray] | None = None
    #: Backend sampler time. For JAX this includes compilation, warmup,
    #: retained sampling, and transfer of sampler outputs to NumPy.
    sampling_seconds: float | None = None
    target_preparation: Mapping[str, object] | None = None
    proportional_likelihood_semantics: str | None = None
    bulk_ess_per_second: Mapping[str, float] = field(default_factory=dict)
    tail_ess_per_second: Mapping[str, float] = field(default_factory=dict)
    inference: ResolvedInferenceProfile | None = None
    hierarchy_coordinates: Mapping[str, HierarchicalCoordinate] = field(
        default_factory=dict
    )
    seed_streams: Mapping[str, int] = field(default_factory=dict)
    precision_checkpoints: tuple[Mapping[str, object], ...] = ()
    precision_draw_cap: int | None = None
    precision_stop_reason: str | None = None
    joint_diagnostics: JointDiagnosticSummary | None = None

    @property
    def execution_ok(self) -> Literal[True]:
        """Estimation completed and produced this result."""
        return True

    @property
    def inference_qualified(self) -> bool | None:
        return inference_qualified(self.health)

    @property
    def inference_qualification(self) -> InferenceQualification:
        return InferenceQualification.from_flag(self.inference_qualified)

    @property
    def quality(self) -> EstimationQuality:
        """Return the default, deterministic interpretation of diagnostics."""
        return assess_estimation_quality(self)

    @property
    def outcome(self) -> RunOutcome:
        """The single run verdict combining sampler health and the quality screen."""
        quality = self.quality
        return estimation_outcome(
            self.health,
            quality_status=quality.status,
            quality_warnings=quality.warnings,
        )

    def table(self) -> ResultTable:
        """View the posterior summaries while retaining original draw arrays."""
        rows: list[tuple[TableCell, ...]] = []
        for kind, posteriors in (
            ("population", self.population),
            ("omega", self.omega),
            ("noise", tuple(self.noise_by_output.values())),
            ("noise_proportional", tuple(self.noise_proportional_by_output.values())),
        ):
            rows.extend(
                (
                    kind,
                    row.parameter,
                    row.level,
                    None,
                    None,
                    row.posterior_mean,
                    *row.credible_interval,
                    row.samples.size,
                )
                for row in posteriors
            )
        for kind, noise in (
            ("noise", self.noise),
            ("noise_proportional", self.noise_proportional),
        ):
            if noise is not None:
                rows.append(
                    (
                        kind,
                        noise.parameter,
                        noise.level,
                        None,
                        None,
                        noise.posterior_mean,
                        *noise.credible_interval,
                        noise.samples.size,
                    )
                )
        rows.extend(
            (
                "node",
                row.parameter,
                row.factor,
                row.group,
                row.label,
                *_node_summary(row),
                row.samples.size,
            )
            for row in self.nodes
        )
        return result_table(
            (
                "kind",
                "parameter",
                "level",
                "group",
                "label",
                "mean",
                "lower",
                "upper",
                "draws",
            ),
            rows,
        )

    def to_json(self) -> dict[str, object]:
        """Return a stable, JSON-compatible posterior summary artifact."""
        return {
            "schema": ESTIMATION_RESULT_SCHEMA,
            **_proportional_likelihood_metadata(self.proportional_likelihood_semantics),
            **_coordinate_metadata(self.hierarchy_coordinates),
            "sampler": self.sampler,
            "seed_streams": dict(self.seed_streams),
            "chain_method": self.chain_method,
            "inference": None if self.inference is None else self.inference.to_json(),
            "population": [_posterior_to_json(item) for item in self.population],
            "omega": [_posterior_to_json(item) for item in self.omega],
            "nodes": [_node_to_json(item) for item in self.nodes],
            "noise": None if self.noise is None else _posterior_to_json(self.noise),
            "noise_proportional": (
                None
                if self.noise_proportional is None
                else _posterior_to_json(self.noise_proportional)
            ),
            "noise_by_output": {
                name: _posterior_to_json(value)
                for name, value in self.noise_by_output.items()
            },
            "noise_proportional_by_output": {
                name: _posterior_to_json(value)
                for name, value in self.noise_proportional_by_output.items()
            },
            "diagnostics": {
                "r_hat": _finite_diagnostic_map(self.r_hat),
                "ess": _finite_diagnostic_map(self.ess),
                "tail_ess": _finite_diagnostic_map(self.tail_ess),
                "mcse_mean": _finite_diagnostic_map(self.mcse_mean),
                "joint_diagnostics": (
                    None
                    if self.joint_diagnostics is None
                    else self.joint_diagnostics.to_json()
                ),
                "divergences": self.divergences,
                "health": (
                    None
                    if self.health is None
                    else {
                        field.name: _json_value(getattr(self.health, field.name))
                        for field in fields(self.health)
                    }
                ),
                "solver_failures": self.solver_failures,
                "solver_failure_rate": self.solver_failure_rate,
                "event_occupancy": dict(self.event_occupancy),
                **(
                    {
                        "event_occupancy_evidence": (
                            self.event_occupancy_evidence.to_json()
                        )
                    }
                    if self.event_occupancy_evidence is not None
                    else {}
                ),
            },
            "sampler_stats": {
                "precision_checkpoints": list(self.precision_checkpoints),
                **(
                    {
                        "precision_draw_cap": self.precision_draw_cap,
                        "precision_stop_reason": self.precision_stop_reason,
                    }
                    if self.precision_stop_reason is not None
                    else {}
                ),
                "target_preparation": self.target_preparation,
                "location_shifts": {
                    name: {stat: values.tolist() for stat, values in stats.items()}
                    for name, stats in (self.location_shift_stats or {}).items()
                },
                "acceptance_rate": self.acceptance_rate,
                "warmup_acceptance_rate": self.warmup_acceptance_rate,
                "demetropolisz_noise_scale": self.demetropolisz_noise_scale,
                "demetropolisz_history_size": self.demetropolisz_history_size,
                "acceptance_rate_by_block": self.acceptance_rate_by_block,
                "proposal_blocks": self.proposal_blocks,
                "block_target_acceptance": self.block_target_acceptance,
                "warmup_acceptance_rate_by_block": (
                    self.warmup_acceptance_rate_by_block
                ),
                "retained_attempted_by_block": self.retained_attempted_by_block,
                "retained_accepted_by_block": self.retained_accepted_by_block,
                "retained_support_rejected_by_block": (
                    self.retained_support_rejected_by_block
                ),
                "retained_solver_failed_by_block": (
                    self.retained_solver_failed_by_block
                ),
                "final_block_multiplier": self.final_block_multiplier,
                "final_block_covariance": self.final_block_covariance,
                "final_marginal_proposal_sd": self.final_marginal_proposal_sd,
                "covariance_samples_by_block": self.covariance_samples_by_block,
                "covariance_fallback_by_block": self.covariance_fallback_by_block,
                "warmup_schedule": self.warmup_schedule,
                "kernel_frozen_before_retained": self.kernel_frozen_before_retained,
                "nonfinite_proposals": self.nonfinite_proposals,
                "integration_steps": self.integration_steps,
                "model_evaluations": self.model_evaluations,
                "model_cache_hits": self.model_cache_hits,
                "logdensity_evaluations": self.logdensity_evaluations,
                "final_proposal_scale": self.final_proposal_scale,
                "adapted_step_size": self.adapted_step_size,
                "max_tree_depth_saturations": self.max_tree_depth_saturations,
                "initialization": (
                    None
                    if self.initialization is None
                    else {
                        field.name: _json_value(
                            getattr(self.initialization, field.name)
                        )
                        for field in fields(self.initialization)
                    }
                ),
                "stored_sample_stats": sorted(self.sample_stats or ()),
                "stored_log_likelihood": {
                    name: list(np.asarray(values).shape)
                    for name, values in (self.log_likelihood or {}).items()
                },
            },
            "timing": {
                "sampling_seconds": self.sampling_seconds,
                "bulk_ess_per_second": dict(self.bulk_ess_per_second),
                "tail_ess_per_second": dict(self.tail_ess_per_second),
            },
            "noise_scale": {
                "source": self.noise_scale_source,
                "by_output": self.noise_scale_by_output,
            },
            "quality": self.quality.to_json(),
        }

    def write_samples(self, path: str | Path) -> Path:
        """Write posterior draws as a versioned, portable NumPy archive."""
        arrays: dict[str, np.ndarray] = {}
        for name, stats in (self.location_shift_stats or {}).items():
            for stat, values in stats.items():
                arrays[f"sampler_stats/random_walk/location_shifts/{name}/{stat}"] = (
                    values
                )
        for prefix, posteriors in (
            ("population", self.population),
            ("omega", self.omega),
        ):
            for posterior in posteriors:
                arrays[f"{prefix}/{posterior.parameter}/{posterior.level}"] = (
                    np.asarray(
                        posterior.chain_samples
                        if posterior.chain_samples is not None
                        else posterior.samples
                    )
                )
        for label, noise_posterior in (
            ("noise", self.noise),
            ("noise_proportional", self.noise_proportional),
        ):
            if noise_posterior is not None:
                arrays[label] = np.asarray(
                    noise_posterior.chain_samples
                    if noise_posterior.chain_samples is not None
                    else noise_posterior.samples
                )
        for output, posterior in self.noise_by_output.items():
            arrays[f"noise_by_output/{output}"] = np.asarray(
                posterior.chain_samples
                if posterior.chain_samples is not None
                else posterior.samples
            )
        for output, posterior in self.noise_proportional_by_output.items():
            arrays[f"noise_proportional_by_output/{output}"] = np.asarray(
                posterior.chain_samples
                if posterior.chain_samples is not None
                else posterior.samples
            )
        for node_posterior in self.nodes:
            arrays[
                f"nodes/{node_posterior.parameter}/{node_posterior.factor}/"
                f"{node_posterior.group}"
            ] = np.asarray(
                node_posterior.chain_samples
                if node_posterior.chain_samples is not None
                else node_posterior.samples
            )
        arrays.update(
            {
                f"sample_stats/{name}": np.asarray(values)
                for name, values in (self.sample_stats or {}).items()
            }
        )
        if self.proposal_blocks is not None:
            max_block_size = max(map(len, self.proposal_blocks), default=0)
            block_coordinates = np.full(
                (len(self.proposal_blocks), max_block_size), -1, dtype=np.int64
            )
            for block_index, coordinates in enumerate(self.proposal_blocks):
                block_coordinates[block_index, : len(coordinates)] = coordinates
            arrays["sampler_stats/random_walk/proposal_block_coordinates"] = (
                block_coordinates
            )
            arrays["sampler_stats/random_walk/proposal_block_sizes"] = np.asarray(
                [len(coordinates) for coordinates in self.proposal_blocks],
                dtype=np.int64,
            )
        if self.covariance_fallback_by_block is not None:
            arrays["sampler_stats/random_walk/covariance_fallback_by_block"] = (
                np.asarray(
                    [
                        [fallback or "" for fallback in chain]
                        for chain in self.covariance_fallback_by_block
                    ]
                )
            )
        random_walk_arrays = {
            "sampler_stats/random_walk/block_target_acceptance": (
                self.block_target_acceptance
            ),
            "sampler_stats/random_walk/warmup_acceptance_rate_by_block": (
                self.warmup_acceptance_rate_by_block
            ),
            "sampler_stats/random_walk/retained_attempted_by_block": (
                self.retained_attempted_by_block
            ),
            "sampler_stats/random_walk/retained_accepted_by_block": (
                self.retained_accepted_by_block
            ),
            "sampler_stats/random_walk/retained_support_rejected_by_block": (
                self.retained_support_rejected_by_block
            ),
            "sampler_stats/random_walk/retained_solver_failed_by_block": (
                self.retained_solver_failed_by_block
            ),
            "sampler_stats/random_walk/final_block_multiplier": (
                self.final_block_multiplier
            ),
            "sampler_stats/random_walk/final_block_covariance": (
                self.final_block_covariance
            ),
            "sampler_stats/random_walk/final_marginal_proposal_sd": (
                self.final_marginal_proposal_sd
            ),
            "sampler_stats/random_walk/covariance_samples_by_block": (
                self.covariance_samples_by_block
            ),
            "sampler_stats/random_walk/warmup_schedule": self.warmup_schedule,
            "sampler_stats/random_walk/kernel_frozen_before_retained": (
                self.kernel_frozen_before_retained
            ),
        }
        arrays.update(
            {
                name: np.asarray(values)
                for name, values in random_walk_arrays.items()
                if values is not None
            }
        )
        for name, demetropolisz_values in (
            ("noise_scale", self.demetropolisz_noise_scale),
            ("history_size", self.demetropolisz_history_size),
            ("warmup_acceptance_rate", self.warmup_acceptance_rate),
        ):
            if demetropolisz_values is not None:
                arrays[f"sampler_stats/demetropolisz/{name}"] = np.asarray(
                    demetropolisz_values
                )
        arrays.update(
            {
                f"log_likelihood/{name}": np.asarray(values)
                for name, values in (self.log_likelihood or {}).items()
            }
        )
        arrays.update(
            {
                "adaptation/inverse_mass_matrix/" + "|".join(names): np.asarray(values)
                for names, values in (self.adapted_inverse_mass_matrix or {}).items()
            }
        )
        metadata = {
            "schema": ESTIMATION_SAMPLES_SCHEMA,
            **_coordinate_metadata(self.hierarchy_coordinates),
            "arrays": {
                name: {"shape": list(values.shape), "dtype": str(values.dtype)}
                for name, values in sorted(arrays.items())
            },
        }
        arrays[_ESTIMATION_SAMPLES_METADATA_KEY] = np.asarray(
            json.dumps(metadata, sort_keys=True, separators=(",", ":"))
        )
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # numpy's stub for the **kwds overload of savez_compressed
        # misresolves against a dict of dynamic (non-identifier) array
        # names; the runtime signature is `savez_compressed(file, **kwds)`.
        np.savez_compressed(destination, **arrays)  # type: ignore[arg-type]
        return destination

    def population_mean(self, parameter: str) -> float:
        for posterior in self.population:
            if posterior.parameter == parameter:
                return posterior.posterior_mean
        msg = f"no population posterior for parameter {parameter!r}"
        raise KeyError(msg)

    def omega_mean(self, parameter: str, level: str) -> float:
        for posterior in self.omega:
            if posterior.parameter == parameter and posterior.level == level:
                return posterior.posterior_mean
        msg = f"no omega posterior for parameter {parameter!r} at level {level!r}"
        raise KeyError(msg)

    def node(
        self, parameter: str, factor: str, group: int
    ) -> HierarchicalNodePosterior:
        """Return posterior draws for one factor node."""
        for posterior in self.nodes:
            if (
                posterior.parameter == parameter
                and posterior.factor == factor
                and posterior.group == group
            ):
                return posterior
        msg = f"no node posterior for {parameter!r} at {factor!r} group {group!r}"
        raise KeyError(msg)


class _FoldedScipyDistribution:
    """Small frozen-distribution adapter for ``abs(StudentT)``.

    SciPy has no folded Student-t distribution, while NumPyro does.  Keeping
    this adapter beside the inference mapping gives plotting and native log
    densities the same normalized distribution as NumPyro.
    """

    def __init__(self, base: Any) -> None:
        self._base = base

    def pdf(self, value: Any) -> Any:
        values = np.asarray(value)
        density = self._base.pdf(values) + self._base.pdf(-values)
        return np.where(values >= 0.0, density, 0.0)

    def logpdf(self, value: Any) -> Any:
        values = np.asarray(value)
        density = np.logaddexp(self._base.logpdf(values), self._base.logpdf(-values))
        return np.where(values >= 0.0, density, -np.inf)

    def cdf(self, value: Any) -> Any:
        values = np.asarray(value)
        probability = self._base.cdf(values) - self._base.cdf(-values)
        return np.where(values >= 0.0, probability, 0.0)

    def ppf(self, probability: Any) -> Any:
        from scipy import optimize

        probabilities = np.asarray(probability, dtype=float)

        def scalar_ppf(quantile: float) -> float:
            if quantile < 0.0 or quantile > 1.0:
                return np.nan
            if quantile == 0.0:
                return 0.0
            if quantile == 1.0:
                return np.inf
            upper = max(float(abs(self._base.ppf(0.999))), 1.0)
            while float(self.cdf(upper)) < quantile:
                upper *= 2.0
            return float(
                optimize.brentq(
                    lambda candidate: float(self.cdf(candidate)) - quantile,
                    0.0,
                    upper,
                )
            )

        result = np.vectorize(scalar_ppf, otypes=[float])(probabilities)
        return float(result) if result.ndim == 0 else result


#: Bounded, not per-fit: unique prior definitions are small in number (one
#: per declared prior site) and shared across processes/fits in a long-lived
#: interpreter, so a single process-wide cache is simpler than plumbing a
#: per-fit one through every caller and still bounds memory (plan task A04).
_PRIOR_DISTRIBUTION_CACHE_SIZE = 4096


def _prior_cache_key(
    spec: PriorSpec,
) -> tuple[str, str | None, tuple[tuple[str, float], ...]]:
    """A value snapshot of everything ``_prior_scipy_distribution`` depends on.

    Built from ``spec.parameters``' current values, not from ``spec``
    identity or a hash of ``spec`` itself: ``PriorSpec`` is a frozen
    dataclass, but ``parameters`` is a plain ``Mapping`` -- a caller could
    still hold a reference and mutate its contents in place, and frozen-ness
    of the dataclass says nothing about that mapping's own mutability. Each
    call recomputes this snapshot from the mapping's current values, so a
    mutated mapping is treated as a (possibly new) prior, never served a
    stale cached distribution keyed by identity.
    """
    return (
        spec.distribution,
        spec.support,
        tuple(sorted((name, float(value)) for name, value in spec.parameters.items())),
    )


@lru_cache(maxsize=_PRIOR_DISTRIBUTION_CACHE_SIZE)
def _prepared_prior_distribution(
    key: tuple[str, str | None, tuple[tuple[str, float], ...]],
) -> Any:
    """Construct the frozen SciPy distribution for one canonical prior snapshot.

    Never called with a continuous evaluation point (only the prior's own
    defining family/support/parameters), so this caches prepared
    distribution *objects*, not arbitrary evaluated parameter points.
    `lru_cache` only calls this body on an actual miss, so
    `record_prior_distribution_construction` here -- as opposed to
    `record_prior_construction_call` in `_prior_scipy_distribution`, which
    fires on every call regardless of hit/miss -- is exactly the "actual
    distribution constructions" count.
    """
    record_prior_distribution_construction()
    from scipy import stats

    distribution, support, parameter_items = key
    parameters = estimation_prior_parameters(distribution, (), dict(parameter_items))
    family = distribution
    if support == "real":
        if family == "normal":
            return stats.norm(loc=parameters["mean"], scale=parameters["sd"])
        if family == "student_t":
            return stats.t(
                parameters["df"],
                loc=parameters.get("loc", 0.0),
                scale=parameters.get("scale", 1.0),
            )
        if family not in BOUNDED_PRIOR_FAMILIES:
            raise ValueError(f"unsupported real prior distribution {distribution!r}")
    match family:
        case "halfnormal":
            return stats.halfnorm(scale=parameters["sd"])
        case "halfcauchy":
            return stats.halfcauchy(scale=parameters["scale"])
        case "exponential":
            return stats.expon(scale=1.0 / parameters["rate"])
        case "beta":
            return stats.beta(parameters["alpha"], parameters["beta"])
        case "gamma":
            return stats.gamma(parameters["shape"], scale=1.0 / parameters["rate"])
        case "invgamma":
            return stats.invgamma(parameters["shape"], scale=parameters["scale"])
        case "lognormal":
            with np.errstate(over="ignore", under="ignore"):
                scale = float(np.exp(parameters["meanlog"]))
            return stats.lognorm(s=parameters["sdlog"], scale=scale)
        case "trunclognormal":
            from kinedym._truncated_lognormal import ScipyTruncatedLogNormal

            return ScipyTruncatedLogNormal(parameters)
        case "uniform":
            return stats.uniform(
                loc=parameters["lower"],
                scale=parameters["upper"] - parameters["lower"],
            )
        case "loguniform" | "mcsim_loguniform":
            from kinedym._loguniform import ScipyLogUniform

            return ScipyLogUniform(
                parameters["lower"], parameters["upper"], family == "mcsim_loguniform"
            )
        case "truncnormal":
            mean = parameters["mean"]
            sd = parameters["sd"]
            lower = parameters.get("lower", 0.0)
            upper = parameters.get("upper", np.inf)
            return stats.truncnorm(
                (lower - mean) / sd,
                (upper - mean) / sd,
                loc=mean,
                scale=sd,
            )
        case "folded_student_t":
            return _FoldedScipyDistribution(
                stats.t(
                    parameters["df"],
                    loc=parameters.get("loc", 0.0),
                    scale=parameters.get("scale", 1.0),
                )
            )
    raise ValueError(f"unsupported positive prior {distribution!r}")


def _prior_scipy_distribution(spec: PriorSpec) -> Any:
    """Return the SciPy distribution matching ``_prior_distribution``.

    Backed by ``_prepared_prior_distribution``'s bounded cache: repeated
    calls with an equal-valued spec reuse the same prepared object rather
    than reconstructing it (``_prepared_prior_distribution.cache_info()``
    reports hits/misses); this call itself is still counted every time via
    ``record_prior_construction_call`` so existing "how often is a prior
    evaluated" evidence is unaffected by caching.
    """
    record_prior_construction_call()
    return _prepared_prior_distribution(_prior_cache_key(spec))


def _positive_prior_scipy_distribution(spec: PriorSpec) -> Any:
    """Return the SciPy distribution for a positive inference site."""
    if spec.support != "positive":
        raise ValueError("this inference site requires positive prior support")
    return _prior_scipy_distribution(spec)


def _output_noise_site(
    prefix: str, index: int, output: str, fitted_sites: set[str]
) -> str:
    safe = "".join(char if char.isalnum() else "_" for char in output)
    name = f"{prefix}_{index}_{safe}"
    # Preserve the usual name and distinguish it from a generated fitted site.
    return f"{prefix}[{index}].{safe}" if name in fitted_sites else name


def _ancestor_maps(dataset: HierarchicalDataset) -> dict[str, np.ndarray]:
    """For each factor, map every finest-level group to its ancestor group.

    Walking parent pointers from the finest factor upward yields, for a
    coarser factor, the index of the group each individual descends from --
    so an offset vector sampled at that factor can be gathered per
    individual with a single fancy-index.
    """
    factors = dataset.factors
    finest = dataset.finest_factor
    index_of_factor = {factor.name: i for i, factor in enumerate(factors)}
    maps: dict[str, np.ndarray] = {}
    for factor in factors:
        if factor.name == finest.name:
            maps[factor.name] = np.arange(finest.num_groups)
            continue
        target = index_of_factor[factor.name]
        ancestor = np.arange(finest.num_groups)
        current = len(factors) - 1
        while current > target:
            parents = np.asarray(factors[current].parent_of_group)
            ancestor = parents[ancestor]
            current -= 1
        maps[factor.name] = ancestor
    return maps


DEFAULT_ESTIMATION_SEED = 12345


def estimate_hierarchical_parameters(
    model: ModelIR,
    dataset: HierarchicalDataset,
    effects: Sequence[RandomEffectSpec],
    *,
    draws: int | None = None,
    tune: int | None = None,
    chains: int | None = None,
    workers: int = 1,
    initial_positions: np.ndarray | None = None,
    seed: int = DEFAULT_ESTIMATION_SEED,
    target_accept_prob: float | None = None,
    max_tree_depth: int | None = None,
    dense_mass: bool | None = None,
    auto_mass: bool = False,
    joint_adaptation: bool = False,
    sampler_kind: str | None = None,
    trajectory_length: float | None = None,
    num_steps: int | None = None,
    min_steps: int | None = None,
    max_steps: int | None = None,
    step_size: float | None = None,
    proposal_scale: float | None = None,
    adaptation_rate: float | None = None,
    adapt_covariance: bool | None = None,
    initialize_from_map: bool | None = None,
    chain_method: str | None = None,
    profile: str = "smoke",
    r_hat_threshold: float | None = None,
    ess_threshold: float | None = None,
    mcse_sd_ratio_threshold: float | None = None,
    noise: PriorSpec | float | None = None,
    error_model: ErrorModelKind = ErrorModelKind.NORMAL,
    noise_proportional: PriorSpec | float | None = None,
    solver_options: Any = None,
    coordinated_location_shifts: bool = False,
    coordinated_scale_shifts: bool = False,
    centered_effects: bool = False,
    use_prepared_rhs: bool = False,
    use_prepared_target: bool = True,
    optimize_target: bool = True,
    compile_target: bool = False,
    native_model: Any | None = None,
    max_draws: int | None = None,
    convergence_rhat_max: float | None = None,
    convergence_ess_min: float | None = None,
    convergence_tail_ess_min: float | None = None,
    convergence_mcse_sd_max: float | None = None,
    retain_log_likelihood: bool = True,
    _checkpoint_state: RandomWalkRun | NativeNutsRun | DEMetropolisZRun | None = None,
    _checkpoint_every: int | None = None,
    _checkpoint_callback: Callable[
        [RandomWalkRun | NativeNutsRun | DEMetropolisZRun], None
    ]
    | None = None,
) -> HierarchicalEstimateResult:
    """Fit a nested hierarchical model and return per-level posteriors.

    Population typical values (mu, reported on the natural parameter scale)
    and estimated between-group spreads (omega) are recovered for every
    random-effect parameter. NumPyro NUTS/HMC, native Mici NUTS/HMC for the
    bounded LSODA gradient target, and native component-wise random walk
    support this hierarchy; BlackJAX remains a low-level adapter.

    Observation noise (sigma) is estimated by default (``noise=None`` -> a
    HalfNormal using the dataset's named robust scale policy) and its posterior
    is surfaced on the result. Passing a ``PriorSpec`` overrides that prior;
    passing a float fixes sigma to that constant (no sigma posterior).

    ``coordinated_location_shifts`` is an experimental native-only option for
    positive additive log hierarchies without cross-parameter dependencies.
    It adds fixed-scale joint population/local shifts to the ordinary kernel;
    it does not change the statistical model or enable retained adaptation.

    ``coordinated_scale_shifts`` adds fixed-width proposals on the log spread
    at each level of the same noncentered hierarchy. Rescaling the matching
    standardized effects preserves the physical effects, and acceptance
    includes the proposal map's Jacobian. Enabling both options also shifts
    the locations of intermediate groups while preserving their children's
    physical effects.

    ``centered_effects`` is a second, independent experimental native-only
    option with the same support scope. Unlike ``coordinated_location_shifts``,
    it *does* change the sampled coordinates: each level's group values are
    sampled directly (prior ``Normal(parent, omega)``) instead of as
    standard-normal offsets scaled by omega -- addressing the non-centered
    funnel that appears when per-group data is informative relative to the
    variance prior, rather than the conditional dependence between
    population and local coordinates ``coordinated_location_shifts``
    targets. The two cannot be combined: the location shift's compensation
    (``eta -= delta / omega``) is only a likelihood-preserving move for
    non-centered eta.

    Centered effects may omit intermediate factors or stop above the finest
    factor. MAP initialization, when requested, optimizes the non-centered
    objective and transforms dispersed starts to centered coordinates. This
    avoids the centered density's potentially unbounded variance-collapse
    mode; it does not alter the density used for retained sampling. Compatible
    JAX solvers retain autodiff initialization on that non-centered objective.

    ``use_prepared_rhs`` is a third, independent, native-only experimental
    option (plan task A07): each group prediction compiles and solves an
    A06 static RHS instead of interpreting the model, for ODE (non-algebraic)
    models the A05 layout supports. It changes nothing about which density is
    sampled -- only how each prediction is computed -- so it composes freely
    with ``coordinated_location_shifts`` and ``centered_effects``.

    ``use_prepared_target`` defaults to True for random walk: fixed observation,
    parameter and event inputs are snapshotted per fit. False selects the original
    unprepared route for controlled numerical and performance comparisons.

    ``compile_target=True`` opts into the generated whole-target native ODE path.
    Supported continuous priors/likelihoods and explicit normal/lognormal
    hierarchies use one call per candidate and worker-owned group contexts.
    Unsupported targets select the prepared path before sampling and report
    the reason in ``target_preparation``; build/runtime faults propagate.

    The NUTS controls are exposed because a PBPK ODE posterior is typically
    stiff (tight observation noise relative to signal), which makes the
    sampler build deep, expensive trees. Lowering ``max_tree_depth`` caps
    that cost -- trading some exploration for a tractable runtime -- while
    ``dense_mass`` lets warmup learn correlations between the population
    value and its omegas, and ``target_accept_prob`` trades step size for
    fewer divergences.

    ``joint_adaptation=True`` experimentally shares one Mici step-size and
    metric adaptation across native NUTS chains. The default keeps separate
    per-chain adaptation. Both modes freeze adaptation before retained draws.

    ``workers`` bounds concurrent spawned chain processes for native NUTS and
    random walk. The default of one keeps serial execution. With joint NUTS
    adaptation, warmup chains advance in parallel when ``workers > 1`` and
    combine their adapters at each stage boundary. Retained chains then run
    in separate processes. Both native samplers support
    ``max_draws`` rounds with parent-side precision checkpoints.

    ``auto_mass=True`` runs a discarded diagonal-mass pilot before native
    NUTS warmup, then selects diagonal or dense mass from pilot correlations
    and complete-tree frequency. It keeps joint adaptation user-controlled.

    ``max_draws`` opts into adaptive stopping: instead of always sampling
    exactly ``draws`` retained draws, the sampler runs in rounds of ``draws``
    retained draws each (warmup happens once, in the first round only;
    later rounds continue with the frozen, already-adapted kernel -- no
    wasted re-warmup), checking rank-normalized split R-hat, bulk/tail ESS,
    and MCSE/SD after every round on the *accumulated* history so far.
    Sampling stops as soon as every coordinate clears all four thresholds,
    or once total retained draws would exceed ``max_draws``, whichever
    comes first -- so ``draws`` becomes the round size and ``max_draws`` the
    cap, rather than a single fixed budget. The returned result's diagnostics
    and posteriors always reflect the full accumulated history, not just the
    last round, so it is indistinguishable in shape from an ordinary
    fixed-budget fit. The four ``convergence_*`` thresholds default to the
    same rank/split R-hat<=1.01, bulk/tail ESS>=400, MCSE/SD<=0.05 criteria
    already used for P5-style posterior qualification elsewhere in this
    project (``native_posterior_diagnostics.PROTOCOL``) -- a stricter bar
    than ``assess_estimation_quality``'s own defaults, which classify an
    *already-decided-to-stop* result rather than decide when to stop.
    Leaving ``max_draws`` unset (the default) is a complete no-op: behavior,
    including which code path runs, is unchanged from a plain fixed-``draws``
    fit. Native random-walk and native Mici NUTS/HMC currently support this;
    combining it with ``coordinated_location_shifts=True`` raises
    ``ValueError``. The native random-walk sampler may extend one round by one
    draw to avoid a final one-draw round, which its kernel cannot run.

    Random walk and DEMetropolisZ use native LSODA by default for continuous
    ODEs. Pass ``ScipySolverOptions`` to select SciPy, or supply an open
    ``native_model`` to reuse a model the caller already compiled.

    ``retain_log_likelihood=False`` omits the dense chain-by-draw-by-observation
    pointwise array. Use this when posterior diagnostics and parameter draws
    suffice, especially for large datasets; pointwise model-comparison
    statistics then cannot be computed from the returned result.
    """
    inference = resolve_inference_profile(
        profile,
        draws=draws,
        tune=tune,
        chains=chains,
        r_hat_threshold=r_hat_threshold,
        ess_threshold=ess_threshold,
        mcse_sd_ratio_threshold=mcse_sd_ratio_threshold,
        convergence_rhat_max=convergence_rhat_max,
        convergence_ess_min=convergence_ess_min,
        convergence_tail_ess_min=convergence_tail_ess_min,
        convergence_mcse_sd_max=convergence_mcse_sd_max,
    )
    convergence_rhat_max = inference.r_hat_threshold
    convergence_ess_min = inference.ess_threshold
    convergence_tail_ess_min = inference.tail_ess_threshold
    convergence_mcse_sd_max = inference.mcse_sd_ratio_threshold
    draws = inference.draws
    tune = inference.tune
    chains = inference.chains
    if _checkpoint_every is not None and (
        _checkpoint_every < 2 or _checkpoint_callback is None
    ):
        raise ValueError("checkpointing requires a callback and at least two draws")
    if (
        isinstance(workers, bool)
        or not isinstance(workers, int)
        or workers < 1
        or workers > chains
    ):
        raise ValueError("workers must be an integer between 1 and chains")
    if any(
        level.conditional is not None and level.conditional.conditioned is not None
        for effect in effects
        for level in effect.levels
    ) and sampler_kind not in {None, "random_walk"}:
        raise ValueError("conditioned distributions require the random_walk sampler")
    observed_outputs = dataset.observed_outputs or (dataset.observed_output,)
    if dataset.sampled_noise_by_output and sampler_kind not in {None, "random_walk"}:
        raise ValueError(
            "parameter-bound observation noise requires the random_walk sampler"
        )
    for output in observed_outputs:
        _validate_observed_output(model, output)
    _validate_observations(dataset, error_model)
    for value in (noise, noise_proportional):
        if isinstance(value, (float, int)) and (not np.isfinite(value) or value <= 0):
            raise ValueError("fixed observation noise must be finite and positive")
    if initial_positions is not None and sampler_kind not in {
        "nuts",
        "hmc",
        "random_hmc",
        "demetropolisz",
    }:
        raise ValueError(
            "initial_positions requires native NUTS, HMC, or DEMetropolisZ"
        )
    from kinedym.backends.native_ode import (
        NativeValueSolverOptions,
        build_native_value_model,
    )
    from kinedym.backends.scipy import DEFAULT_SCIPY_SOLVER_OPTIONS
    from kinedym.native_nuts import NativeNutsSolverOptions

    selected_sampler = sampler_kind or "random_walk"
    if selected_sampler in {"nuts", "hmc", "random_hmc"}:
        from kinedym.demetropolisz import DEMetropolisZRun

        if isinstance(_checkpoint_state, DEMetropolisZRun):
            raise ValueError(
                "native Hamiltonian checkpoint has the wrong sampler state"
            )
        if auto_mass and dense_mass is not None:
            raise ValueError("auto_mass cannot be combined with dense_mass")
        if selected_sampler in {"hmc", "random_hmc"} and (
            auto_mass or joint_adaptation
        ):
            raise ValueError("auto_mass and joint_adaptation apply only to native NUTS")
        if selected_sampler in {"hmc", "random_hmc"} and max_tree_depth is not None:
            raise ValueError("max_tree_depth applies only to NUTS")
        if selected_sampler == "hmc":
            from kinedym.native_chain_kernels import NativeHmcKernel

            NativeHmcKernel(
                num_steps,
                trajectory_length,
                1.0 if step_size is None else step_size,
            )
        if selected_sampler == "random_hmc" and (min_steps is None) != (
            max_steps is None
        ):
            raise ValueError("random_hmc accepts min_steps and max_steps together")
        if (
            selected_sampler == "random_hmc"
            and min_steps is not None
            and max_steps is not None
            and (min_steps < 1 or max_steps <= min_steps)
        ):
            raise ValueError(
                "random HMC step bounds must satisfy 1 <= min_steps < max_steps"
            )
        incompatible = {
            name
            for name, value in (
                ("proposal_scale", proposal_scale),
                ("adaptation_rate", adaptation_rate),
                ("adapt_covariance", adapt_covariance),
                ("initialize_from_map", initialize_from_map),
                ("native_model", native_model),
                (
                    "trajectory_length",
                    trajectory_length if selected_sampler != "hmc" else None,
                ),
                ("num_steps", num_steps if selected_sampler != "hmc" else None),
                (
                    "min_steps",
                    min_steps if selected_sampler != "random_hmc" else None,
                ),
                (
                    "max_steps",
                    max_steps if selected_sampler != "random_hmc" else None,
                ),
                ("step_size", step_size if selected_sampler == "nuts" else None),
            )
            if value is not None
        }
        if incompatible:
            raise ValueError(
                f"native {selected_sampler.upper()} does not accept option(s): "
                + ", ".join(sorted(incompatible))
            )
        if (
            coordinated_location_shifts
            or coordinated_scale_shifts
            or centered_effects
            or use_prepared_rhs
        ):
            raise ValueError(
                "native NUTS/HMC requires the explicit non-centered gradient target"
            )
        if chain_method not in {None, "sequential"}:
            raise ValueError(
                "native NUTS/HMC uses workers for chain concurrency, not chain_method"
            )
        return _estimate_native_hamiltonian(
            model,
            dataset,
            effects,
            solver_options or NativeNutsSolverOptions(),
            sampler_kind=selected_sampler,
            draws=draws,
            tune=tune,
            chains=chains,
            workers=workers,
            initial_positions=initial_positions,
            seed=seed,
            target_accept_prob=(
                (0.9 if selected_sampler == "nuts" else 0.8)
                if target_accept_prob is None
                else target_accept_prob
            ),
            max_tree_depth=(8 if max_tree_depth is None else max_tree_depth)
            if selected_sampler == "nuts"
            else None,
            num_steps=num_steps,
            trajectory_length=trajectory_length,
            min_steps=min_steps,
            max_steps=max_steps,
            step_size=1.0 if step_size is None else step_size,
            dense_mass=False if dense_mass is None else dense_mass,
            auto_mass=auto_mass,
            joint_adaptation=joint_adaptation,
            noise=noise,
            error_model=error_model,
            noise_proportional=noise_proportional,
            inference=inference,
            max_draws=max_draws,
            convergence_rhat_max=convergence_rhat_max,
            convergence_ess_min=convergence_ess_min,
            convergence_tail_ess_min=convergence_tail_ess_min,
            convergence_mcse_sd_max=convergence_mcse_sd_max,
            retain_log_likelihood=retain_log_likelihood,
            checkpoint_state=_checkpoint_state,
            checkpoint_every=_checkpoint_every,
            checkpoint_callback=_checkpoint_callback,
        )
    if selected_sampler not in {"random_walk", "demetropolisz"}:
        raise ValueError(
            "the sampler must be random_walk, demetropolisz, nuts, hmc, or random_hmc"
        )
    if joint_adaptation:
        raise ValueError("joint_adaptation applies only to native NUTS")
    if auto_mass:
        raise ValueError("auto_mass applies only to native NUTS")
    ignored = {
        name
        for name, value in (
            ("max_tree_depth", max_tree_depth),
            ("dense_mass", dense_mass),
            ("trajectory_length", trajectory_length),
            ("num_steps", num_steps),
            ("step_size", step_size),
            ("chain_method", chain_method),
        )
        if value is not None
    }
    if ignored:
        raise ValueError(
            f"{selected_sampler} does not accept gradient sampler option(s): "
            + ", ".join(sorted(ignored))
        )
    if (
        solver_options is None
        and native_model is None
        and not use_prepared_rhs
        and default_forward_integration(model) == "lsoda"
    ):
        solver_options = NativeValueSolverOptions()
    with ExitStack() as resources:
        if (
            isinstance(solver_options, NativeValueSolverOptions)
            and native_model is None
        ):
            model = _estimation_value_model(model, dataset)
            native_model = resources.enter_context(
                build_native_value_model(model, solver_options)
            )
        if selected_sampler == "demetropolisz":
            from kinedym.demetropolisz import DEMetropolisZRun
            from kinedym.demetropolisz_estimation import estimate_demetropolisz

            incompatible = {
                name
                for name, value in (
                    ("proposal_scale", proposal_scale),
                    ("target_accept_prob", target_accept_prob),
                    ("adaptation_rate", adaptation_rate),
                    ("adapt_covariance", adapt_covariance),
                )
                if value is not None
            }
            if incompatible:
                raise ValueError(
                    "demetropolisz does not accept random-walk option(s): "
                    + ", ".join(sorted(incompatible))
                )
            if (
                coordinated_location_shifts
                or coordinated_scale_shifts
                or centered_effects
                or use_prepared_rhs
            ):
                raise ValueError(
                    "demetropolisz does not accept random-walk experimental moves"
                )
            if _checkpoint_state is not None and not isinstance(
                _checkpoint_state, DEMetropolisZRun
            ):
                raise ValueError(
                    "DEMetropolisZ task checkpoint has the wrong sampler state"
                )
            demetropolisz_result = estimate_demetropolisz(
                model,
                dataset,
                effects,
                solver_options or DEFAULT_SCIPY_SOLVER_OPTIONS,
                draws=draws,
                tune=tune,
                chains=chains,
                workers=workers,
                seed=seed,
                noise=noise,
                error_model=error_model,
                noise_proportional=noise_proportional,
                inference=inference,
                initial_positions=initial_positions,
                initialize_from_map=True
                if initialize_from_map is None
                else initialize_from_map,
                use_prepared_target=use_prepared_target,
                optimize_target=optimize_target,
                compile_target=compile_target,
                native_model=native_model,
                max_draws=max_draws,
                convergence_rhat_max=convergence_rhat_max,
                convergence_ess_min=convergence_ess_min,
                convergence_tail_ess_min=convergence_tail_ess_min,
                convergence_mcse_sd_max=convergence_mcse_sd_max,
                retain_log_likelihood=retain_log_likelihood,
                checkpoint_state=_checkpoint_state,
                checkpoint_every=_checkpoint_every,
                checkpoint_callback=_checkpoint_callback,
            )
            if isinstance(demetropolisz_result, DEMetropolisZRun):
                raise RuntimeError("DEMetropolisZ fit returned internal sampler state")
            return demetropolisz_result
        from kinedym.demetropolisz import DEMetropolisZRun

        if isinstance(_checkpoint_state, DEMetropolisZRun):
            raise ValueError("random-walk checkpoint has the wrong sampler state")
        result = _estimate_random_walk(
            model,
            dataset,
            effects,
            solver_options or DEFAULT_SCIPY_SOLVER_OPTIONS,
            draws=draws,
            tune=tune,
            chains=chains,
            workers=workers,
            seed=seed,
            proposal_scale=1.0 if proposal_scale is None else proposal_scale,
            target_accept_prob=(
                0.44 if target_accept_prob is None else target_accept_prob
            ),
            adaptation_rate=1.0 if adaptation_rate is None else adaptation_rate,
            adapt_covariance=True if adapt_covariance is None else adapt_covariance,
            initialize_from_map=(
                True if initialize_from_map is None else initialize_from_map
            ),
            noise=noise,
            error_model=error_model,
            noise_proportional=noise_proportional,
            inference=inference,
            coordinated_location_shifts=coordinated_location_shifts,
            coordinated_scale_shifts=coordinated_scale_shifts,
            centered_effects=centered_effects,
            use_prepared_rhs=use_prepared_rhs,
            use_prepared_target=use_prepared_target,
            optimize_target=optimize_target,
            compile_target=compile_target,
            native_model=native_model,
            max_draws=max_draws,
            convergence_rhat_max=convergence_rhat_max,
            convergence_ess_min=convergence_ess_min,
            convergence_tail_ess_min=convergence_tail_ess_min,
            convergence_mcse_sd_max=convergence_mcse_sd_max,
            retain_log_likelihood=retain_log_likelihood,
            checkpoint_state=_checkpoint_state,
            checkpoint_every=_checkpoint_every,
            checkpoint_callback=_checkpoint_callback,
        )
        if isinstance(result, _RandomWalkChainFitOutput):
            raise RuntimeError("random-walk fit returned an internal chain result")
        return result


def assess_estimation_quality(
    result: HierarchicalEstimateResult,
    *,
    max_r_hat: float = 1.05,
    min_ess: float = 100.0,
    min_tail_ess: float = 100.0,
    max_mcse_relative: float = 0.05,
) -> EstimationQuality:
    """Classify a completed fit using the exploratory quality profile.

    The assessment is deliberately separate from sampling.  It reports
    conditions that warrant review but does not invalidate a result merely
    because a sampler rejected proposals or explored invalid solver regions.
    Its 1.05 R-hat and 100 bulk/tail ESS thresholds are screening values;
    ``SamplerHealth`` uses a separate, stricter qualification decision.
    ``max_mcse_relative`` is applied where a named posterior mean is available.
    Auxiliary coordinates such as centered offsets have no natural-scale
    posterior mean in this summary and are covered by R-hat/ESS instead.
    """
    warnings: list[str] = []
    all_r_hat = tuple(float(value) for value in result.r_hat.values())
    all_ess = tuple(float(value) for value in result.ess.values())
    all_tail_ess = tuple(float(value) for value in result.tail_ess.values())
    all_mcse = tuple(float(value) for value in result.mcse_mean.values())
    if not all_r_hat or not all_ess:
        return EstimationQuality(
            status="failed",
            warnings=("convergence diagnostics are unavailable",),
        )
    if any(
        not np.isfinite(value)
        for value in (*all_r_hat, *all_ess, *all_tail_ess, *all_mcse)
    ):
        return EstimationQuality(
            status="failed",
            warnings=("convergence diagnostics contain non-finite values",),
        )

    observed_max_r_hat = max(all_r_hat)
    observed_min_ess = min(all_ess)
    observed_min_tail_ess = min(all_tail_ess) if all_tail_ess else None
    observed_max_mcse = max(all_mcse) if all_mcse else None
    if observed_max_r_hat > max_r_hat:
        warnings.append(f"max R-hat {observed_max_r_hat:.4g} exceeds {max_r_hat:.4g}")
    if observed_min_ess < min_ess:
        warnings.append(f"minimum ESS {observed_min_ess:.4g} is below {min_ess:.4g}")
    if observed_min_tail_ess is not None and observed_min_tail_ess < min_tail_ess:
        warnings.append(
            f"minimum tail ESS {observed_min_tail_ess:.4g} is below {min_tail_ess:.4g}"
        )

    posterior_means = {
        f"{posterior.parameter}_mu": abs(posterior.posterior_mean)
        for posterior in result.population
    }
    posterior_means.update(
        {
            f"{posterior.parameter}_omega_{posterior.level}": abs(
                posterior.posterior_mean
            )
            for posterior in result.omega
        }
    )
    if result.noise is not None:
        posterior_means["sigma"] = abs(result.noise.posterior_mean)
    if result.noise_proportional is not None:
        posterior_means["sigma_proportional"] = abs(
            result.noise_proportional.posterior_mean
        )
    relative_mcse = [
        mcse / max(posterior_means[name], np.finfo(float).eps)
        for name, mcse in result.mcse_mean.items()
        if name in posterior_means
    ]
    if relative_mcse and max(relative_mcse) > max_mcse_relative:
        warnings.append(
            f"maximum relative MCSE {max(relative_mcse):.4g} exceeds "
            f"{max_mcse_relative:.4g}"
        )
    if result.divergences is not None and result.divergences > 0:
        warnings.append(f"{result.divergences} divergent transitions reported")
    if result.solver_failures:
        rate = result.solver_failure_rate
        # NUTS/HMC count failed individuals at each *retained* draw; the
        # random-walk backend counts failed logdensity *evaluations* across
        # all sweeps, since a proposal that hits a solver failure is simply
        # rejected and never retained. The rate's denominator differs
        # accordingly.
        denominator = (
            "evaluations"
            if result.sampler in {"random_walk", "demetropolisz"}
            else "sampled draws"
        )
        if rate is None:
            warnings.append(f"{result.solver_failures} solver failures reported")
        else:
            warnings.append(
                f"{result.solver_failures} solver failures reported "
                f"({rate:.4%} of {denominator})"
            )

    return EstimationQuality(
        status="warning" if warnings else "ok",
        warnings=tuple(warnings),
        max_r_hat=observed_max_r_hat,
        min_ess=observed_min_ess,
        min_tail_ess=observed_min_tail_ess,
        max_mcse_mean=observed_max_mcse,
        solver_failures=result.solver_failures,
        solver_failure_rate=result.solver_failure_rate,
    )


def _posterior_to_json(posterior: HierarchicalParameterPosterior) -> dict[str, object]:
    return {
        "parameter": posterior.parameter,
        "level": posterior.level,
        "posterior_mean": posterior.posterior_mean,
        "credible_interval": list(posterior.credible_interval),
        "sample_count": int(posterior.samples.size),
    }


def _node_to_json(posterior: HierarchicalNodePosterior) -> dict[str, object]:
    mean, lower, upper = _node_summary(posterior)
    return {
        "parameter": posterior.parameter,
        "factor": posterior.factor,
        "group": posterior.group,
        "label": posterior.label,
        "posterior_mean": mean,
        "credible_interval": [lower, upper],
        "sample_count": int(posterior.samples.size),
    }


def _node_summary(posterior: HierarchicalNodePosterior) -> tuple[float, float, float]:
    samples = np.asarray(posterior.samples)
    return (
        float(np.mean(samples)),
        float(np.quantile(samples, 0.025)),
        float(np.quantile(samples, 0.975)),
    )


def _json_value(value: object) -> object:
    """Convert small diagnostic dataclass fields into JSON-native values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value


def _finite_diagnostic_map(values: Mapping[str, float]) -> dict[str, float | None]:
    """Represent undefined convergence statistics as JSON null values."""
    return {
        name: value if np.isfinite(value) else None for name, value in values.items()
    }


def _summarize(
    parameter: str, level: str, samples: np.ndarray
) -> HierarchicalParameterPosterior:
    array = np.asarray(samples, dtype=float)
    chain_samples = array if array.ndim == 2 else None
    flat = array.reshape(-1)
    return HierarchicalParameterPosterior(
        parameter=parameter,
        level=level,
        posterior_mean=float(np.mean(flat)),
        credible_interval=(
            float(np.quantile(flat, 0.025)),
            float(np.quantile(flat, 0.975)),
        ),
        samples=flat,
        chain_samples=chain_samples,
    )


def _prior_logpdf(value: float, spec: PriorSpec) -> float:
    if not np.isfinite(value) or (spec.support == "positive" and value <= 0):
        return -np.inf
    distribution = _prior_scipy_distribution(spec)
    if spec.distribution != "lognormal":
        return float(distribution.logpdf(value))
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        result = float(distribution.logpdf(value))
    if np.isfinite(result):
        return result
    # SciPy's exp(meanlog) scale can over- or underflow; see INF-01.
    p = spec.parameters
    return float(lognormal_logpdf_log_space(value, p["meanlog"], p["sdlog"]))


def _positive_prior_logpdf(value: float, spec: PriorSpec) -> float:
    if spec.support != "positive":
        raise ValueError("this inference site requires positive prior support")
    return _prior_logpdf(value, spec)


def _prior_initial(spec: PriorSpec) -> float:
    p = spec.parameters
    if spec.support == "real":
        if spec.distribution == "normal":
            return float(p["mean"])
        if spec.distribution == "student_t":
            return float(p.get("loc", 0.0))
        if spec.distribution in BOUNDED_PRIOR_FAMILIES:
            return float(_prior_scipy_distribution(spec).ppf(0.5))
        raise ValueError(f"unsupported real prior {spec.distribution!r}")
    match spec.distribution:
        case "halfnormal":
            value = p["sd"] * np.sqrt(2.0 / np.pi)
        case "halfcauchy":
            value = p["scale"]
        case "exponential":
            value = 1.0 / p["rate"]
        case "beta":
            value = p["alpha"] / (p["alpha"] + p["beta"])
        case "gamma":
            value = p["shape"] / p["rate"]
        case "invgamma":
            return float(p["scale"] / (p["shape"] + 1.0))
        case "lognormal":
            value = float(np.exp(p["meanlog"]))
        case "trunclognormal":
            return float(_prior_scipy_distribution(spec).ppf(0.5))
        case "loguniform" | "mcsim_loguniform":
            return float(_prior_scipy_distribution(spec).ppf(0.5))
        case "uniform":
            value = 0.5 * (p["lower"] + p["upper"])
        case "truncnormal":
            lower = p.get("lower", 0.0)
            upper = p.get("upper", np.inf)
            value = max(p["mean"], lower + 1e-6)
            if np.isfinite(upper):
                value = min(value, upper - 1e-6)
        case "folded_student_t":
            value = max(abs(p["loc"]), p["scale"] * 0.5)
        case _:
            raise ValueError(f"unsupported positive prior {spec.distribution!r}")
    return max(float(value), 1e-9)


def _positive_prior_initial(spec: PriorSpec) -> float:
    if spec.support != "positive":
        raise ValueError("this inference site requires positive prior support")
    return _prior_initial(spec)


def _estimation_value_model(model: ModelIR, dataset: HierarchicalDataset) -> ModelIR:
    from kinedym.ir import NameIR, OutputIR

    # Observations can refer to states or derived values without report declarations.
    return replace(
        model,
        outputs=tuple(
            OutputIR((NameIR(tuple(name.split("."))),), name=name)
            for name in dataset.prediction_outputs
        ),
    )


def _native_predictions(
    model: ModelIR,
    dataset: HierarchicalDataset,
    parameters: Mapping[str, float],
    solver_options: Any,
    numeric_plan: Any = None,
    *,
    signature: Callable[[tuple[str, ...]], None] | None = None,
) -> np.ndarray:
    """`numeric_plan` is an explicit, off-by-default experimental option
    (plan task A07): when given a `NumericPlan` for a model with at least
    one state, compiles an A06 RHS for `parameters` and solves that instead
    of interpreting the model. Ignored for a zero-state (algebraic) model --
    there is no ODE to compile, so the interpreted path already does the
    least possible work there; this only ever changes an ODE solve, never
    the output-extraction loop below, which stays identical either way.
    """
    record_native_predictions_call()
    from kinedym.backends.scipy import (
        ScipySolverOptions,
        eval_expression,
        evaluate_derived,
        parameter_environment,
        solve_model,
    )

    times = tuple(float(value) for value in dataset.unique_times)
    if (
        numeric_plan is not None
        and numeric_plan.state_names
        and isinstance(solver_options, ScipySolverOptions)
    ):
        from kinedym.backends.numeric_rhs import compile_numeric_rhs, solve_compiled_rhs

        compiled = compile_numeric_rhs(model, numeric_plan, parameters)
        scipy_solution = solve_compiled_rhs(
            model, compiled, times, parameters, solver_options=solver_options
        )
        values = scipy_solution.values
        state_names = scipy_solution.state_names
    elif isinstance(solver_options, ScipySolverOptions):
        from kinedym.backends.errors import IntegrationError

        scipy_solution = solve_model(
            model, times, parameters=parameters, solver_options=solver_options
        )
        if len(scipy_solution.times) != len(times):
            raise IntegrationError(
                "terminal root event truncated fitted observations",
                backend="scipy",
                method=solver_options.method,
                interval=(times[0], times[-1]),
                last_finite_state=(
                    scipy_solution.values[-1] if len(scipy_solution.values) else None
                ),
                status="terminal_event",
            )
        values = scipy_solution.values
        state_names = scipy_solution.state_names
    else:
        raise TypeError("unsupported estimation solver options")

    if signature is not None:
        signature(scipy_solution.event_signature)

    observed_outputs = dataset.prediction_outputs
    state_index = {name: index for index, name in enumerate(state_names)}
    rows: list[list[float]] = []
    base_env = parameter_environment(model, parameters)
    for time, state_values in zip(times, values, strict=True):
        env = dict(base_env)
        env["time"] = time
        env.update(dict(zip(state_names, state_values, strict=True)))
        evaluate_derived(model, env)
        rows.append(
            [
                float(state_values[state_index[output]])
                if output in state_index
                else float(eval_expression(NameIR(tuple(output.split("."))), env))
                for output in observed_outputs
            ]
        )
        record_output_extraction(len(observed_outputs))
    return np.asarray(rows, dtype=float)


def _native_likelihood(
    observed: np.ndarray,
    expected: np.ndarray,
    error_model: ErrorModelKind,
    sigma: float,
    sigma_proportional: float,
    trials: np.ndarray | None,
) -> float:
    values = _native_pointwise_log_likelihood(
        observed,
        expected,
        error_model,
        sigma,
        sigma_proportional,
        trials,
    )
    return float(np.sum(values)) if values is not None else -np.inf


def _output_noise_scales(
    dataset: HierarchicalDataset, observed_outputs: Sequence[str]
) -> np.ndarray:
    scales = np.asarray(
        [
            dataset.noise_scales_by_output.get(output, 1.0)
            for output in observed_outputs
        ],
        dtype=float,
    )
    if np.any(~np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("output noise scales must be finite and positive")
    return scales


def _ess_per_second(
    values: Mapping[str, float], elapsed_seconds: float | None
) -> dict[str, float]:
    if elapsed_seconds is None or elapsed_seconds <= 0.0:
        return {}
    return {name: float(value / elapsed_seconds) for name, value in values.items()}


#: Error-model families whose continuous likelihood has a closed-form log
#: density used during MAP initialization. Discrete families
#: (Poisson/binomial/Bernoulli) fall back to finite differences rather than
#: duplicating their likelihoods here for a rarely-optimized case.


@dataclass(frozen=True, slots=True)
class TargetLayout:
    """Immutable parameter layout for one random-walk target.

    Which flat ``position`` coordinates are which site, and which finest-level
    groups each coordinate can invalidate. Built once per fit from ``effects``
    and ``dataset`` alone (no sampler state); shared verbatim by the production
    sampler (``_estimate_random_walk``) and by narrow target-evaluation/replay
    tooling (``evaluate_target``, E02) so both see the identical layout rather
    than two independently maintained copies of it.
    """

    positive_sites: tuple[tuple[str, PriorSpec], ...]
    real_sites: tuple[tuple[str, PriorSpec], ...]
    observation_noise_sites: tuple[tuple[str, PriorSpec], ...]
    noise_site_by_output: Mapping[str, str]
    proportional_noise_site_by_output: Mapping[str, str]
    eta_sites: tuple[tuple[str, int], ...]
    eta_population_site: Mapping[str, str]
    slices: Mapping[str, slice]
    initial: np.ndarray
    ancestor_maps: Mapping[str, np.ndarray]
    finest_groups: int
    factors_by_name: Mapping[str, FactorIR]
    coordinate_invalidations: tuple[frozenset[int], ...]
    fixed_sigma: float | None
    fixed_sigma_prop: float | None
    discrete_error: bool
    error_model: ErrorModelKind
    observed_outputs: tuple[str, ...]
    output_noise_scales: np.ndarray
    output_proportional_noise_scales: np.ndarray
    fixed_noise_by_output: np.ndarray
    fixed_noise_proportional_by_output: np.ndarray
    observation_output_index: np.ndarray
    conditional_plan: ConditionalPlan | None


def _build_target_layout(
    effects: Sequence[RandomEffectSpec],
    dataset: HierarchicalDataset,
    *,
    noise: PriorSpec | float | None,
    noise_proportional: PriorSpec | float | None,
    error_model: ErrorModelKind,
    centered_effects: bool,
) -> TargetLayout:
    observed_outputs = dataset.observed_outputs or (dataset.observed_output,)
    output_noise_scales = _output_noise_scales(dataset, observed_outputs)
    fixed_noise_by_output = np.asarray(
        [
            dataset.fixed_noise_by_output.get(output, np.nan)
            for output in observed_outputs
        ],
        dtype=float,
    )
    fixed_noise_proportional_by_output = np.asarray(
        [
            dataset.fixed_noise_proportional_by_output.get(output, np.nan)
            for output in observed_outputs
        ],
        dtype=float,
    )
    output_error_models = tuple(
        dataset.likelihood_by_output.get(
            output, LikelihoodIR(ErrorModelIR(kind=error_model))
        ).error_model.kind
        for output in observed_outputs
    )
    discrete_error = all(kind in DISCRETE_ERROR_KINDS for kind in output_error_models)
    needs_sigma = any(
        kind not in DISCRETE_ERROR_KINDS
        and not np.isfinite(fixed_noise_by_output[index])
        and output not in dataset.noise_prior_by_output
        and output not in dataset.sampled_noise_by_output
        for index, kind in enumerate(output_error_models)
        for output in (observed_outputs[index],)
    )
    default_scale = max(float(dataset.sigma) if dataset.sigma else 1.0, 1e-6)
    positive_sites: list[tuple[str, PriorSpec]] = []
    real_sites: list[tuple[str, PriorSpec]] = []
    eta_sites: list[tuple[str, int]] = []
    eta_population_site: dict[str, str] = {}
    plan = _conditional_plan(
        effects, {factor.name: factor for factor in dataset.factors}
    )
    if plan is not None and centered_effects:
        raise ValueError(
            "centered_effects Gaussian reparameterization is unavailable "
            "for explicit conditionals"
        )
    for effect in effects:
        if effect.mu_prior is None:
            pass
        elif effect.mu_prior.support == "real":
            real_sites.append((f"{effect.parameter}_mu", effect.mu_prior))
        else:
            positive_sites.append((f"{effect.parameter}_mu", effect.mu_prior))
        for level in effect.levels:
            if level.variability_parameter is None and level.conditional is None:
                positive_sites.append(
                    (f"{effect.parameter}_omega_{level.factor}", level.omega_prior)
                )
            factor = next(
                factor for factor in dataset.factors if factor.name == level.factor
            )
            eta_name = f"{effect.parameter}_eta_{level.factor}"
            conditioned = (
                level.conditional is not None
                and level.conditional.conditioned is not None
            )
            eta_sites.append((eta_name, 0 if conditioned else factor.num_groups))
            if effect.mu_prior is not None:
                eta_population_site[eta_name] = f"{effect.parameter}_mu"
    noise_site_start = len(positive_sites)
    fitted_sites = {name for name, _ in (*positive_sites, *real_sites, *eta_sites)}
    noise_site_by_output: dict[str, str] = {}
    proportional_noise_site_by_output: dict[str, str] = {}
    fixed_sigma = float(noise) if isinstance(noise, int | float) else None
    if not discrete_error and fixed_sigma is None and needs_sigma:
        positive_sites.append(
            (
                "sigma",
                noise
                if isinstance(noise, PriorSpec)
                else PriorSpec("halfnormal", {"sd": default_scale}),
            )
        )
    for index, output in enumerate(observed_outputs):
        if output in dataset.noise_prior_by_output:
            name = _output_noise_site("sigma", index, output, fitted_sites)
            noise_site_by_output[output] = name
            positive_sites.append((name, dataset.noise_prior_by_output[output]))
    fixed_sigma_prop = (
        float(noise_proportional)
        if isinstance(noise_proportional, int | float)
        else None
    )
    needs_sigma_prop = any(
        kind is ErrorModelKind.COMBINED
        and not np.isfinite(fixed_noise_proportional_by_output[index])
        and output not in dataset.noise_proportional_prior_by_output
        for index, kind in enumerate(output_error_models)
        for output in (observed_outputs[index],)
    )
    if (
        ErrorModelKind.COMBINED in output_error_models
        and fixed_sigma_prop is None
        and needs_sigma_prop
    ):
        positive_sites.append(
            (
                "sigma_proportional",
                noise_proportional
                if isinstance(noise_proportional, PriorSpec)
                else PriorSpec("halfnormal", {"sd": 1.0}),
            )
        )
    for index, output in enumerate(observed_outputs):
        if output in dataset.noise_proportional_prior_by_output:
            name = _output_noise_site("sigma_proportional", index, output, fitted_sites)
            proportional_noise_site_by_output[output] = name
            positive_sites.append(
                (name, dataset.noise_proportional_prior_by_output[output])
            )
    observation_noise_sites = tuple(positive_sites[noise_site_start:])
    slices: dict[str, slice] = {}
    initial_values: list[float] = []
    for name, spec in positive_sites:
        if name in slices:
            raise ValueError(f"duplicate inference site name {name!r}")
        start = len(initial_values)
        initial_values.append(float(np.log(_positive_prior_initial(spec))))
        slices[name] = slice(start, start + 1)
    for name, spec in real_sites:
        if name in slices:
            raise ValueError(f"duplicate inference site name {name!r}")
        start = len(initial_values)
        initial_values.append(_prior_initial(spec))
        slices[name] = slice(start, start + 1)
    for name, size in eta_sites:
        if name in slices:
            raise ValueError(f"duplicate inference site name {name!r}")
        start = len(initial_values)
        if plan is not None and name in plan.explicit_sites:
            # The DAG initializer below assigns natural/log group values from
            # each conditional, including roots with no population coordinate.
            initial_values.extend([0.0] * size)
        elif centered_effects:
            # Centered eta *is* the group's own log-value, so the
            # population's own initial value is a far better starting point
            # than 0.0 (which would start every group at value 1.0). Only
            # positive-support effects reach this path (validated above).
            mu_start = slices[eta_population_site[name]].start
            initial_values.extend([initial_values[mu_start]] * size)
        else:
            initial_values.extend([0.0] * size)
        slices[name] = slice(start, start + size)
    initial = np.asarray(initial_values, dtype=float)
    if plan is not None:
        population_initial = {
            effect.parameter: (
                np.exp(initial[slices[f"{effect.parameter}_mu"]][0])
                if effect.mu_prior.support == "positive"
                else initial[slices[f"{effect.parameter}_mu"]][0]
            )
            for effect in effects
            if effect.mu_prior is not None
        }
        offsets: dict[tuple[str, str], np.ndarray] = {}
        _, logp, initial_nodes = plan.evaluate(
            population_initial,
            {
                (p, f): np.exp(initial[slices[f"{p}_omega_{f}"]][0])
                for (p, f), (_, level) in plan.nodes.items()
                if level.conditional is None and level.variability_parameter is None
            },
            {(p, f): initial[slices[f"{p}_eta_{f}"]] for p, f in plan.nodes},
            dataset.finest_factor.name,
            initialize=True,
            coordinates_out=offsets,
        )
        if not np.isfinite(logp):
            raise ValueError(
                "conditional hierarchy has invalid parameters "
                "at initial population values"
            )
        for (p, f), (_, level) in plan.nodes.items():
            if (p, f) in offsets:
                initial[slices[f"{p}_eta_{f}"]] = offsets[p, f]
            elif (
                level.conditional is not None and level.conditional.conditioned is None
            ):
                value = initial_nodes[p, f]
                initial[slices[f"{p}_eta_{f}"]] = (
                    np.log(value) if level.conditional.positive else value
                )
    ancestor_maps = _ancestor_maps(dataset)
    finest_groups = dataset.finest_factor.num_groups
    factors_by_name = {factor.name: factor for factor in dataset.factors}
    observation_output_index = (
        dataset.output_index_of_observation
        if len(dataset.output_index_of_observation)
        else np.zeros(len(dataset.observations), dtype=int)
    )

    all_groups = frozenset(range(finest_groups))
    coordinate_invalidations: list[frozenset[int]] = [
        all_groups for _ in range(len(initial))
    ]
    for name, _ in observation_noise_sites:
        coordinate_invalidations[slices[name].start] = frozenset()
    for effect in effects:
        for level in effect.levels:
            name = f"{effect.parameter}_eta_{level.factor}"
            for group, coordinate in enumerate(
                range(slices[name].start, slices[name].stop)
            ):
                coordinate_invalidations[coordinate] = frozenset(
                    int(value)
                    for value in np.flatnonzero(ancestor_maps[level.factor] == group)
                )

    return TargetLayout(
        conditional_plan=plan,
        positive_sites=tuple(positive_sites),
        real_sites=tuple(real_sites),
        observation_noise_sites=observation_noise_sites,
        noise_site_by_output=noise_site_by_output,
        proportional_noise_site_by_output=proportional_noise_site_by_output,
        eta_sites=tuple(eta_sites),
        eta_population_site=eta_population_site,
        slices=slices,
        initial=initial,
        ancestor_maps=ancestor_maps,
        finest_groups=finest_groups,
        factors_by_name=factors_by_name,
        coordinate_invalidations=tuple(coordinate_invalidations),
        fixed_sigma=fixed_sigma,
        fixed_sigma_prop=fixed_sigma_prop,
        discrete_error=discrete_error,
        error_model=error_model,
        observed_outputs=tuple(observed_outputs),
        output_noise_scales=output_noise_scales,
        output_proportional_noise_scales=(
            np.ones_like(output_noise_scales)
            if dataset.sigma_source == _MIXED_PROPORTIONAL_NOISE_SOURCE
            else output_noise_scales
        ),
        fixed_noise_by_output=fixed_noise_by_output,
        fixed_noise_proportional_by_output=fixed_noise_proportional_by_output,
        observation_output_index=observation_output_index,
    )


@dataclass(frozen=True, slots=True)
class TargetEvaluation:
    """Decomposed single-point evaluation of the native random-walk target.

    ``status`` distinguishes the three ways the sampler's own ``logdensity``
    can end up returning ``-inf``, which its scalar return value alone does
    not: ``"prior_rejected"`` (support violated before any ODE solve was
    attempted -- no exception, no solver-failure counter increment in the
    production code), ``"solver_failed"`` (an ``ArithmeticError`` /
    ``FloatingPointError`` / ``RuntimeError`` during a group solve -- the
    production code's *only* solver-failure counter path), and
    ``"invalid_likelihood"`` (predictions succeeded but the observation model
    rejects them, e.g. a lognormal/binomial support violation -- no exception
    either). ``"ok"`` is the only status with a finite ``log_density``.

    ``log_prior``/``log_jacobian`` cover only the positive/real population and
    omega sites (the ``exp`` transform's Jacobian is exactly each such site's
    own unconstrained coordinate value). ``log_hierarchy`` covers the eta/group
    coordinates: in non-centered coordinates this is the un-normalized
    standard-normal density on the raw eta coordinates (no separate Jacobian
    term -- eta *is* the raw coordinate there); in centered coordinates
    ``assemble_centered_hierarchical_values`` returns prior and Jacobian
    already combined (see its own docstring), so ``log_hierarchy`` bundles
    both rather than splitting a quantity the production assembly helper
    itself does not split. ``log_density`` sums all four log_* fields in
    exactly the same grouping ``logdensity`` itself uses, so the two agree to
    floating-point precision, not by construction identical summation order.
    """

    status: str
    log_prior: float
    log_jacobian: float
    log_hierarchy: float
    log_likelihood: float
    pointwise_log_likelihood: np.ndarray | None
    predictions: np.ndarray | None
    model_evaluations: int
    cache_hits: int
    failure_message: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {
            "ok",
            "prior_rejected",
            "solver_failed",
            "invalid_likelihood",
        }:
            raise ValueError(f"unknown target evaluation status: {self.status!r}")

    @property
    def log_density(self) -> float:
        if self.status != "ok":
            return -np.inf
        total = self.log_prior + self.log_jacobian + self.log_hierarchy
        total += self.log_likelihood
        return total if np.isfinite(total) else -np.inf


def evaluate_target(
    model: ModelIR,
    dataset: HierarchicalDataset,
    effects: Sequence[RandomEffectSpec],
    layout: TargetLayout,
    position: np.ndarray,
    solver_options: Any,
    *,
    numeric_plan: Any = None,
    centered_effects: bool = False,
    committed_position: np.ndarray | None = None,
    committed_predictions: np.ndarray | None = None,
    native_model: Any = None,
    prepared_inputs: PreparedTargetInputs | None = None,
    target_cache: Any = None,
    record_signature: EventSignatureRecorder | None = None,
) -> TargetEvaluation:
    """Evaluate the native random-walk target at one point, decomposed.

    A narrow, directly callable seam over the same production primitives
    ``_estimate_random_walk``'s nested ``logdensity`` uses
    (``assemble_hierarchical_values`` / ``assemble_centered_hierarchical_values``,
    ``_native_predictions``, ``_native_pointwise_log_likelihood``) and the same
    ``TargetLayout``, for replay/comparison tooling -- not a reimplementation
    of the sampler's math, and not wired into the sampler itself. Build
    ``layout`` once via ``_build_target_layout`` and reuse it across calls;
    Pass a PreparedTargetInputs instance as ``prepared_inputs`` to use its
    detached fit snapshot, group grids and workspaces (also used by production).
    That snapshot is authoritative; prepare another object for changed inputs.
    Without it this seam remains the unprepared comparison oracle. In particular,
    constructing it fresh per evaluation would still be correct but wastes
    the whole point of a layout that does not change within a fit.

    Pass ``committed_position``/``committed_predictions`` (both or neither) to
    evaluate incrementally via ``layout.coordinate_invalidations``, exactly
    like the sampler's own group-prediction cache -- so replay tooling can
    exercise, and deliberately corrupt, that invalidation logic. Omit both for
    a full, uncached (brute-force) evaluation, which is always correct and is
    what a stale-cache bug must be checked against. Native value solver options
    build a model scoped to this evaluation when no prepared model is supplied.
    """
    from kinedym.backends.native_ode import (
        NativeValueSolverOptions,
        build_native_value_model,
    )

    if prepared_inputs is not None:
        model, dataset, effects, layout = (
            prepared_inputs.model,
            prepared_inputs.dataset,
            prepared_inputs.effects,
            prepared_inputs.layout,
        )
    if target_cache is not None:
        if target_cache.prepared is not prepared_inputs:
            raise ValueError("target cache must belong to prepared_inputs")
        target_cache.discard()
    if record_signature is not None and (
        target_cache is not None or committed_predictions is not None
    ):
        raise ValueError("root-event evidence requires an uncached target evaluation")
    record_target_evaluation()
    positive_values = {
        name: float(np.exp(position[layout.slices[name]][0]))
        for name, _ in layout.positive_sites
    }
    real_values = {
        name: float(position[layout.slices[name]][0]) for name, _ in layout.real_sites
    }
    log_prior = sum(
        (
            prepared_inputs.prior_kernels[name](positive_values[name])
            if prepared_inputs is not None and prepared_inputs.fast_densities
            else _positive_prior_logpdf(positive_values[name], spec)
        )
        for name, spec in layout.positive_sites
    )
    log_prior += sum(
        (
            prepared_inputs.prior_kernels[name](real_values[name])
            if prepared_inputs is not None and prepared_inputs.fast_densities
            else _prior_logpdf(real_values[name], spec)
        )
        for name, spec in layout.real_sites
    )
    log_jacobian = sum(
        float(position[layout.slices[name]][0]) for name, _ in layout.positive_sites
    )
    log_hierarchy = 0.0
    if not centered_effects:
        log_hierarchy -= 0.5 * sum(
            float(np.sum(position[layout.slices[name]] ** 2))
            for name, _ in layout.eta_sites
            if layout.conditional_plan is None
            or name not in layout.conditional_plan.explicit_sites
        )
    empty = TargetEvaluation(
        status="prior_rejected",
        log_prior=log_prior,
        log_jacobian=log_jacobian,
        log_hierarchy=log_hierarchy,
        log_likelihood=-np.inf,
        pointwise_log_likelihood=None,
        predictions=None,
        model_evaluations=0,
        cache_hits=0,
    )
    if not np.isfinite(log_prior):
        return empty
    parameters_by_effect: dict[str, np.ndarray] = {}
    population_values = {
        effect.parameter: (
            real_values[f"{effect.parameter}_mu"]
            if effect.mu_prior.support == "real"
            else positive_values[f"{effect.parameter}_mu"]
        )
        for effect in effects
        if effect.mu_prior is not None
    }
    if layout.conditional_plan is not None:
        parameters_by_effect, conditional_density, _ = _evaluate_conditional_plan(
            layout.conditional_plan,
            population_values,
            {
                **positive_values,
                **{name: position[layout.slices[name]] for name, _ in layout.eta_sites},
            },
            dataset.finest_factor.name,
        )
        log_hierarchy += float(conditional_density)
    for effect in () if layout.conditional_plan is not None else effects:
        omega_values = {
            level.factor: positive_values[f"{effect.parameter}_omega_{level.factor}"]
            for level in effect.levels
            if level.variability_parameter is None
        }
        eta_values = {
            level.factor: position[
                layout.slices[f"{effect.parameter}_eta_{level.factor}"]
            ]
            for level in effect.levels
        }
        if centered_effects:
            values, effect_log_prior = assemble_centered_hierarchical_values(
                population_values[effect.parameter],
                effect,
                omega_values,
                eta_values,
                layout.factors_by_name,
            )
            parameters_by_effect[effect.parameter] = values
            log_hierarchy += float(effect_log_prior)
        else:
            parameters_by_effect[effect.parameter] = assemble_hierarchical_values(
                population_values[effect.parameter],
                effect,
                omega_values,
                eta_values,
                layout.ancestor_maps,
                layout.finest_groups,
                population_values,
            )
    if not np.isfinite(log_hierarchy):
        return TargetEvaluation(
            status="prior_rejected",
            log_prior=log_prior,
            log_jacobian=log_jacobian,
            log_hierarchy=log_hierarchy,
            log_likelihood=-np.inf,
            pointwise_log_likelihood=None,
            predictions=None,
            model_evaluations=0,
            cache_hits=0,
        )

    def predict_one_group(group: int) -> np.ndarray:
        signature_callback = (
            partial(record_signature, group) if record_signature is not None else None
        )
        if prepared_inputs is not None:
            return prepared_inputs.predict_group(
                group, parameters_by_effect, signature=signature_callback
            )
        if native_model is not None:
            from kinedym.backends.native_ode import dataset_predictions
            from kinedym.backends.scipy import parameter_environment

            active_parameters = {
                **{
                    name: float(values[group])
                    for name, values in _model_parameter_values(
                        parameters_by_effect, effects
                    ).items()
                },
                **{
                    name: float(values[group])
                    for name, values in dataset.covariates.items()
                },
            }
            return dataset_predictions(
                native_model,
                dataset,
                parameter_environment(model, active_parameters),
                signature=signature_callback,
            )
        return _native_predictions(
            model,
            dataset,
            {
                **{
                    name: float(values[group])
                    for name, values in _model_parameter_values(
                        parameters_by_effect, effects
                    ).items()
                },
                **{
                    name: float(values[group])
                    for name, values in dataset.covariates.items()
                },
            },
            solver_options,
            numeric_plan,
            signature=signature_callback,
        )

    model_evaluations = 0
    cache_hits = 0
    owned_native = None
    if (
        native_model is None
        and prepared_inputs is None
        and isinstance(solver_options, NativeValueSolverOptions)
    ):
        owned_native = build_native_value_model(
            _estimation_value_model(model, dataset), solver_options
        )
        native_model = owned_native
    try:
        if target_cache is not None:
            likelihood = target_cache.evaluate(
                position, positive_values, parameters_by_effect
            )
            model_evaluations = target_cache.last_model_evaluations
            cache_hits = layout.finest_groups - model_evaluations
            record_target_group_cache_hit(cache_hits)
            valid = np.isfinite(likelihood)
            return TargetEvaluation(
                status="ok" if valid else "invalid_likelihood",
                log_prior=log_prior,
                log_jacobian=log_jacobian,
                log_hierarchy=log_hierarchy,
                log_likelihood=likelihood,
                pointwise_log_likelihood=target_cache.pointwise_values(pending=True)
                if valid
                else None,
                predictions=target_cache.prediction_values(pending=True)
                if valid
                else None,
                model_evaluations=model_evaluations,
                cache_hits=cache_hits,
            )
        if committed_position is not None and committed_predictions is not None:
            changed = np.flatnonzero(position != committed_position)
            invalidated = frozenset(
                group
                for coordinate in changed
                for group in layout.coordinate_invalidations[int(coordinate)]
            )
            predictions = committed_predictions.copy()
            for group in invalidated:
                # Incremented *before* calling predict_one_group, matching
                # the production sampler's own predict_group (which counts
                # the attempt, not the completion): if predict_one_group
                # raises, the except clause below must still report the
                # solve that was actually attempted, not just the ones that
                # returned (owner review, 2026-09-15 -- an earlier version
                # incremented only after a successful return, so a failure
                # on the 2nd of 2 invalidated groups reported 1 attempt
                # instead of 2, undercounting real attempted work by
                # exactly the failed one).
                model_evaluations += 1
                predictions[group] = predict_one_group(group)
            cache_hits = layout.finest_groups - len(invalidated)
        else:
            predictions_list: list[np.ndarray] = []
            for group in range(layout.finest_groups):
                model_evaluations += 1
                predictions_list.append(predict_one_group(group))
            predictions = np.stack(predictions_list)
        record_target_group_cache_hit(cache_hits)
    except (ArithmeticError, FloatingPointError, RuntimeError) as error:
        if target_cache is not None:
            model_evaluations = target_cache.last_model_evaluations
            target_cache.discard()
        record_target_solver_failure()
        return TargetEvaluation(
            status="solver_failed",
            log_prior=log_prior,
            log_jacobian=log_jacobian,
            log_hierarchy=log_hierarchy,
            log_likelihood=-np.inf,
            pointwise_log_likelihood=None,
            predictions=None,
            model_evaluations=model_evaluations,
            cache_hits=cache_hits,
            failure_message=str(error),
        )
    finally:
        if owned_native is not None:
            owned_native.close()

    if prepared_inputs is not None:
        pointwise = prepared_inputs.pointwise(
            positive_values, predictions, parameters_by_effect
        )
    else:
        expected = predictions[
            dataset.individual_of_observation,
            dataset.time_index_of_observation,
            layout.observation_output_index,
        ]
        output_error_models = {
            index: dataset.likelihood_by_output.get(
                output, LikelihoodIR(ErrorModelIR(kind=layout.error_model))
            ).error_model.kind
            for index, output in enumerate(layout.observed_outputs)
        }
        sigma_base = (
            layout.fixed_sigma
            if layout.fixed_sigma is not None
            else positive_values.get("sigma", 1.0)
        )
        sigma_prop_base = (
            layout.fixed_sigma_prop
            if layout.fixed_sigma_prop is not None
            else positive_values.get("sigma_proportional", 0.0)
        )
        sigma_by_output = np.where(
            np.isfinite(layout.fixed_noise_by_output),
            layout.fixed_noise_by_output,
            sigma_base * layout.output_noise_scales,
        )
        sigma_prop_by_output = np.where(
            np.isfinite(layout.fixed_noise_proportional_by_output),
            layout.fixed_noise_proportional_by_output,
            sigma_prop_base * layout.output_proportional_noise_scales,
        )
        for index, output in enumerate(layout.observed_outputs):
            if output in layout.noise_site_by_output:
                sigma_by_output[index] = positive_values[
                    layout.noise_site_by_output[output]
                ]
            if output in layout.proportional_noise_site_by_output:
                sigma_prop_by_output[index] = positive_values[
                    layout.proportional_noise_site_by_output[output]
                ]
        pointwise = _native_pointwise_log_likelihood_by_output(
            np.asarray(dataset.observations),
            expected,
            layout.observation_output_index,
            output_error_models,
            sigma_by_output,
            sigma_prop_by_output,
            dataset.trials,
        )
        pointwise = apply_sampled_noise(
            dataset,
            parameters_by_effect,
            expected,
            layout.observation_output_index,
            pointwise,
            predictions,
        )
    if pointwise is None:
        return TargetEvaluation(
            status="invalid_likelihood",
            log_prior=log_prior,
            log_jacobian=log_jacobian,
            log_hierarchy=log_hierarchy,
            log_likelihood=-np.inf,
            pointwise_log_likelihood=None,
            predictions=predictions,
            model_evaluations=model_evaluations,
            cache_hits=cache_hits,
        )
    return TargetEvaluation(
        status="ok",
        log_prior=log_prior,
        log_jacobian=log_jacobian,
        log_hierarchy=log_hierarchy,
        log_likelihood=float(np.sum(pointwise)),
        pointwise_log_likelihood=pointwise,
        predictions=predictions,
        model_evaluations=model_evaluations,
        cache_hits=cache_hits,
    )


def _merge_random_walk_runs(
    first: RandomWalkRun, second: RandomWalkRun
) -> RandomWalkRun:
    """Combine two consecutive rounds of the same chains into one run.

    ``samples`` concatenate along the draws axis, so the merged run's
    diagnostics and posteriors reflect the full accumulated history.
    Per-chain counts are summed and retained acceptance rates are recomputed
    from those totals. The frozen kernel stays unchanged across rounds;
    warmup metadata comes from the first round.
    """
    from dataclasses import replace

    def _sum_if_present(name: str) -> np.ndarray | None:
        a, b = getattr(first, name), getattr(second, name)
        if a is None or b is None:
            return None
        return np.asarray(a) + np.asarray(b)

    attempted = first.retained_attempted_by_block + second.retained_attempted_by_block
    accepted = first.retained_accepted_by_block + second.retained_accepted_by_block
    block_rate = np.divide(
        accepted,
        attempted,
        out=np.zeros_like(accepted, dtype=float),
        where=attempted > 0,
    )
    chain_attempted = np.sum(attempted, axis=1)
    chain_rate = np.divide(
        np.sum(accepted, axis=1),
        chain_attempted,
        out=np.zeros_like(chain_attempted, dtype=float),
        where=chain_attempted > 0,
    )
    coordinate_rate = np.zeros_like(second.acceptance_rate_by_coordinate)
    for block_index, coordinates in enumerate(second.proposal_blocks):
        coordinate_rate[:, coordinates] = block_rate[:, block_index, None]

    return replace(
        second,
        samples=np.concatenate([first.samples, second.samples], axis=1),
        acceptance_rate_by_chain=chain_rate,
        acceptance_rate_by_coordinate=coordinate_rate,
        acceptance_rate_by_block=block_rate,
        retained_attempted_by_block=attempted,
        retained_accepted_by_block=accepted,
        retained_support_rejected_by_block=(
            first.retained_support_rejected_by_block
            + second.retained_support_rejected_by_block
        ),
        retained_solver_failed_by_block=(
            first.retained_solver_failed_by_block
            + second.retained_solver_failed_by_block
        ),
        nonfinite_proposals=first.nonfinite_proposals + second.nonfinite_proposals,
        logdensity_evaluations_by_chain=(
            first.logdensity_evaluations_by_chain
            + second.logdensity_evaluations_by_chain
        ),
        model_evaluations_by_chain=_sum_if_present("model_evaluations_by_chain"),
        model_cache_hits_by_chain=_sum_if_present("model_cache_hits_by_chain"),
        solver_failures_by_chain=_sum_if_present("solver_failures_by_chain"),
        elapsed_seconds=(
            None
            if first.elapsed_seconds is None or second.elapsed_seconds is None
            else first.elapsed_seconds + second.elapsed_seconds
        ),
        # warmup_schedule/warmup_acceptance_rate_by_block describe round 1's
        # real warmup; every later round has tune=0 and no warmup of its own.
        warmup_schedule=first.warmup_schedule,
        warmup_acceptance_rate_by_block=first.warmup_acceptance_rate_by_block,
        covariance_samples_by_block=first.covariance_samples_by_block,
        covariance_fallback_by_block=first.covariance_fallback_by_block,
        precision_history=first.precision_history,
    )


def _positive_coordinate_indices(layout: TargetLayout) -> tuple[int, ...]:
    """Identify log-coordinate sites reported on a positive natural scale."""
    indices: list[int] = []
    for name, _ in layout.positive_sites:
        selected = layout.slices[name]
        start = selected.start
        if start is None or selected.stop != start + 1:
            raise ValueError(f"positive site {name} must occupy one coordinate")
        indices.append(start)
    return tuple(indices)


def _random_walk_coordinate_converged(
    samples: np.ndarray,
    *,
    positive_coordinate_indices: tuple[int, ...] = (),
    rhat_max: float,
    ess_min: float,
    tail_ess_min: float,
    mcse_sd_max: float,
) -> bool:
    """Whether every coordinate's accumulated draws clear all four gates.

    ``samples`` has shape ``(chains, draws, dimensions)`` in the sampler's
    unconstrained coordinates. Positive sites are exponentiated before the
    gates are evaluated so the decision matches reported natural-scale
    diagnostics. Finite-sample R-hat, ESS and MCSE/SD are not invariant under
    a monotone transform.

    TO REVISIT: this recomputes R-hat/ESS/MCSE from scratch on the *entire*
    accumulated history every round (arviz has no incremental form), so its
    own cost grows with both coordinate count and total draws so far --
    measured at ~2.6s for 442 coordinates/8,000 total draws, ~18.6s at
    80,000, ~116s at 400,000 (a single check, not the cumulative cost across
    every round it takes to get there). At the scale of a real multi-level
    PBPK fit (400+ coordinates), the cumulative diagnostic overhead across
    all rounds of a long adaptive-stopping run could become substantial,
    possibly comparable to or exceeding the sampling time it's meant to
    save. Mitigations not yet implemented: geometrically growing round
    sizes (check less often as draws accumulate), or checking a cheaper
    coordinate subset (e.g. population-level only) before paying for the
    full check. Round size (``draws``) is today's only available lever.
    """
    if samples.shape[0] < 2 or samples.shape[1] < 4:
        return False
    positive = set(positive_coordinate_indices)
    if any(index < 0 or index >= samples.shape[2] for index in positive):
        raise ValueError("positive-coordinate index is out of range")
    named: dict[str, np.ndarray] = {}
    for index in range(samples.shape[2]):
        values = samples[:, :, index]
        if index in positive:
            with np.errstate(over="ignore"):
                values = np.exp(values)
        if not np.isfinite(values).all():
            return False
        named[f"coordinate_{index}"] = values
    joint = joint_diagnostic_samples(named)
    diagnostics = _arviz_diagnostics(joint.samples)
    if not diagnostics.r_hat:
        return False
    for name, values in joint.samples.items():
        sd = float(np.std(values, ddof=1))
        mcse_ratio = (
            diagnostics.mcse_mean.get(name, float("inf")) / sd
            if sd > 0
            else float("inf")
        )
        if (
            not np.isfinite(diagnostics.r_hat[name])
            or not np.isfinite(diagnostics.bulk_ess[name])
            or not np.isfinite(diagnostics.tail_ess[name])
            or not np.isfinite(mcse_ratio)
            or diagnostics.r_hat[name] > rhat_max
            or diagnostics.bulk_ess[name] < ess_min
            or diagnostics.tail_ess[name] < tail_ess_min
            or mcse_ratio > mcse_sd_max
        ):
            return False
    return True


def _run_random_walk_until_converged(
    logdensity: Callable[..., float],
    initial: np.ndarray,
    *,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    proposal_scale: float | np.ndarray,
    adapt_covariance: bool,
    initial_positions: np.ndarray | None,
    max_draws: int,
    positive_coordinate_indices: tuple[int, ...] = (),
    rhat_max: float,
    ess_min: float,
    tail_ess_min: float,
    mcse_sd_max: float,
    **kwargs: Any,
) -> Any:
    """Sample in rounds of ``draws``, stopping once every coordinate
    converges or the next round would exceed ``max_draws``.

    Round 1 does the real warmup (``tune``). Every later round continues
    with ``tune=0`` from each chain's ending position and exact frozen
    proposal kernel, so no warmup work is repeated or wasted. A round can
    absorb one extra draw when the remaining budget would otherwise end in
    an invalid one-draw round.
    """
    from kinedym.sampling import run_random_walk_metropolis

    first_draws = draws + 1 if max_draws - draws == 1 else draws
    run = run_random_walk_metropolis(
        logdensity,
        initial,
        draws=first_draws,
        tune=tune,
        chains=chains,
        seed=seed,
        proposal_scale=proposal_scale,
        adapt_covariance=adapt_covariance,
        initial_positions=initial_positions,
        **kwargs,
    )
    total_draws = first_draws
    qualified_history: list[PrecisionDecision] = []

    def continued_observer(observer: Any, offset: int) -> Any:
        def record(chain: int, draw: int, position: np.ndarray) -> None:
            observer(chain, offset + draw, position)

        return record

    while True:
        qualified_history.append(
            PrecisionDecision(
                total_draws,
                _random_walk_coordinate_converged(
                    run.samples,
                    positive_coordinate_indices=positive_coordinate_indices,
                    rhat_max=rhat_max,
                    ess_min=ess_min,
                    tail_ess_min=tail_ess_min,
                    mcse_sd_max=mcse_sd_max,
                ),
            )
        )
        if total_draws >= max_draws or consecutive_precision_met(qualified_history):
            return replace(run, precision_history=tuple(qualified_history))
        remaining = max_draws - total_draws
        next_draws = min(draws, remaining)
        if remaining - next_draws == 1:
            next_draws += 1
        next_kwargs = kwargs.copy()
        retained_observer = kwargs.get("retained_observer")
        if retained_observer is not None:
            next_kwargs["retained_observer"] = continued_observer(
                retained_observer, total_draws
            )
        next_run = run_random_walk_metropolis(
            logdensity,
            initial,
            draws=next_draws,
            tune=0,
            chains=chains,
            seed=seed,
            proposal_scale=proposal_scale,
            adapt_covariance=adapt_covariance,
            continue_from=run,
            **next_kwargs,
        )
        run = _merge_random_walk_runs(run, next_run)
        total_draws += next_draws


def _merge_native_nuts_runs(
    first: NativeNutsRun, second: NativeNutsRun
) -> NativeNutsRun:
    """Combine retained rounds while preserving the first warmup and last state."""
    if first.samples.shape[0] != second.samples.shape[0] or (
        first.samples.shape[2] != second.samples.shape[2]
    ):
        raise ValueError("native NUTS checkpoint chain dimensions differ")
    if first.sample_stats.keys() != second.sample_stats.keys():
        raise ValueError("native NUTS checkpoint statistics differ")
    reasons = dict(first.solver_failure_reasons)
    for name, count in second.solver_failure_reasons:
        reasons[name] = reasons.get(name, 0) + count
    return replace(
        second,
        execution_segments=first.execution_segments + second.execution_segments,
        samples=np.concatenate((first.samples, second.samples), axis=1),
        sample_stats={
            name: np.concatenate((values, second.sample_stats[name]), axis=1)
            for name, values in first.sample_stats.items()
        },
        mass_selection=(
            first.mass_selection
            if first.mass_selection is not None
            else second.mass_selection
        ),
        warmup_stats=first.warmup_stats,
        warmup_samples=first.warmup_samples,
        checkpoints=first.checkpoints + second.checkpoints,
        elapsed_seconds=first.elapsed_seconds + second.elapsed_seconds,
        value_evaluations=tuple(
            a + b
            for a, b in zip(
                first.value_evaluations, second.value_evaluations, strict=True
            )
        ),
        gradient_evaluations=tuple(
            a + b
            for a, b in zip(
                first.gradient_evaluations, second.gradient_evaluations, strict=True
            )
        ),
        solver_failures=tuple(
            a + b
            for a, b in zip(first.solver_failures, second.solver_failures, strict=True)
        ),
        solver_failure_reasons=tuple(sorted(reasons.items())),
        solver_failure_positions=(
            first.solver_failure_positions + second.solver_failure_positions
        ),
    )


def _fitted_root_event_occupancy(
    model: ModelIR,
    dataset: HierarchicalDataset,
    positions: np.ndarray,
    replay: Callable[[np.ndarray, EventSignatureRecorder], bool],
) -> EventOccupancyEvidence | None:
    if not model.root_events:
        return None
    factor = dataset.finest_factor
    indices = tuple(
        int(group) for group in np.unique(dataset.individual_of_observation)
    )
    labels = tuple(
        factor.labels[index] if factor.labels else str(index) for index in indices
    )
    return posterior_root_event_occupancy(model, positions, indices, labels, replay)


def _value_target_root_occupancy(
    model: ModelIR,
    dataset: HierarchicalDataset,
    effects: Sequence[RandomEffectSpec],
    layout: TargetLayout,
    positions: np.ndarray,
    solver_options: object,
    *,
    centered_effects: bool = False,
    numeric_plan: NumericPlan | None = None,
    native_model: NativeOdeModel | None = None,
    prepared_inputs: PreparedTargetInputs | None = None,
) -> EventOccupancyEvidence | None:
    def replay(position: np.ndarray, record: EventSignatureRecorder) -> bool:
        evaluation = evaluate_target(
            model,
            dataset,
            effects,
            layout,
            position,
            solver_options,
            centered_effects=centered_effects,
            numeric_plan=numeric_plan,
            native_model=native_model,
            prepared_inputs=prepared_inputs,
            record_signature=record,
        )
        return evaluation.status == "ok" and np.isfinite(evaluation.log_density)

    return _fitted_root_event_occupancy(model, dataset, positions, replay)


def _estimate_native_hamiltonian(
    model: ModelIR,
    dataset: HierarchicalDataset,
    effects: Sequence[RandomEffectSpec],
    solver_options: object,
    *,
    sampler_kind: str,
    draws: int,
    tune: int,
    chains: int,
    workers: int,
    initial_positions: np.ndarray | None,
    seed: int,
    target_accept_prob: float,
    max_tree_depth: int | None,
    num_steps: int | None,
    trajectory_length: float | None,
    min_steps: int | None,
    max_steps: int | None,
    step_size: float,
    dense_mass: bool,
    auto_mass: bool,
    joint_adaptation: bool,
    noise: PriorSpec | float | None,
    error_model: ErrorModelKind,
    noise_proportional: PriorSpec | float | None,
    inference: ResolvedInferenceProfile,
    max_draws: int | None,
    convergence_rhat_max: float,
    convergence_ess_min: float,
    convergence_tail_ess_min: float,
    convergence_mcse_sd_max: float,
    retain_log_likelihood: bool,
    checkpoint_state: RandomWalkRun | NativeNutsRun | None = None,
    checkpoint_every: int | None = None,
    checkpoint_callback: Callable[[RandomWalkRun | NativeNutsRun], None] | None = None,
) -> HierarchicalEstimateResult:
    from importlib.util import find_spec

    from kinedym.backends.native_gradient_target import (
        NativeLognormalGradientTarget,
        UnsupportedNativeGradientError,
    )
    from kinedym.native_chain_kernels import NativeHmcKernel, NativeRandomHmcKernel
    from kinedym.native_nuts import (
        NativeExecutionSegment,
        NativeNutsContinuation,
        NativeNutsRun,
        NativeNutsSolverOptions,
        count_max_tree_saturations,
        qualify_precision,
        run_native_hmc,
        run_native_nuts,
        run_native_random_hmc,
        select_native_nuts_mass,
    )
    from kinedym.native_nuts_joint_process import warm_up_native_nuts_joint_processes
    from kinedym.native_nuts_process import (
        NativeChainProcessSession,
        NativeNutsProcessRun,
        run_native_chain_processes,
        run_native_nuts_processes,
    )

    if checkpoint_every is not None and (
        sampler_kind not in {"nuts", "hmc", "random_hmc"}
        or (
            checkpoint_state is not None
            and not isinstance(checkpoint_state, NativeNutsRun)
        )
    ):
        raise ValueError("task checkpointing supports native NUTS, HMC, or random HMC")

    if find_spec("mici") is None:
        raise ImportError("native NUTS/HMC requires Kinedym's core mici dependency")
    if not isinstance(solver_options, NativeNutsSolverOptions):
        raise ValueError("native NUTS/HMC requires lsoda integration options")

    task = PreparedEstimationTask(
        model=model,
        dataset=dataset,
        effects=tuple(effects),
        sampler=sampler_kind,
        solver_options=solver_options,
        noise=noise,
        noise_proportional=noise_proportional,
        error_model=error_model,
        sampler_options={},
    )
    setup_started = perf_counter()
    from kinedym.backends.native_codegen import NativeCodegenError
    from kinedym.backends.native_derivative_codegen import (
        NativeDerivativeCodegenError,
    )
    from kinedym.backends.native_ode import (
        NativeOdeConfigurationError,
        NativeOdeNumericalError,
    )
    from kinedym.backends.numeric_plan import NumericPlanError

    try:
        target_context = NativeLognormalGradientTarget(
            task,
            rtol=solver_options.rtol,
            atol=solver_options.atol,
            sensitivity_rtol=solver_options.sensitivity_rtol,
            sensitivity_atol=solver_options.sensitivity_atol,
            sensitivity_linear_solver=solver_options.sensitivity_linear_solver,
            max_step=solver_options.max_step,
            _consistent_hamiltonian_density=True,
        )
    except (
        NativeCodegenError,
        NativeDerivativeCodegenError,
        NumericPlanError,
        NativeOdeConfigurationError,
    ) as error:
        # Decision 3 (JAX retirement plan): a model the native route cannot
        # compile fails with a clear error naming the unsupported feature and
        # the working random-walk route; no silent fallback.
        raise UnsupportedNativeGradientError(str(error)) from error
    with target_context as target, ExitStack() as process_lifetime:
        artifact_cache_root = (
            target.native.share_compilation_cache() if workers > 1 else None
        )
        setup_seconds = perf_counter() - setup_started
        artifact_identity = target.native.artifact_identity
        positive_coordinate_indices = _positive_coordinate_indices(target.layout)
        starts = None
        if initial_positions is not None:
            starts = np.asarray(initial_positions, dtype=float)
            if starts.shape != (chains, target.layout.initial.size) or not np.all(
                np.isfinite(starts)
            ):
                raise ValueError(
                    "initial_positions must be finite with shape "
                    f"({chains}, {target.layout.initial.size}) in native coordinates"
                )
            starts = starts.copy()
            for chain, position in enumerate(starts):
                try:
                    log_density, gradient = target.log_density_and_grad(position)
                except (NativeOdeNumericalError, ArithmeticError, ValueError) as error:
                    raise ValueError(
                        f"initial_positions[{chain}] cannot be evaluated: {error}"
                    ) from error
                if not np.isfinite(log_density) or not np.all(np.isfinite(gradient)):
                    raise ValueError(
                        f"initial_positions[{chain}] has non-finite target or gradient"
                    )
        mass_selection = None
        if auto_mass and sampler_kind == "nuts" and max_tree_depth is not None:
            if isinstance(checkpoint_state, NativeNutsRun):
                mass_selection = checkpoint_state.mass_selection
                if mass_selection is None:
                    raise ValueError("auto-mass checkpoint lacks its pilot selection")
                if mass_selection.sampling_seed != seed:
                    raise ValueError("auto-mass checkpoint sampling seed differs")
            else:
                mass_selection = select_native_nuts_mass(
                    target,
                    target.layout.initial,
                    initial_positions=starts,
                    tune=tune,
                    draws=draws,
                    chains=chains,
                    seed=seed,
                    max_tree_depth=max_tree_depth,
                    target_accept_prob=target_accept_prob,
                    joint_adaptation=joint_adaptation,
                )
        selected_dense_mass = (
            mass_selection.dense_mass if mass_selection is not None else dense_mass
        )
        sampling_seed = (
            mass_selection.sampling_seed if mass_selection is not None else seed
        )
        process_session = (
            process_lifetime.enter_context(
                NativeChainProcessSession(task, solver_options, workers=workers)
            )
            if workers > 1
            else None
        )
        if sampler_kind == "nuts":
            assert max_tree_depth is not None
            if workers == 1:
                if checkpoint_every is None:
                    run = run_native_nuts(
                        target,
                        target.layout.initial,
                        initial_positions=starts,
                        draws=draws,
                        tune=tune,
                        chains=chains,
                        seed=sampling_seed,
                        max_tree_depth=max_tree_depth,
                        target_accept_prob=target_accept_prob,
                        dense_mass=selected_dense_mass,
                        joint_adaptation=joint_adaptation,
                        max_draws=max_draws,
                        convergence_rhat_max=convergence_rhat_max,
                        convergence_ess_min=convergence_ess_min,
                        convergence_tail_ess_min=convergence_tail_ess_min,
                        convergence_mcse_sd_max=convergence_mcse_sd_max,
                        positive_coordinate_indices=positive_coordinate_indices,
                    )
                else:
                    checkpoint_run = (
                        checkpoint_state
                        if isinstance(checkpoint_state, NativeNutsRun)
                        else None
                    )
                    completed = (
                        0 if checkpoint_run is None else checkpoint_run.samples.shape[1]
                    )
                    budget = draws if max_draws is None else max_draws
                    if completed > budget:
                        raise ValueError("checkpoint exceeds requested draw count")
                    while completed < budget and not (
                        max_draws is not None
                        and checkpoint_run is not None
                        and consecutive_precision_met(checkpoint_run.checkpoints)
                    ):
                        remaining = budget - completed
                        next_draws = min(checkpoint_every, remaining)
                        if max_draws is None and remaining - next_draws == 1:
                            next_draws += 1
                        current = run_native_nuts(
                            target,
                            target.layout.initial,
                            initial_positions=starts,
                            draws=next_draws,
                            tune=tune,
                            chains=chains,
                            seed=sampling_seed,
                            max_tree_depth=max_tree_depth,
                            target_accept_prob=target_accept_prob,
                            dense_mass=selected_dense_mass,
                            joint_adaptation=joint_adaptation,
                            max_draws=None,
                            convergence_rhat_max=convergence_rhat_max,
                            convergence_ess_min=convergence_ess_min,
                            convergence_tail_ess_min=convergence_tail_ess_min,
                            convergence_mcse_sd_max=convergence_mcse_sd_max,
                            _chain_continuations=(
                                None
                                if checkpoint_run is None or joint_adaptation
                                else checkpoint_run.continuations
                            ),
                            _joint_continuation=(
                                checkpoint_run.joint_continuation
                                if checkpoint_run is not None and joint_adaptation
                                else None
                            ),
                            _capture_continuation=True,
                        )
                        if mass_selection is not None:
                            current = replace(current, mass_selection=mass_selection)
                        checkpoint_run = (
                            current
                            if checkpoint_run is None
                            else _merge_native_nuts_runs(checkpoint_run, current)
                        )
                        if max_draws is not None:
                            decision = qualify_precision(
                                checkpoint_run.samples,
                                positive_coordinate_indices=positive_coordinate_indices,
                                rhat_max=convergence_rhat_max,
                                ess_min=convergence_ess_min,
                                tail_ess_min=convergence_tail_ess_min,
                                mcse_sd_max=convergence_mcse_sd_max,
                            )
                            checkpoint_run = replace(
                                checkpoint_run,
                                checkpoints=(
                                    *checkpoint_run.checkpoints,
                                    replace(
                                        decision,
                                        elapsed_seconds=checkpoint_run.elapsed_seconds,
                                    ),
                                ),
                            )
                        completed = checkpoint_run.samples.shape[1]
                        if checkpoint_callback is None:
                            raise RuntimeError("checkpoint callback is missing")
                        checkpoint_callback(checkpoint_run)
                    if checkpoint_run is None:
                        raise RuntimeError("native NUTS checkpoint contains no draws")
                    run = checkpoint_run
                sampling_solve_attempts = target.native.total_counters()[
                    "solve_attempts"
                ]
                if checkpoint_every is not None:
                    sampling_solve_attempts = sum(run.value_evaluations) + sum(
                        run.gradient_evaluations
                    )
                worker_metadata: dict[str, object] = {
                    "workers": workers,
                    "worker_telemetry_scope": "current_invocation",
                    "worker_process_ids": (),
                    "worker_process_ids_by_round": (),
                    "worker_target_reused_by_round": (),
                }
            else:
                joint_warmup = (
                    warm_up_native_nuts_joint_processes(
                        task,
                        target.layout.initial,
                        initial_positions=starts,
                        solver_options=solver_options,
                        tune=tune,
                        chains=chains,
                        seed=sampling_seed,
                        workers=workers,
                        max_tree_depth=max_tree_depth,
                        target_accept_prob=target_accept_prob,
                        dense_mass=selected_dense_mass,
                        artifact_identity=artifact_identity,
                        artifact_cache_root=artifact_cache_root,
                    )
                    if joint_adaptation and checkpoint_state is None
                    else None
                )
                joint_warmup_seconds = (
                    joint_warmup.elapsed_seconds if joint_warmup is not None else None
                )
                if checkpoint_every is None:
                    parallel = run_native_nuts_processes(
                        task,
                        target.layout.initial,
                        initial_positions=starts,
                        solver_options=solver_options,
                        draws=draws,
                        tune=tune,
                        chains=chains,
                        seed=sampling_seed,
                        workers=workers,
                        max_tree_depth=max_tree_depth,
                        target_accept_prob=target_accept_prob,
                        dense_mass=selected_dense_mass,
                        convergence_rhat_max=convergence_rhat_max,
                        convergence_ess_min=convergence_ess_min,
                        convergence_tail_ess_min=convergence_tail_ess_min,
                        convergence_mcse_sd_max=convergence_mcse_sd_max,
                        positive_coordinate_indices=positive_coordinate_indices,
                        max_draws=max_draws,
                        joint_warmup=joint_warmup,
                        artifact_cache_root=artifact_cache_root,
                        process_session=process_session,
                    )
                    if parallel.artifact_identity != artifact_identity:
                        raise ValueError(
                            "native NUTS worker artifact differs from parent"
                        )
                    run = parallel.run
                    sampling_solve_attempts = (
                        target.native.total_counters()["solve_attempts"]
                        + parallel.solve_attempts
                        + (
                            joint_warmup.solve_attempts
                            if joint_warmup is not None
                            else 0
                        )
                    )
                    worker_metadata = {
                        "workers": workers,
                        "worker_process_ids": parallel.worker_process_ids,
                        "worker_process_ids_by_round": (
                            parallel.worker_process_ids_by_round
                        ),
                        "worker_target_reused_by_round": (
                            parallel.worker_target_reused_by_round
                        ),
                        "worker_chain_cpu_seconds": parallel.chain_cpu_seconds,
                        "worker_peak_rss_mib": parallel.worker_peak_rss_mib,
                        "worker_cpu_affinity": parallel.worker_cpu_affinity,
                        "parallel_joint_warmup_seconds": (
                            joint_warmup.elapsed_seconds
                            if joint_warmup is not None
                            else None
                        ),
                    }
                else:
                    checkpoint_run = (
                        checkpoint_state
                        if isinstance(checkpoint_state, NativeNutsRun)
                        else None
                    )
                    completed = (
                        0 if checkpoint_run is None else checkpoint_run.samples.shape[1]
                    )
                    budget = draws if max_draws is None else max_draws
                    if completed > budget:
                        raise ValueError("checkpoint exceeds requested draw count")
                    process_ids_by_round: list[tuple[int, ...]] = []
                    target_reused_by_round: list[tuple[bool, ...]] = []
                    chain_cpu_seconds = [0.0] * chains
                    peak_rss: list[float | None] = [None] * chains
                    worker_cpu_affinity: tuple[tuple[int, ...], ...] | None = None
                    while completed < budget and not (
                        max_draws is not None
                        and checkpoint_run is not None
                        and consecutive_precision_met(checkpoint_run.checkpoints)
                    ):
                        remaining = budget - completed
                        next_draws = min(checkpoint_every, remaining)
                        if max_draws is None and remaining - next_draws == 1:
                            next_draws += 1
                        parallel = run_native_nuts_processes(
                            task,
                            target.layout.initial,
                            initial_positions=starts,
                            solver_options=solver_options,
                            draws=next_draws,
                            tune=tune,
                            chains=chains,
                            seed=sampling_seed,
                            workers=workers,
                            max_tree_depth=max_tree_depth,
                            target_accept_prob=target_accept_prob,
                            dense_mass=selected_dense_mass,
                            convergence_rhat_max=convergence_rhat_max,
                            convergence_ess_min=convergence_ess_min,
                            convergence_tail_ess_min=convergence_tail_ess_min,
                            convergence_mcse_sd_max=convergence_mcse_sd_max,
                            joint_warmup=joint_warmup,
                            artifact_cache_root=artifact_cache_root,
                            process_session=process_session,
                            initial_continuations=(
                                checkpoint_run.continuations
                                if checkpoint_run is not None
                                else None
                            ),
                            capture_continuation=True,
                            aggregate_counts=(
                                checkpoint_run.evaluation_count_scope == "all_chains"
                                if checkpoint_run is not None
                                else False
                            ),
                        )
                        if parallel.artifact_identity != artifact_identity:
                            raise ValueError(
                                "native NUTS worker artifact differs from parent"
                            )
                        current = parallel.run
                        if mass_selection is not None:
                            current = replace(current, mass_selection=mass_selection)
                        checkpoint_run = (
                            current
                            if checkpoint_run is None
                            else _merge_native_nuts_runs(checkpoint_run, current)
                        )
                        if max_draws is not None:
                            decision = qualify_precision(
                                checkpoint_run.samples,
                                positive_coordinate_indices=positive_coordinate_indices,
                                rhat_max=convergence_rhat_max,
                                ess_min=convergence_ess_min,
                                tail_ess_min=convergence_tail_ess_min,
                                mcse_sd_max=convergence_mcse_sd_max,
                            )
                            checkpoint_run = replace(
                                checkpoint_run,
                                checkpoints=(
                                    *checkpoint_run.checkpoints,
                                    replace(
                                        decision,
                                        elapsed_seconds=checkpoint_run.elapsed_seconds,
                                    ),
                                ),
                            )
                        process_ids_by_round.extend(
                            parallel.worker_process_ids_by_round
                        )
                        for index in range(chains):
                            chain_cpu_seconds[index] += parallel.chain_cpu_seconds[
                                index
                            ]
                            peak = parallel.worker_peak_rss_mib[index]
                            if peak is not None:
                                peak_rss[index] = max(peak_rss[index] or 0.0, peak)
                        worker_cpu_affinity = parallel.worker_cpu_affinity
                        target_reused_by_round.extend(
                            parallel.worker_target_reused_by_round
                        )
                        completed = checkpoint_run.samples.shape[1]
                        if checkpoint_callback is None:
                            raise RuntimeError("checkpoint callback is missing")
                        checkpoint_callback(checkpoint_run)
                        joint_warmup = None
                    if checkpoint_run is None:
                        raise RuntimeError("native NUTS checkpoint contains no draws")
                    run = checkpoint_run
                    sampling_solve_attempts = sum(run.value_evaluations) + sum(
                        run.gradient_evaluations
                    )
                    worker_metadata = {
                        "workers": workers,
                        "worker_telemetry_scope": "current_invocation",
                        "worker_process_ids": (
                            process_ids_by_round[0] if process_ids_by_round else ()
                        ),
                        "worker_process_ids_by_round": tuple(process_ids_by_round),
                        "worker_target_reused_by_round": tuple(target_reused_by_round),
                        "worker_chain_cpu_seconds": tuple(chain_cpu_seconds),
                        "worker_peak_rss_mib": tuple(peak_rss),
                        "worker_cpu_affinity": worker_cpu_affinity,
                        "parallel_joint_warmup_seconds": joint_warmup_seconds,
                    }
        else:
            kernel = (
                NativeRandomHmcKernel(min_steps, max_steps, step_size)
                if sampler_kind == "random_hmc"
                else NativeHmcKernel(num_steps, trajectory_length, step_size)
            )
            process_runs: list[NativeNutsProcessRun] = []

            def sample_serial_metropolis(
                next_draws: int,
                *,
                limited_draws: int | None,
                continuations: tuple[NativeNutsContinuation, ...] | None = None,
                capture: bool = False,
            ) -> NativeNutsRun:
                if sampler_kind == "random_hmc":
                    return run_native_random_hmc(
                        target,
                        target.layout.initial,
                        initial_positions=starts,
                        draws=next_draws,
                        tune=tune,
                        chains=chains,
                        seed=sampling_seed,
                        min_steps=min_steps,
                        max_steps=max_steps,
                        step_size=step_size,
                        target_accept_prob=target_accept_prob,
                        dense_mass=selected_dense_mass,
                        max_draws=limited_draws,
                        convergence_rhat_max=convergence_rhat_max,
                        convergence_ess_min=convergence_ess_min,
                        convergence_tail_ess_min=convergence_tail_ess_min,
                        convergence_mcse_sd_max=convergence_mcse_sd_max,
                        positive_coordinate_indices=positive_coordinate_indices,
                        _chain_continuations=continuations,
                        _capture_continuation=capture,
                    )
                return run_native_hmc(
                    target,
                    target.layout.initial,
                    initial_positions=starts,
                    draws=next_draws,
                    tune=tune,
                    chains=chains,
                    seed=sampling_seed,
                    num_steps=num_steps,
                    trajectory_length=trajectory_length,
                    step_size=step_size,
                    target_accept_prob=target_accept_prob,
                    dense_mass=selected_dense_mass,
                    max_draws=limited_draws,
                    convergence_rhat_max=convergence_rhat_max,
                    convergence_ess_min=convergence_ess_min,
                    convergence_tail_ess_min=convergence_tail_ess_min,
                    convergence_mcse_sd_max=convergence_mcse_sd_max,
                    positive_coordinate_indices=positive_coordinate_indices,
                    _chain_continuations=continuations,
                    _capture_continuation=capture,
                )

            def sample_metropolis(
                next_draws: int,
                *,
                limited_draws: int | None,
                continuations: tuple[NativeNutsContinuation, ...] | None = None,
                capture: bool = False,
                start_draw: int = 0,
            ) -> NativeNutsRun:
                before = target.native.total_counters()["solve_attempts"]
                process_ids: tuple[tuple[int, ...], ...] = ()
                if workers == 1:
                    current = sample_serial_metropolis(
                        next_draws,
                        limited_draws=limited_draws,
                        continuations=continuations,
                        capture=capture,
                    )
                    attempts = target.native.total_counters()["solve_attempts"] - before
                else:
                    parallel = run_native_chain_processes(
                        task,
                        target.layout.initial,
                        initial_positions=starts,
                        solver_options=solver_options,
                        draws=next_draws,
                        tune=tune,
                        chains=chains,
                        seed=sampling_seed,
                        workers=workers,
                        kernel=kernel,
                        artifact_cache_root=artifact_cache_root,
                        process_session=process_session,
                        target_accept_prob=target_accept_prob,
                        dense_mass=selected_dense_mass,
                        convergence_rhat_max=convergence_rhat_max,
                        convergence_ess_min=convergence_ess_min,
                        convergence_tail_ess_min=convergence_tail_ess_min,
                        convergence_mcse_sd_max=convergence_mcse_sd_max,
                        positive_coordinate_indices=positive_coordinate_indices,
                        max_draws=limited_draws,
                        initial_continuations=continuations,
                        capture_continuation=capture,
                    )
                    if parallel.artifact_identity != artifact_identity:
                        raise ValueError(
                            "native HMC worker artifact differs from parent"
                        )
                    process_runs.append(parallel)
                    current = parallel.run
                    attempts = parallel.solve_attempts
                    process_ids = parallel.worker_process_ids_by_round
                segment = NativeExecutionSegment(
                    start_draw=start_draw,
                    stop_draw=start_draw + current.samples.shape[1],
                    workers=workers,
                    elapsed_seconds=current.elapsed_seconds,
                    solve_attempts=attempts,
                    process_ids_by_round=process_ids,
                )
                return replace(current, execution_segments=(segment,))

            if checkpoint_every is None:
                run = sample_metropolis(draws, limited_draws=max_draws)
            else:
                checkpoint_run = (
                    checkpoint_state
                    if isinstance(checkpoint_state, NativeNutsRun)
                    else None
                )
                completed = (
                    0 if checkpoint_run is None else checkpoint_run.samples.shape[1]
                )
                budget = draws if max_draws is None else max_draws
                if completed > budget:
                    raise ValueError("checkpoint exceeds requested draw count")
                while completed < budget and not (
                    max_draws is not None
                    and checkpoint_run is not None
                    and consecutive_precision_met(checkpoint_run.checkpoints)
                ):
                    remaining = budget - completed
                    next_draws = min(checkpoint_every, remaining)
                    if max_draws is None and remaining - next_draws == 1:
                        next_draws += 1
                    current = sample_metropolis(
                        next_draws,
                        limited_draws=None,
                        continuations=(
                            None
                            if checkpoint_run is None
                            else checkpoint_run.continuations
                        ),
                        capture=True,
                        start_draw=completed,
                    )
                    checkpoint_run = (
                        current
                        if checkpoint_run is None
                        else _merge_native_nuts_runs(checkpoint_run, current)
                    )
                    if max_draws is not None:
                        decision = qualify_precision(
                            checkpoint_run.samples,
                            positive_coordinate_indices=positive_coordinate_indices,
                            rhat_max=convergence_rhat_max,
                            ess_min=convergence_ess_min,
                            tail_ess_min=convergence_tail_ess_min,
                            mcse_sd_max=convergence_mcse_sd_max,
                        )
                        checkpoint_run = replace(
                            checkpoint_run,
                            checkpoints=(
                                *checkpoint_run.checkpoints,
                                replace(
                                    decision,
                                    elapsed_seconds=checkpoint_run.elapsed_seconds,
                                ),
                            ),
                        )
                    completed = checkpoint_run.samples.shape[1]
                    if checkpoint_callback is None:
                        raise RuntimeError("checkpoint callback is missing")
                    checkpoint_callback(checkpoint_run)
                if checkpoint_run is None:
                    raise RuntimeError(
                        f"native {sampler_kind} checkpoint contains no draws"
                    )
                run = checkpoint_run
            sampling_solve_attempts = (
                sum(segment.solve_attempts for segment in run.execution_segments)
                if run.execution_segments_complete
                else sum(run.value_evaluations) + sum(run.gradient_evaluations)
            )
            worker_metadata = {
                "workers": workers,
                "worker_telemetry_scope": "current_invocation",
                "worker_process_ids_by_round": tuple(
                    row
                    for part in process_runs
                    for row in part.worker_process_ids_by_round
                ),
                "worker_target_reused_by_round": tuple(
                    row
                    for part in process_runs
                    for row in part.worker_target_reused_by_round
                ),
                "worker_process_ids": process_runs[0].worker_process_ids
                if process_runs
                else (),
                "worker_chain_cpu_seconds": tuple(
                    sum(part.chain_cpu_seconds[index] for part in process_runs)
                    for index in range(chains)
                )
                if process_runs
                else (),
                "worker_peak_rss_mib": tuple(
                    max(
                        (
                            peak
                            for part in process_runs
                            if (peak := part.worker_peak_rss_mib[index]) is not None
                        ),
                        default=None,
                    )
                    for index in range(chains)
                )
                if process_runs
                else (),
                "worker_cpu_affinity": process_runs[-1].worker_cpu_affinity
                if process_runs
                else (),
                "execution_segments_schema": "kinedym.native-execution-segments/v1",
                "execution_segments": [
                    segment.to_json() for segment in run.execution_segments
                ],
                "execution_segments_complete": run.execution_segments_complete,
                "sampling_solve_attempts_source": "execution_segments"
                if run.execution_segments_complete
                else "legacy_evaluation_count_proxy",
            }
        log_likelihood = (
            np.stack(
                [
                    np.stack([target.pointwise_log_likelihood(q) for q in chain])
                    for chain in run.samples
                ]
            )
            if retain_log_likelihood
            else None
        )
        layout = target.layout
        occupancy_evidence = _fitted_root_event_occupancy(
            model, dataset, run.samples, target.replay_event_signatures
        )
    site_samples = {
        name: np.exp(run.samples[:, :, site][:, :, 0])
        for name, _ in layout.positive_sites
        for site in (layout.slices[name],)
    }
    site_samples.update(
        {
            name: run.samples[:, :, layout.slices[name]][:, :, 0]
            for name, _ in layout.real_sites
        }
    )
    site_samples.update(
        {name: run.samples[:, :, layout.slices[name]] for name, _ in layout.eta_sites}
    )
    population = tuple(
        _summarize(
            effect.parameter,
            "population",
            site_samples[f"{effect.parameter}_mu"],
        )
        for effect in effects
    )
    omega = tuple(
        _summarize(
            effect.parameter,
            level.factor,
            site_samples[f"{effect.parameter}_omega_{level.factor}"],
        )
        for effect in effects
        for level in effect.levels
        if level.conditional is None and level.variability_parameter is None
    )
    nodes = _hierarchical_node_posteriors(effects, dataset, site_samples)
    diagnostic_samples, _ = _flatten_site_diagnostic_samples(site_samples)
    joint = joint_diagnostic_samples(diagnostic_samples)
    posterior_sd = joint.posterior_sd
    diagnostics = _arviz_diagnostics(joint.samples)
    divergences = int(np.sum(run.sample_stats.get("diverging", 0)))
    n_step = run.sample_stats.get("n_step")
    saturations = (
        count_max_tree_saturations(n_step, max_tree_depth=max_tree_depth)
        if sampler_kind == "nuts" and n_step is not None and max_tree_depth is not None
        else None
    )
    occupancy = occupancy_evidence.counts if occupancy_evidence is not None else None
    health = _assess_sampler_health(
        diagnostics.r_hat,
        diagnostics.bulk_ess,
        diagnostics.tail_ess,
        diagnostics.mcse_mean,
        posterior_sd,
        divergences=divergences,
        max_tree_depth_saturations=saturations,
        sampler=sampler_kind,
        r_hat_threshold=inference.r_hat_threshold,
        ess_threshold=inference.ess_threshold,
        tail_ess_threshold=inference.tail_ess_threshold,
        mcse_sd_ratio_threshold=inference.mcse_sd_ratio_threshold,
        hierarchical=any(effect.levels for effect in effects),
        declared_root_events=(
            tuple(event.name for event in model.root_events) if occupancy else None
        ),
        terminal_root_events=tuple(
            event.name for event in model.root_events if event.terminal
        ),
        event_occupancy=occupancy,
        event_occupancy_reason=occupancy_evidence.reason
        if occupancy_evidence is not None
        else None,
    )
    acceptance = run.sample_stats.get("accept_stat")
    return HierarchicalEstimateResult(
        proportional_likelihood_semantics=dataset.proportional_likelihood_semantics(
            error_model
        ),
        population=population,
        omega=omega,
        nodes=nodes,
        noise=(
            _summarize("sigma", "observation", site_samples["sigma"])
            if "sigma" in site_samples
            else None
        ),
        noise_proportional=(
            _summarize(
                "sigma_proportional", "observation", site_samples["sigma_proportional"]
            )
            if "sigma_proportional" in site_samples
            else None
        ),
        noise_by_output={
            output: _summarize(site, output, site_samples[site])
            for output, site in layout.noise_site_by_output.items()
            if site in site_samples
        },
        noise_proportional_by_output={
            output: _summarize(site, output, site_samples[site])
            for output, site in layout.proportional_noise_site_by_output.items()
            if site in site_samples
        },
        hierarchy_coordinates=_hierarchy_coordinates(
            model, dataset, effects, slices=layout.slices
        ),
        joint_diagnostics=joint.summary,
        r_hat=diagnostics.r_hat,
        ess=diagnostics.bulk_ess,
        tail_ess=diagnostics.tail_ess,
        mcse_mean=diagnostics.mcse_mean,
        divergences=divergences,
        sampler=sampler_kind,
        acceptance_rate=(
            tuple(float(np.mean(chain)) for chain in acceptance)
            if acceptance is not None
            else None
        ),
        adapted_step_size=run.adapted_step_size,
        max_tree_depth_saturations=saturations,
        kernel_frozen_before_retained=True,
        health=health,
        event_occupancy=occupancy or {},
        event_occupancy_evidence=occupancy_evidence,
        noise_scale_source=(
            "declared_fixed" if isinstance(noise, int | float) else dataset.sigma_source
        ),
        noise_scale_by_output=dataset.sigma_by_output,
        chain_method="sequential" if workers == 1 else "spawn_processes",
        sample_stats=run.sample_stats,
        log_likelihood=(
            {"observed": log_likelihood} if log_likelihood is not None else None
        ),
        solver_failures=sum(run.solver_failures)
        + (sum(mass_selection.solver_failures) if mass_selection is not None else 0),
        solver_failure_rate=(
            (
                sum(run.solver_failures)
                + (
                    sum(mass_selection.solver_failures)
                    if mass_selection is not None
                    else 0
                )
            )
            / sampling_solve_attempts
            if sampling_solve_attempts
            else 0.0
        ),
        logdensity_evaluations=(
            None
            if joint_adaptation
            else tuple(
                value
                + gradient
                + (
                    mass_selection.value_evaluations[index]
                    + mass_selection.gradient_evaluations[index]
                    if mass_selection is not None
                    else 0
                )
                for index, (value, gradient) in enumerate(
                    zip(run.value_evaluations, run.gradient_evaluations, strict=True)
                )
            )
        ),
        sampling_seconds=run.elapsed_seconds
        + (mass_selection.pilot_seconds if mass_selection is not None else 0.0),
        bulk_ess_per_second=_ess_per_second(
            diagnostics.bulk_ess,
            run.elapsed_seconds
            + (mass_selection.pilot_seconds if mass_selection is not None else 0.0),
        ),
        tail_ess_per_second=_ess_per_second(
            diagnostics.tail_ess,
            run.elapsed_seconds
            + (mass_selection.pilot_seconds if mass_selection is not None else 0.0),
        ),
        target_preparation={
            **worker_metadata,
            "gradient": "lsoda_forward_sensitivity",
            "artifact_identity": artifact_identity,
            "rtol": solver_options.rtol,
            "atol": target.native.atol,
            "sensitivity_rtol": target.native.sensitivity_rtol,
            "sensitivity_atol": target.native.sensitivity_atol,
            "native_numerics": (
                task.native_numerics.to_json()
                if task.native_numerics is not None
                else None
            ),
            "sensitivity_linear_solver": solver_options.sensitivity_linear_solver,
            "dense_mass": selected_dense_mass,
            "auto_mass": auto_mass,
            "mass_selection": (
                mass_selection.to_json() if mass_selection is not None else None
            ),
            "joint_adaptation": joint_adaptation,
            "num_steps": num_steps if sampler_kind == "hmc" else None,
            "min_steps": min_steps if sampler_kind == "random_hmc" else None,
            "max_steps": max_steps if sampler_kind == "random_hmc" else None,
            "trajectory_length": (
                NativeHmcKernel(
                    num_steps, trajectory_length, step_size
                ).effective_trajectory_length
                if sampler_kind == "hmc"
                else None
            ),
            "initial_step_size": (
                step_size if sampler_kind in {"hmc", "random_hmc"} else None
            ),
            "hamiltonian_density": "forward_sensitivity",
            "total_logdensity_evaluations": sum(run.value_evaluations)
            + sum(run.gradient_evaluations)
            + (
                sum(mass_selection.value_evaluations)
                + sum(mass_selection.gradient_evaluations)
                if mass_selection is not None
                else 0
            ),
            "evaluation_count_scope": run.evaluation_count_scope,
            "setup_seconds": setup_seconds,
            "coordinate_names": {
                f"q[{coordinate}]": (
                    name
                    if site.stop - site.start == 1
                    else f"{name}[{coordinate - site.start}]"
                )
                for name, site in layout.slices.items()
                for coordinate in range(site.start, site.stop)
            },
        },
        inference=inference,
        seed_streams=(
            {
                "root": seed,
                "pilot": mass_selection.pilot_seed,
                "chains": mass_selection.sampling_seed,
            }
            if mass_selection is not None
            else {"chains": seed}
        ),
        precision_checkpoints=tuple(
            checkpoint.to_json() for checkpoint in run.checkpoints
        ),
        precision_draw_cap=max_draws,
        precision_stop_reason=precision_stop_reason(run.samples.shape[1], max_draws),
    )


@dataclass(frozen=True, slots=True)
class _NativeOdeWorkerSpec:
    rtol: float
    atol: float | tuple[float, ...]
    sensitivity_rtol: float | None
    sensitivity_atol: float | tuple[float, ...] | None
    max_num_steps: int
    max_step: float | None
    forward_sensitivities: bool
    state_jacobian: str
    output_mode: str
    sensitivity_parameter_ids: tuple[str, ...] | None
    sensitivity_linear_solver: str
    artifact_cache_root: Path | None = None
    compiler: NativeCompilerChoice | None = None


@dataclass(frozen=True, slots=True)
class _RandomWalkChainFitRequest:
    task_bytes: bytes
    index: int
    start: np.ndarray
    stream: np.random.SeedSequence
    draws: int
    tune: int
    seed: int
    proposal_scale: float
    target_accept_prob: float
    adaptation_rate: float
    adapt_covariance: bool
    inference: ResolvedInferenceProfile
    coordinated_location_shifts: bool
    coordinated_scale_shifts: bool
    centered_effects: bool
    use_prepared_rhs: bool
    use_prepared_target: bool
    optimize_target: bool
    compile_target: bool
    retain_log_likelihood: bool
    native_ode: _NativeOdeWorkerSpec | None
    continue_from: RandomWalkRun | None


@dataclass(frozen=True, slots=True)
class _RandomWalkChainFitOutput:
    run: RandomWalkRun
    log_likelihood: np.ndarray | None
    target_preparation: Mapping[str, object]
    process_id: int = 0
    cpu_seconds: float = 0.0


def _run_random_walk_fit_chain(
    request: _RandomWalkChainFitRequest,
) -> tuple[int, _RandomWalkChainFitOutput]:
    import cloudpickle

    started = process_time()
    task = cloudpickle.loads(request.task_bytes)
    if not isinstance(task, PreparedEstimationTask):
        raise TypeError("random-walk worker received an invalid prepared task")
    from kinedym.backends.native_ode import NativeOdeModel

    def sample(
        native: NativeOdeModel | None,
    ) -> HierarchicalEstimateResult | _RandomWalkChainFitOutput:
        return _estimate_random_walk(
            task.model,
            task.dataset,
            task.effects,
            task.solver_options,
            draws=request.draws,
            tune=request.tune,
            chains=1,
            workers=1,
            seed=request.seed,
            proposal_scale=request.proposal_scale,
            target_accept_prob=request.target_accept_prob,
            adaptation_rate=request.adaptation_rate,
            adapt_covariance=request.adapt_covariance,
            initialize_from_map=False,
            noise=task.noise,
            error_model=task.error_model,
            noise_proportional=task.noise_proportional,
            inference=request.inference,
            coordinated_location_shifts=request.coordinated_location_shifts,
            coordinated_scale_shifts=request.coordinated_scale_shifts,
            centered_effects=request.centered_effects,
            use_prepared_rhs=request.use_prepared_rhs,
            use_prepared_target=request.use_prepared_target,
            optimize_target=request.optimize_target,
            compile_target=request.compile_target,
            native_model=native,
            max_draws=None,
            retain_log_likelihood=request.retain_log_likelihood,
            _worker_initial_positions=(
                request.start[None, :] if request.continue_from is None else None
            ),
            _worker_chain_streams=(
                (request.stream,) if request.continue_from is None else None
            ),
            _worker_continue_from=request.continue_from,
            _return_raw=True,
        )

    if request.native_ode is None:
        result = sample(None)
    else:
        from kinedym.backends.numeric_plan import build_numeric_plan

        options = request.native_ode
        with NativeOdeModel(
            task.model,
            build_numeric_plan(
                task.model, allow_scheduled_jumps=True, allow_root_events=True
            ),
            rtol=options.rtol,
            atol=options.atol,
            sensitivity_rtol=options.sensitivity_rtol,
            sensitivity_atol=options.sensitivity_atol,
            max_num_steps=options.max_num_steps,
            max_step=options.max_step,
            forward_sensitivities=options.forward_sensitivities,
            state_jacobian=options.state_jacobian,
            output_mode=options.output_mode,
            sensitivity_parameter_ids=options.sensitivity_parameter_ids,
            sensitivity_linear_solver=options.sensitivity_linear_solver,
            cache_root=options.artifact_cache_root,
            compiler=options.compiler,
        ) as native:
            result = sample(native)
    if not isinstance(result, _RandomWalkChainFitOutput):
        raise RuntimeError("random-walk worker did not return raw chain output")
    return request.index, replace(
        result,
        process_id=os.getpid(),
        cpu_seconds=process_time() - started,
    )


def _estimate_random_walk(
    model: ModelIR,
    dataset: HierarchicalDataset,
    effects: Sequence[RandomEffectSpec],
    solver_options: Any,
    *,
    draws: int,
    tune: int,
    chains: int,
    workers: int,
    seed: int,
    proposal_scale: float,
    target_accept_prob: float,
    adaptation_rate: float,
    adapt_covariance: bool,
    initialize_from_map: bool,
    noise: PriorSpec | float | None,
    error_model: ErrorModelKind,
    noise_proportional: PriorSpec | float | None,
    inference: ResolvedInferenceProfile,
    coordinated_location_shifts: bool = False,
    coordinated_scale_shifts: bool = False,
    centered_effects: bool = False,
    use_prepared_rhs: bool = False,
    use_prepared_target: bool = True,
    optimize_target: bool = True,
    compile_target: bool = False,
    native_model: Any | None = None,
    max_draws: int | None = None,
    convergence_rhat_max: float = 1.01,
    convergence_ess_min: float = 400.0,
    convergence_tail_ess_min: float = 400.0,
    convergence_mcse_sd_max: float = 0.05,
    retain_log_likelihood: bool = True,
    _worker_initial_positions: np.ndarray | None = None,
    _worker_chain_streams: tuple[np.random.SeedSequence, ...] | None = None,
    _worker_continue_from: RandomWalkRun | None = None,
    _return_raw: bool = False,
    checkpoint_state: RandomWalkRun | NativeNutsRun | None = None,
    checkpoint_every: int | None = None,
    checkpoint_callback: Callable[[RandomWalkRun | NativeNutsRun], None] | None = None,
) -> HierarchicalEstimateResult | _RandomWalkChainFitOutput:
    from kinedym.sampling import RandomWalkRun, run_random_walk_metropolis

    if checkpoint_every is not None and (
        checkpoint_state is not None and not isinstance(checkpoint_state, RandomWalkRun)
    ):
        raise ValueError("random-walk task checkpoint has the wrong sampler state")

    native_ode_spec: _NativeOdeWorkerSpec | None = None
    if workers > 1 and native_model is not None:
        from kinedym.backends.native_ode import NativeOdeModel

        if not isinstance(native_model, NativeOdeModel):
            raise ValueError("parallel random walk requires a native ODE model")
        native_ode_spec = _NativeOdeWorkerSpec(
            artifact_cache_root=native_model.share_compilation_cache(),
            compiler=native_model.compiler_spec.choice,
            rtol=native_model.rtol,
            atol=native_model.atol,
            sensitivity_rtol=(
                native_model.sensitivity_rtol
                if native_model.forward_sensitivities
                else None
            ),
            sensitivity_atol=(
                native_model.sensitivity_atol
                if native_model.forward_sensitivities
                else None
            ),
            max_num_steps=native_model.max_num_steps,
            max_step=native_model.max_step,
            forward_sensitivities=native_model.forward_sensitivities,
            state_jacobian=native_model.state_jacobian_requested,
            output_mode=native_model.output_mode,
            sensitivity_parameter_ids=(
                native_model.sensitivity_parameter_ids
                if native_model.forward_sensitivities
                else None
            ),
            sensitivity_linear_solver=native_model.sensitivity_linear_solver,
        )

    initialization_stream, chains_stream, predictive_stream = np.random.SeedSequence(
        seed
    ).spawn(3)
    seed_streams = {
        "initialization": int(initialization_stream.generate_state(1)[0]),
        "chains": int(chains_stream.generate_state(1)[0]),
        "predictive": int(predictive_stream.generate_state(1)[0]),
    }

    if max_draws is not None:
        if max_draws < draws:
            raise ValueError("max_draws must be at least draws (the round size)")
        if coordinated_location_shifts:
            raise ValueError(
                "max_draws (adaptive stopping) does not yet support "
                "coordinated_location_shifts"
            )
    if coordinated_scale_shifts and (
        max_draws is not None
        or checkpoint_every is not None
        or checkpoint_state is not None
    ):
        raise ValueError(
            "coordinated scale shifts require a fixed-budget fit without checkpoints"
        )

    numeric_plan = None
    if use_prepared_rhs:
        from kinedym.backends.numeric_plan import build_prepared_rhs_plan

        numeric_plan = build_prepared_rhs_plan(
            model,
            allow_scheduled_jumps=native_model is not None,
        )

    _validate_effect_support(effects)

    def _unsupported_for_experimental_moves() -> bool:
        return any(
            effect.mu_prior is None
            or effect.mu_prior.support != "positive"
            or not effect.levels
            or any(
                not level.conditional_on_parent
                or level.parent_parameter is not None
                or level.variability_parameter is not None
                or level.conditional is not None
                for level in effect.levels
            )
            for effect in effects
        )

    if coordinated_location_shifts and _unsupported_for_experimental_moves():
        raise ValueError(
            "coordinated location shifts require positive additive hierarchies "
            "without cross-parameter dependencies"
        )
    if coordinated_scale_shifts and (
        centered_effects or not effects or _unsupported_for_experimental_moves()
    ):
        raise ValueError(
            "coordinated scale shifts require positive additive noncentered "
            "hierarchies without cross-parameter dependencies"
        )
    if centered_effects and _unsupported_for_experimental_moves():
        raise ValueError(
            "centered_effects requires positive additive hierarchies "
            "without cross-parameter dependencies"
        )
    if centered_effects and coordinated_location_shifts:
        # HierarchyLocationShift.propose compensates eta by delta/omega, which
        # is only a likelihood-preserving move for non-centered eta (a
        # standardized offset). In centered coordinates eta *is* the group's
        # log-value, so that compensation has the wrong sign and the wrong
        # scale; combining the two would silently sample the wrong density.
        raise ValueError(
            "centered_effects and coordinated_location_shifts cannot be "
            "combined: the location shift's compensation is only valid for "
            "non-centered eta"
        )
    layout = _build_target_layout(
        effects,
        dataset,
        noise=noise,
        noise_proportional=noise_proportional,
        error_model=error_model,
        centered_effects=centered_effects,
    )
    prepared_inputs = None
    preparation_started = perf_counter()
    if use_prepared_target:
        from kinedym.prepared_target import PreparedTargetInputs

        prepared_inputs = PreparedTargetInputs(
            model,
            dataset,
            effects,
            layout,
            solver_options,
            native_model=native_model,
            numeric_plan=numeric_plan,
            fast_densities=optimize_target,
        )
        model, dataset, effects, layout = (
            prepared_inputs.model,
            prepared_inputs.dataset,
            prepared_inputs.effects,
            prepared_inputs.layout,
        )
    from kinedym.target_cache import GroupTargetCache

    target_cache: Any = (
        GroupTargetCache(prepared_inputs)
        if prepared_inputs is not None and optimize_target
        else None
    )
    compiled_target = None
    compiled_fallback = None
    compiled_artifact = None
    if compile_target:
        from kinedym.backends.compiled_target import CompiledTarget
        from kinedym.backends.target_codegen import UnsupportedTargetError

        if prepared_inputs is None or not optimize_target:
            compiled_fallback = "compiled target requires prepared optimized inputs"
        elif centered_effects:
            compiled_fallback = "centered hierarchy coordinates"
        else:
            try:
                compiled_target = CompiledTarget(prepared_inputs)
            except UnsupportedTargetError as error:
                compiled_fallback = str(error)
            else:
                target_cache = compiled_target
                compiled_artifact = compiled_target.artifact_manifest()
    preparation_seconds = perf_counter() - preparation_started
    positive_sites = layout.positive_sites
    real_sites = layout.real_sites
    eta_sites = layout.eta_sites
    slices = layout.slices
    positive_coordinate_indices = _positive_coordinate_indices(layout)
    initial = layout.initial
    ancestor_maps = layout.ancestor_maps
    finest_groups = layout.finest_groups
    factors_by_name = layout.factors_by_name
    coordinate_invalidations = layout.coordinate_invalidations
    fixed_sigma = layout.fixed_sigma
    fixed_sigma_prop = layout.fixed_sigma_prop
    discrete_error = layout.discrete_error
    output_noise_scales = layout.output_noise_scales
    observation_output_index = layout.observation_output_index
    model_evaluation_count = 0
    model_cache_hit_count = 0
    logdensity_evaluation_count = 0
    solver_failure_count = 0
    sampling_cache_enabled = False
    committed_position: np.ndarray | None = None
    committed_predictions: np.ndarray | None = None
    pending_position: np.ndarray | None = None
    pending_predictions: np.ndarray | None = None
    retained_log_likelihood_batches = (
        [np.empty((chains, draws, len(dataset.observations)), dtype=float)]
        if retain_log_likelihood and checkpoint_every is None
        else None
    )

    def predict_group(
        group: int, parameters_by_effect: Mapping[str, np.ndarray]
    ) -> np.ndarray:
        nonlocal model_evaluation_count
        model_evaluation_count += 1
        if prepared_inputs is not None:
            if target_cache is not None and sampling_cache_enabled:
                return prepared_inputs.predict_group_local(group, parameters_by_effect)
            return prepared_inputs.predict_group(group, parameters_by_effect)
        active_parameters = {
            **{
                name: float(values[group])
                for name, values in _model_parameter_values(
                    parameters_by_effect, effects
                ).items()
            },
            **{
                name: float(values[group])
                for name, values in dataset.covariates.items()
            },
        }
        if native_model is not None:
            from kinedym.backends.native_ode import dataset_predictions
            from kinedym.backends.scipy import parameter_environment

            return dataset_predictions(
                native_model,
                dataset,
                parameter_environment(model, active_parameters),
            )
        return _native_predictions(
            model,
            dataset,
            active_parameters,
            solver_options,
            numeric_plan,
        )

    def positive_values_at(position: np.ndarray) -> dict[str, float]:
        return {
            name: float(np.exp(position[slices[name]][0])) for name, _ in positive_sites
        }

    def real_values_at(position: np.ndarray) -> dict[str, float]:
        return {name: float(position[slices[name]][0]) for name, _ in real_sites}

    def pointwise_likelihood_at(
        position: np.ndarray,
        predictions: np.ndarray,
        parameters: Mapping[str, np.ndarray],
    ) -> np.ndarray | None:
        positive_values = positive_values_at(position)
        if prepared_inputs is not None:
            return prepared_inputs.pointwise(positive_values, predictions, parameters)
        expected = predictions[
            dataset.individual_of_observation,
            dataset.time_index_of_observation,
            observation_output_index,
        ]
        sigma_base = (
            fixed_sigma
            if fixed_sigma is not None
            else positive_values.get("sigma", 1.0)
        )
        sigma_prop_base = (
            fixed_sigma_prop
            if fixed_sigma_prop is not None
            else positive_values.get("sigma_proportional", 0.0)
        )
        sigma_by_output = np.where(
            np.isfinite(layout.fixed_noise_by_output),
            layout.fixed_noise_by_output,
            sigma_base * output_noise_scales,
        )
        sigma_prop_by_output = np.where(
            np.isfinite(layout.fixed_noise_proportional_by_output),
            layout.fixed_noise_proportional_by_output,
            sigma_prop_base * layout.output_proportional_noise_scales,
        )
        for index, output in enumerate(layout.observed_outputs):
            if output in layout.noise_site_by_output:
                sigma_by_output[index] = positive_values[
                    layout.noise_site_by_output[output]
                ]
            if output in layout.proportional_noise_site_by_output:
                sigma_prop_by_output[index] = positive_values[
                    layout.proportional_noise_site_by_output[output]
                ]
        pointwise = _native_pointwise_log_likelihood_by_output(
            np.asarray(dataset.observations),
            expected,
            observation_output_index,
            {
                index: dataset.likelihood_by_output.get(
                    output, LikelihoodIR(ErrorModelIR(kind=error_model))
                ).error_model.kind
                for index, output in enumerate(layout.observed_outputs)
            },
            sigma_by_output,
            sigma_prop_by_output,
            dataset.trials,
        )
        return apply_sampled_noise(
            dataset,
            parameters,
            expected,
            observation_output_index,
            pointwise,
            predictions,
        )

    def logdensity(
        position: np.ndarray, *, centered_coordinates: bool = centered_effects
    ) -> float:
        nonlocal committed_position
        nonlocal committed_predictions
        nonlocal logdensity_evaluation_count
        nonlocal model_cache_hit_count
        nonlocal pending_position
        nonlocal pending_predictions
        nonlocal solver_failure_count
        nonlocal model_evaluation_count
        logdensity_evaluation_count += 1
        if compiled_target is not None and sampling_cache_enabled:
            from kinedym.backends.native_ode import NativeOdeNumericalError

            try:
                density = compiled_target.evaluate(position)
                if np.isfinite(density) and compiled_target.position is None:
                    compiled_target.commit(position)
                return density
            except NativeOdeNumericalError:
                solver_failure_count += 1
                return -np.inf
            finally:
                model_evaluation_count += compiled_target.last_model_evaluations
                if compiled_target.status in (0, 2):
                    model_cache_hit_count += (
                        finest_groups - compiled_target.last_model_evaluations
                    )
        pending_position = None
        pending_predictions = None
        if target_cache is not None:
            target_cache.discard()
        positive_values = positive_values_at(position)
        real_values = real_values_at(position)
        log_prior = sum(
            (
                prepared_inputs.prior_kernels[name](positive_values[name])
                if prepared_inputs is not None and prepared_inputs.fast_densities
                else _positive_prior_logpdf(positive_values[name], spec)
            )
            + float(position[slices[name]][0])
            for name, spec in positive_sites
        )
        log_prior += sum(
            (
                prepared_inputs.prior_kernels[name](real_values[name])
                if prepared_inputs is not None and prepared_inputs.fast_densities
                else _prior_logpdf(real_values[name], spec)
            )
            for name, spec in real_sites
        )
        if not centered_coordinates:
            log_prior -= 0.5 * sum(
                float(np.sum(position[slices[name]] ** 2))
                for name, _ in eta_sites
                if layout.conditional_plan is None
                or name not in layout.conditional_plan.explicit_sites
            )
        if not np.isfinite(log_prior):
            return -np.inf
        parameters_by_effect: dict[str, np.ndarray] = {}
        population_values = {
            effect.parameter: (
                real_values[f"{effect.parameter}_mu"]
                if effect.mu_prior.support == "real"
                else positive_values[f"{effect.parameter}_mu"]
            )
            for effect in effects
            if effect.mu_prior is not None
        }
        if layout.conditional_plan is not None:
            parameters_by_effect, conditional_density, _ = _evaluate_conditional_plan(
                layout.conditional_plan,
                population_values,
                {
                    **positive_values,
                    **{name: position[slices[name]] for name, _ in eta_sites},
                },
                dataset.finest_factor.name,
            )
            log_prior += float(conditional_density)
        for effect in () if layout.conditional_plan is not None else effects:
            omega_values = {
                level.factor: positive_values[
                    f"{effect.parameter}_omega_{level.factor}"
                ]
                for level in effect.levels
                if level.variability_parameter is None
            }
            eta_values = {
                level.factor: position[slices[f"{effect.parameter}_eta_{level.factor}"]]
                for level in effect.levels
            }
            if centered_coordinates:
                values, effect_log_prior = assemble_centered_hierarchical_values(
                    population_values[effect.parameter],
                    effect,
                    omega_values,
                    eta_values,
                    factors_by_name,
                )
                parameters_by_effect[effect.parameter] = values
                log_prior += float(effect_log_prior)
            else:
                parameters_by_effect[effect.parameter] = assemble_hierarchical_values(
                    population_values[effect.parameter],
                    effect,
                    omega_values,
                    eta_values,
                    ancestor_maps,
                    finest_groups,
                    population_values,
                )
        if not np.isfinite(log_prior):
            return -np.inf
        try:
            if target_cache is not None and sampling_cache_enabled:
                likelihood = target_cache.evaluate(
                    position, positive_values, parameters_by_effect, predict_group
                )
                model_cache_hit_count += (
                    finest_groups - target_cache.last_model_evaluations
                )
                if (
                    np.isfinite(log_prior + likelihood)
                    and target_cache.position is None
                ):
                    target_cache.commit(position)
                return log_prior + likelihood if np.isfinite(likelihood) else -np.inf
            if (
                sampling_cache_enabled
                and committed_position is not None
                and committed_predictions is not None
            ):
                changed = np.flatnonzero(position != committed_position)
                invalidated = frozenset(
                    group
                    for coordinate in changed
                    for group in coordinate_invalidations[int(coordinate)]
                )
                predictions = committed_predictions.copy()
                for group in invalidated:
                    predictions[group] = predict_group(group, parameters_by_effect)
                model_cache_hit_count += finest_groups - len(invalidated)
                pending_position = position.copy()
                pending_predictions = predictions
            else:
                predictions = np.stack(
                    [
                        predict_group(group, parameters_by_effect)
                        for group in range(finest_groups)
                    ]
                )
                if sampling_cache_enabled:
                    committed_position = position.copy()
                    committed_predictions = predictions
            pointwise = pointwise_likelihood_at(
                position, predictions, parameters_by_effect
            )
            likelihood = float(np.sum(pointwise)) if pointwise is not None else -np.inf
        except (ArithmeticError, FloatingPointError, RuntimeError):
            # Solver failures and floating-point domain errors make this
            # proposal infeasible. Deliberately do not catch ValueError:
            # structural/model-authoring mistakes must surface rather than be
            # silently reclassified as an ordinary rejected proposal.
            solver_failure_count += 1
            return -np.inf
        return log_prior + likelihood if np.isfinite(likelihood) else -np.inf

    def start_chain(_position: np.ndarray) -> None:
        if target_cache is not None:
            target_cache.reset()
        nonlocal committed_position
        nonlocal committed_predictions
        nonlocal pending_position
        nonlocal pending_predictions
        committed_position = None
        committed_predictions = None
        pending_position = None
        pending_predictions = None

    def observe_proposal(proposal: np.ndarray, accepted: bool) -> None:
        if target_cache is not None:
            if accepted:
                target_cache.commit(proposal)
            else:
                target_cache.discard()
            return
        nonlocal committed_position
        nonlocal committed_predictions
        nonlocal pending_position
        nonlocal pending_predictions
        if (
            accepted
            and pending_position is not None
            and pending_predictions is not None
            and np.array_equal(proposal, pending_position)
        ):
            committed_position = pending_position
            committed_predictions = pending_predictions
        pending_position = None
        pending_predictions = None

    def record_retained(chain: int, draw: int, position: np.ndarray) -> None:
        if retained_log_likelihood_batches is None:
            return
        round_index, local_draw = divmod(draw, draws)
        if round_index == len(retained_log_likelihood_batches):
            capacity = (max_draws if max_draws is not None else draws) - draw
            retained_log_likelihood_batches.append(
                np.empty(
                    (chains, min(draws, capacity), len(dataset.observations)),
                    dtype=float,
                )
            )
        retained_log_likelihood = retained_log_likelihood_batches[round_index]
        if target_cache is not None:
            if target_cache.position is None or not np.array_equal(
                position, target_cache.position
            ):
                raise RuntimeError(
                    "retained position differs from accepted target cache"
                )
            retained_log_likelihood[chain, local_draw] = target_cache.pointwise_values()
            return
        if committed_predictions is None:
            raise RuntimeError("retained random-walk state has no model predictions")
        if dataset.sampled_noise_by_output:
            pointwise = evaluate_target(
                model,
                dataset,
                effects,
                layout,
                position,
                solver_options,
                numeric_plan=numeric_plan,
                centered_effects=centered_effects,
                native_model=native_model,
            ).pointwise_log_likelihood
        else:
            pointwise = pointwise_likelihood_at(position, committed_predictions, {})
        if pointwise is None:
            raise RuntimeError("retained random-walk state has invalid likelihood")
        retained_log_likelihood[chain, local_draw] = pointwise

    initial_positions = _worker_initial_positions
    if initial_positions is not None and (
        initialize_from_map or initial_positions.shape != (chains, len(initial))
    ):
        raise ValueError("worker initial positions conflict with MAP or target shape")
    initialization = None
    if initialize_from_map and checkpoint_state is None:
        from scipy.optimize import minimize

        initialization_model_evaluations = model_evaluation_count
        initialization_logdensity_evaluations = logdensity_evaluation_count

        # A centered density can have an infinite mode at omega -> 0 when
        # group values coincide. Optimize and disperse starts in non-centered
        # coordinates, then transform them; never optimize that singular mode.
        map_initial = initial.copy()
        if centered_effects:
            for name, _ in eta_sites:
                map_initial[slices[name]] = 0.0

        # A prior's center need not have finite likelihood (for example a
        # probit intercept can saturate every Binomial probability at one).
        # A constant penalty there gives L-BFGS-B a zero numerical gradient.
        # Find a feasible point before local optimization, without altering
        # the target or consuming any retained-chain random numbers.
        starts_rng = np.random.default_rng(initialization_stream)
        initialization_started = perf_counter()
        feasible_attempts = 0
        if not np.isfinite(logdensity(map_initial, centered_coordinates=False)):
            for attempt in range(1, 1025):
                candidate = map_initial.copy()
                for name, prior in (*positive_sites, *real_sites):
                    quantile = float(starts_rng.uniform(1e-6, 1 - 1e-6))
                    value = float(_prior_scipy_distribution(prior).ppf(quantile))
                    candidate[slices[name]] = (
                        np.log(value) if prior.support == "positive" else value
                    )
                if np.all(np.isfinite(candidate)) and np.isfinite(
                    logdensity(candidate, centered_coordinates=False)
                ):
                    map_initial = candidate
                    feasible_attempts = attempt
                    break
            else:
                raise ValueError(
                    "MAP initialization could not find a finite likelihood "
                    "after 1024 population-prior draws; check the model, "
                    "observations, and prior support"
                )

        def objective(position: np.ndarray) -> float:
            value = logdensity(position, centered_coordinates=False)
            return -value if np.isfinite(value) else 1e100

        gradient_source = "finite_difference"

        optimization = minimize(
            objective,
            map_initial,
            method="L-BFGS-B",
            options={"maxiter": 100, "ftol": 1e-8, "gtol": 1e-5},
        )
        map_position = (
            np.asarray(optimization.x, dtype=float)
            if optimization.success
            and np.isfinite(optimization.fun)
            and np.all(np.isfinite(optimization.x))
            and np.isfinite(logdensity(optimization.x, centered_coordinates=False))
            else map_initial
        )
        initial_positions = np.tile(map_position, (chains, 1))
        initial_positions += starts_rng.normal(
            0.0, max(proposal_scale, 0.02), size=initial_positions.shape
        )
        if centered_effects:
            initial_positions = np.array(
                [
                    _center_native_initial_position(x, effects, slices, factors_by_name)
                    for x in initial_positions
                ]
            )
            map_position = _center_native_initial_position(
                map_position, effects, slices, factors_by_name
            )
        for chain in range(chains):
            if not np.isfinite(logdensity(initial_positions[chain])):
                initial_positions[chain] = map_position
        initialization = InitializationDiagnostics(
            method="L-BFGS-B",
            success=bool(optimization.success),
            status=int(optimization.status),
            message=(
                "Non-centered MAP; transformed starts. " if centered_effects else ""
            )
            + (
                f"Finite start found after {feasible_attempts} population-prior draws. "
                if feasible_attempts
                else ""
            )
            + str(optimization.message),
            objective_evaluations=int(optimization.nfev),
            logdensity_evaluations=(
                logdensity_evaluation_count - initialization_logdensity_evaluations
            ),
            model_evaluations=(
                model_evaluation_count - initialization_model_evaluations
            ),
            elapsed_seconds=perf_counter() - initialization_started,
            gradient_source=gradient_source,
        )

    # One joint block for the "structural" (population-level) coordinates --
    # mu/omega/sigma for every effect -- so adapt_covariance can actually use
    # the correlations it estimates between them (e.g. clearance/volume).
    # Grouping them costs nothing extra in cache invalidation: each of these
    # coordinates already invalidates every finest-level group on its own
    # (see coordinate_invalidations above), so one joint move re-solves the
    # same set of groups a single structural coordinate's move would have --
    # previously each structural coordinate moved separately, so a full
    # sweep re-solved every group once per structural coordinate instead of
    # once for all of them together. Per-individual eta coordinates stay in
    # their own singleton blocks to preserve local cache invalidation.
    # Ancestor and descendant effects can remain strongly dependent in the
    # posterior; singleton blocking is a cost choice, not independence.
    structural_coordinates = tuple(
        coordinate
        for name, _ in (*positive_sites, *real_sites)
        for coordinate in range(slices[name].start, slices[name].stop)
    )
    eta_blocks = tuple(
        (coordinate,)
        for name, _ in eta_sites
        for coordinate in range(slices[name].start, slices[name].stop)
    )
    proposal_blocks = (
        (structural_coordinates, *eta_blocks) if structural_coordinates else eta_blocks
    )

    sampling_cache_enabled = True
    from kinedym.hierarchy_moves import HierarchyLocationShift, HierarchyScaleShift

    location_shifts = (
        tuple(
            HierarchyLocationShift(
                name=effect.parameter,
                location=slices[f"{effect.parameter}_mu"].start,
                log_scale=slices[
                    f"{effect.parameter}_omega_{effect.levels[0].factor}"
                ].start,
                effects=tuple(
                    range(
                        slices[
                            f"{effect.parameter}_eta_{effect.levels[0].factor}"
                        ].start,
                        slices[
                            f"{effect.parameter}_eta_{effect.levels[0].factor}"
                        ].stop,
                    )
                ),
            )
            for effect in effects
        )
        if coordinated_location_shifts
        else ()
    )
    scale_shifts = []
    ancestor_shifts = []
    if coordinated_scale_shifts:
        for effect in effects:
            for level in effect.levels:
                eta = slices[f"{effect.parameter}_eta_{level.factor}"]
                scale_shifts.append(
                    HierarchyScaleShift(
                        name=f"{effect.parameter}_omega_{level.factor}",
                        log_scale=slices[
                            f"{effect.parameter}_omega_{level.factor}"
                        ].start,
                        effects=tuple(range(eta.start, eta.stop)),
                    )
                )
            if coordinated_location_shifts:
                for parent, child in zip(
                    effect.levels, effect.levels[1:], strict=False
                ):
                    parents = _factor_ancestor_indices(
                        child.factor, parent.factor, factors_by_name
                    )
                    parent_eta = slices[f"{effect.parameter}_eta_{parent.factor}"]
                    child_eta = slices[f"{effect.parameter}_eta_{child.factor}"]
                    parent_scale = slices[
                        f"{effect.parameter}_omega_{parent.factor}"
                    ].start
                    child_scale = slices[
                        f"{effect.parameter}_omega_{child.factor}"
                    ].start
                    for group, coordinate in enumerate(
                        range(parent_eta.start, parent_eta.stop)
                    ):
                        children = tuple(
                            child_eta.start + int(index)
                            for index in np.flatnonzero(parents == group)
                        )
                        if children:
                            ancestor_shifts.append(
                                HierarchyLocationShift(
                                    name=f"{effect.parameter}_eta_{parent.factor}_{group}",
                                    location=coordinate,
                                    effects=children,
                                    log_scale=child_scale,
                                    location_log_scale=parent_scale,
                                )
                            )
    _common_run_kwargs: dict[str, Any] = {
        "target_accept_prob": target_accept_prob,
        "adaptation_rate": adaptation_rate,
        "proposal_blocks": proposal_blocks if adapt_covariance else None,
        "model_evaluation_count": lambda: model_evaluation_count,
        "model_cache_hit_count": lambda: model_cache_hit_count,
        "solver_failure_count": lambda: solver_failure_count,
        "chain_start": start_chain,
        "proposal_observer": observe_proposal,
        "retained_observer": (
            record_retained if retained_log_likelihood_batches is not None else None
        ),
        "location_shifts": (*location_shifts, *scale_shifts, *ancestor_shifts),
    }
    worker_metadata: dict[str, object] = {}
    try:
        if workers > 1:
            import cloudpickle

            from kinedym.chain_workers import map_chain_processes
            from kinedym.random_walk_process import _combine_runs, _single_chain_run

            task = PreparedEstimationTask(
                model=model,
                dataset=dataset,
                effects=tuple(effects),
                sampler="random_walk",
                solver_options=solver_options,
                noise=noise,
                noise_proportional=noise_proportional,
                error_model=error_model,
                sampler_options={},
            )
            task_bytes = cloudpickle.dumps(task)
            streams = np.random.SeedSequence(seed_streams["chains"]).spawn(chains)

            def dispatch_round(
                round_draws: int,
                round_tune: int,
                previous: RandomWalkRun | None,
            ) -> tuple[
                RandomWalkRun, np.ndarray | None, list[_RandomWalkChainFitOutput]
            ]:
                requests = [
                    _RandomWalkChainFitRequest(
                        task_bytes=task_bytes,
                        index=index,
                        start=(
                            initial_positions[index]
                            if initial_positions is not None
                            else initial
                        ),
                        stream=stream,
                        draws=round_draws,
                        tune=round_tune,
                        seed=seed_streams["chains"],
                        proposal_scale=proposal_scale,
                        target_accept_prob=target_accept_prob,
                        adaptation_rate=adaptation_rate,
                        adapt_covariance=adapt_covariance,
                        inference=inference,
                        coordinated_location_shifts=coordinated_location_shifts,
                        coordinated_scale_shifts=coordinated_scale_shifts,
                        centered_effects=centered_effects,
                        use_prepared_rhs=use_prepared_rhs,
                        use_prepared_target=use_prepared_target,
                        optimize_target=optimize_target,
                        compile_target=compile_target,
                        retain_log_likelihood=(
                            retain_log_likelihood and checkpoint_every is None
                        ),
                        native_ode=native_ode_spec,
                        continue_from=(
                            _single_chain_run(previous, index)
                            if previous is not None
                            else None
                        ),
                    )
                    for index, stream in enumerate(streams)
                ]
                sampling_started = perf_counter()
                results = map_chain_processes(
                    _run_random_walk_fit_chain, requests, workers=workers
                )
                if [index for index, _output in results] != list(range(chains)):
                    raise ValueError("random-walk worker chain order differs")
                outputs = [output for _index, output in results]
                if len({output.process_id for output in outputs}) != chains:
                    raise ValueError("random-walk chains did not use fresh processes")
                for output in outputs:
                    if (
                        output.target_preparation["compiled_fallback"]
                        != compiled_fallback
                    ):
                        raise ValueError(
                            "random-walk worker compilation policy differs"
                        )
                    if (
                        output.target_preparation["compiled_artifact"]
                        != compiled_artifact
                    ):
                        raise ValueError("random-walk worker compiled artifact differs")
                sampled = _combine_runs(
                    [output.run for output in outputs],
                    perf_counter() - sampling_started,
                )
                likelihoods = [output.log_likelihood for output in outputs]
                if retained_log_likelihood_batches is not None:
                    if any(value is None for value in likelihoods):
                        raise ValueError("random-walk worker likelihood is missing")
                    pointwise = np.concatenate(
                        [value for value in likelihoods if value is not None],
                        axis=0,
                    )
                else:
                    pointwise = None
                return sampled, pointwise, outputs

            checkpoint_run = (
                checkpoint_state
                if isinstance(checkpoint_state, RandomWalkRun)
                else None
            )
            total_draws = (
                0 if checkpoint_run is None else checkpoint_run.samples.shape[1]
            )
            budget = draws if max_draws is None else max_draws
            if total_draws > budget:
                raise ValueError("checkpoint exceeds requested draw count")
            round_size = draws if checkpoint_every is None else checkpoint_every
            all_outputs: list[_RandomWalkChainFitOutput] = []
            while total_draws < budget:
                if (
                    max_draws is not None
                    and checkpoint_run is not None
                    and consecutive_precision_met(checkpoint_run.precision_history)
                ):
                    break
                remaining = budget - total_draws
                next_draws = min(round_size, remaining)
                if remaining - next_draws == 1:
                    next_draws += 1
                next_run, pointwise, outputs = dispatch_round(
                    next_draws,
                    tune if checkpoint_run is None else 0,
                    checkpoint_run,
                )
                checkpoint_run = (
                    next_run
                    if checkpoint_run is None
                    else _merge_random_walk_runs(checkpoint_run, next_run)
                )
                if retained_log_likelihood_batches is not None:
                    if pointwise is None:
                        raise ValueError("random-walk worker likelihood is missing")
                    if all_outputs:
                        retained_log_likelihood_batches.append(pointwise)
                    else:
                        retained_log_likelihood_batches = [pointwise]
                all_outputs.extend(outputs)
                total_draws = checkpoint_run.samples.shape[1]
                if max_draws is not None:
                    checkpoint_run = replace(
                        checkpoint_run,
                        precision_history=(
                            *checkpoint_run.precision_history,
                            PrecisionDecision(
                                total_draws,
                                _random_walk_coordinate_converged(
                                    checkpoint_run.samples,
                                    positive_coordinate_indices=positive_coordinate_indices,
                                    rhat_max=convergence_rhat_max,
                                    ess_min=convergence_ess_min,
                                    tail_ess_min=convergence_tail_ess_min,
                                    mcse_sd_max=convergence_mcse_sd_max,
                                ),
                            ),
                        ),
                    )
                if checkpoint_every is not None:
                    if checkpoint_callback is None:
                        raise RuntimeError("checkpoint callback is missing")
                    checkpoint_run = replace(
                        checkpoint_run,
                        precision_draw_cap=max_draws,
                        precision_stop_reason=(
                            precision_stop_reason(total_draws, max_draws)
                            if total_draws >= budget
                            or consecutive_precision_met(
                                checkpoint_run.precision_history
                            )
                            else None
                        ),
                    )
                    checkpoint_callback(checkpoint_run)
            if checkpoint_run is None:
                raise RuntimeError("random-walk worker produced no draws")
            run = checkpoint_run
            process_ids = tuple(output.process_id for output in all_outputs)
            worker_metadata = {
                "workers": workers,
                "worker_telemetry_scope": "current_invocation",
                "worker_process_ids": process_ids,
                "worker_chain_cpu_seconds": tuple(
                    output.cpu_seconds for output in all_outputs
                ),
                "worker_target_preparation": tuple(
                    output.target_preparation for output in all_outputs
                ),
            }
            for metric in (
                "likelihood_kernel_calls",
                "likelihood_observations",
                "likelihood_blocks",
            ):
                values = [output.target_preparation[metric] for output in all_outputs]
                if all(isinstance(value, int) for value in values):
                    worker_metadata[metric] = sum(
                        value for value in values if isinstance(value, int)
                    )
                elif all(value is None for value in values):
                    worker_metadata[metric] = None
                else:
                    raise ValueError(f"random-walk worker {metric} differs")
        elif max_draws is not None and checkpoint_every is None:
            run = _run_random_walk_until_converged(
                logdensity,
                initial,
                draws=draws,
                tune=tune,
                chains=chains,
                seed=seed_streams["chains"],
                proposal_scale=proposal_scale,
                adapt_covariance=adapt_covariance,
                initial_positions=initial_positions,
                max_draws=max_draws,
                positive_coordinate_indices=positive_coordinate_indices,
                rhat_max=convergence_rhat_max,
                ess_min=convergence_ess_min,
                tail_ess_min=convergence_tail_ess_min,
                mcse_sd_max=convergence_mcse_sd_max,
                **_common_run_kwargs,
            )
        elif checkpoint_every is not None:
            checkpoint_run = (
                checkpoint_state
                if isinstance(checkpoint_state, RandomWalkRun)
                else None
            )
            completed = 0 if checkpoint_run is None else checkpoint_run.samples.shape[1]
            budget = draws if max_draws is None else max_draws
            if completed > budget:
                raise ValueError("checkpoint exceeds requested draw count")
            while completed < budget and not (
                max_draws is not None
                and checkpoint_run is not None
                and consecutive_precision_met(checkpoint_run.precision_history)
            ):
                remaining = budget - completed
                next_draws = min(checkpoint_every, remaining)
                if remaining - next_draws == 1:
                    next_draws += 1
                current = run_random_walk_metropolis(
                    logdensity,
                    initial,
                    draws=next_draws,
                    tune=tune if checkpoint_run is None else 0,
                    chains=chains,
                    seed=seed_streams["chains"],
                    proposal_scale=proposal_scale,
                    adapt_covariance=adapt_covariance,
                    initial_positions=(
                        initial_positions if checkpoint_run is None else None
                    ),
                    continue_from=checkpoint_run,
                    **_common_run_kwargs,
                )
                checkpoint_run = (
                    current
                    if checkpoint_run is None
                    else _merge_random_walk_runs(checkpoint_run, current)
                )
                completed = checkpoint_run.samples.shape[1]
                if max_draws is not None:
                    checkpoint_run = replace(
                        checkpoint_run,
                        precision_history=(
                            *checkpoint_run.precision_history,
                            PrecisionDecision(
                                completed,
                                _random_walk_coordinate_converged(
                                    checkpoint_run.samples,
                                    positive_coordinate_indices=positive_coordinate_indices,
                                    rhat_max=convergence_rhat_max,
                                    ess_min=convergence_ess_min,
                                    tail_ess_min=convergence_tail_ess_min,
                                    mcse_sd_max=convergence_mcse_sd_max,
                                ),
                            ),
                        ),
                    )
                if checkpoint_callback is None:
                    raise RuntimeError("checkpoint callback is missing")
                checkpoint_run = replace(
                    checkpoint_run,
                    precision_draw_cap=max_draws,
                    precision_stop_reason=(
                        precision_stop_reason(completed, max_draws)
                        if completed >= budget
                        or consecutive_precision_met(checkpoint_run.precision_history)
                        else None
                    ),
                )
                checkpoint_callback(checkpoint_run)
            if checkpoint_run is None:
                raise RuntimeError("random-walk checkpoint contains no draws")
            run = checkpoint_run
        else:
            run = run_random_walk_metropolis(
                logdensity,
                initial,
                draws=draws,
                tune=tune,
                chains=chains,
                seed=seed_streams["chains"],
                proposal_scale=proposal_scale,
                adapt_covariance=adapt_covariance,
                initial_positions=initial_positions,
                _chain_streams=_worker_chain_streams,
                continue_from=_worker_continue_from,
                **_common_run_kwargs,
            )
    finally:
        if compiled_target is not None:
            compiled_target.close()
    if checkpoint_every is not None and retain_log_likelihood:
        pointwise_chains: list[np.ndarray] = []
        for chain in run.samples:
            pointwise_draws: list[np.ndarray] = []
            for position in chain:
                replay = evaluate_target(
                    model,
                    dataset,
                    effects,
                    layout,
                    position,
                    solver_options,
                    numeric_plan=numeric_plan,
                    centered_effects=centered_effects,
                    native_model=native_model,
                    prepared_inputs=prepared_inputs,
                )
                if replay.status != "ok" or replay.pointwise_log_likelihood is None:
                    raise ValueError(
                        "retained random-walk draw cannot be replayed for "
                        "pointwise likelihood"
                    )
                pointwise_draws.append(replay.pointwise_log_likelihood)
            pointwise_chains.append(np.stack(pointwise_draws))
        retained_log_likelihood_batches = [np.stack(pointwise_chains)]
    if _return_raw:
        return _RandomWalkChainFitOutput(
            run=run,
            log_likelihood=(
                retained_log_likelihood_batches[0]
                if retained_log_likelihood_batches is not None
                else None
            ),
            target_preparation={
                "compiled_artifact": compiled_artifact,
                "compiled_fallback": compiled_fallback,
                "likelihood_kernel_calls": (
                    None if target_cache is None else target_cache.kernel_calls
                ),
                "likelihood_observations": (
                    None
                    if target_cache is None
                    else target_cache.likelihood_observations
                ),
                "likelihood_blocks": (
                    None if target_cache is None else target_cache.likelihood_blocks
                ),
                "elapsed_seconds": preparation_seconds,
            },
        )
    site_samples = {
        name: np.exp(run.samples[:, :, slices[name]][:, :, 0])
        for name, _ in positive_sites
    }
    site_samples.update(
        {name: run.samples[:, :, slices[name]][:, :, 0] for name, _ in real_sites}
    )
    site_samples.update(
        {name: run.samples[:, :, slices[name]] for name, _ in eta_sites}
    )
    population = tuple(
        _summarize(
            effect.parameter,
            "population",
            site_samples[f"{effect.parameter}_mu"],
        )
        for effect in effects
        if effect.mu_prior is not None
    )
    omega = tuple(
        _summarize(
            effect.parameter,
            level.factor,
            (
                site_samples[f"{effect.parameter}_omega_{level.factor}"]
                if level.variability_parameter is None
                else np.sqrt(site_samples[f"{level.variability_parameter}_mu"])
            ),
        )
        for effect in effects
        for level in effect.levels
        if level.conditional is None
    )
    solver_failures: int | None = None
    solver_failure_rate: float | None = None
    if run.solver_failures_by_chain is not None:
        solver_failures = int(np.sum(run.solver_failures_by_chain))
        total_evaluations = int(np.sum(run.logdensity_evaluations_by_chain))
        if total_evaluations > 0:
            solver_failure_rate = solver_failures / total_evaluations
    nodes = _hierarchical_node_posteriors(
        effects, dataset, site_samples, centered=centered_effects
    )
    diagnostic_samples, _ = _flatten_site_diagnostic_samples(site_samples)
    joint = joint_diagnostic_samples(diagnostic_samples)
    posterior_sd = joint.posterior_sd
    diagnostics = _arviz_diagnostics(joint.samples)
    r_hat = diagnostics.r_hat
    ess = diagnostics.bulk_ess
    tail_ess = diagnostics.tail_ess
    mcse_mean = diagnostics.mcse_mean
    occupancy_evidence = _value_target_root_occupancy(
        model,
        dataset,
        effects,
        layout,
        run.samples,
        solver_options,
        native_model=native_model,
        centered_effects=centered_effects,
        numeric_plan=numeric_plan,
        prepared_inputs=prepared_inputs,
    )
    occupancy = occupancy_evidence.counts if occupancy_evidence is not None else None
    health = _assess_sampler_health(
        r_hat,
        ess,
        tail_ess,
        mcse_mean,
        posterior_sd,
        divergences=None,
        max_tree_depth_saturations=None,
        sampler="random_walk",
        nonfinite_proposals=int(np.sum(run.nonfinite_proposals)),
        total_proposals=int(np.sum(run.logdensity_evaluations_by_chain)),
        retained_block_acceptance=run.acceptance_rate_by_block,
        r_hat_threshold=inference.r_hat_threshold,
        ess_threshold=inference.ess_threshold,
        tail_ess_threshold=inference.tail_ess_threshold,
        mcse_sd_ratio_threshold=inference.mcse_sd_ratio_threshold,
        hierarchical=any(effect.levels for effect in effects),
        declared_root_events=(
            tuple(event.name for event in model.root_events) if occupancy else None
        ),
        terminal_root_events=tuple(
            event.name for event in model.root_events if event.terminal
        ),
        event_occupancy=occupancy,
        event_occupancy_reason=occupancy_evidence.reason
        if occupancy_evidence is not None
        else None,
    )
    noise_by_output = {
        output: _summarize(site, output, site_samples[site])
        for output, site in layout.noise_site_by_output.items()
        if site in site_samples
    }
    noise_proportional_by_output = {
        output: _summarize(site, output, site_samples[site])
        for output, site in layout.proportional_noise_site_by_output.items()
        if site in site_samples
    }
    return HierarchicalEstimateResult(
        proportional_likelihood_semantics=dataset.proportional_likelihood_semantics(
            error_model
        ),
        population=population,
        omega=omega,
        nodes=nodes,
        hierarchy_coordinates=_hierarchy_coordinates(
            model, dataset, effects, centered=centered_effects, slices=layout.slices
        ),
        joint_diagnostics=joint.summary,
        r_hat=r_hat,
        ess=ess,
        divergences=None,
        precision_checkpoints=tuple(
            decision.to_json() for decision in run.precision_history
        ),
        precision_draw_cap=max_draws,
        precision_stop_reason=precision_stop_reason(run.samples.shape[1], max_draws),
        noise=(
            _summarize("sigma", "observation", site_samples["sigma"])
            if "sigma" in site_samples
            else None
        ),
        noise_proportional=(
            _summarize(
                "sigma_proportional",
                "observation",
                site_samples["sigma_proportional"],
            )
            if "sigma_proportional" in site_samples
            else None
        ),
        noise_by_output=noise_by_output,
        noise_proportional_by_output=noise_proportional_by_output,
        sampler="random_walk",
        seed_streams=seed_streams,
        acceptance_rate=tuple(float(value) for value in run.acceptance_rate_by_chain),
        location_shift_stats=run.location_shift_stats,
        acceptance_rate_by_block=tuple(
            tuple(float(value) for value in chain)
            for chain in run.acceptance_rate_by_block
        ),
        proposal_blocks=run.proposal_blocks,
        block_target_acceptance=tuple(
            float(value) for value in run.block_target_acceptance
        ),
        warmup_acceptance_rate_by_block=tuple(
            tuple(float(value) for value in chain)
            for chain in run.warmup_acceptance_rate_by_block
        ),
        retained_attempted_by_block=tuple(
            tuple(int(value) for value in chain)
            for chain in run.retained_attempted_by_block
        ),
        retained_accepted_by_block=tuple(
            tuple(int(value) for value in chain)
            for chain in run.retained_accepted_by_block
        ),
        retained_support_rejected_by_block=tuple(
            tuple(int(value) for value in chain)
            for chain in run.retained_support_rejected_by_block
        ),
        retained_solver_failed_by_block=tuple(
            tuple(int(value) for value in chain)
            for chain in run.retained_solver_failed_by_block
        ),
        final_block_multiplier=tuple(
            tuple(float(value) for value in chain)
            for chain in run.final_block_multiplier
        ),
        final_block_covariance=tuple(
            tuple(
                tuple(tuple(float(value) for value in row) for row in block)
                for block in chain
            )
            for chain in run.final_block_covariance
        ),
        final_marginal_proposal_sd=tuple(
            tuple(float(value) for value in chain)
            for chain in run.final_marginal_proposal_sd
        ),
        covariance_samples_by_block=tuple(
            tuple(int(value) for value in chain)
            for chain in run.covariance_samples_by_block
        ),
        covariance_fallback_by_block=run.covariance_fallback_by_block,
        warmup_schedule=run.warmup_schedule,
        kernel_frozen_before_retained=run.kernel_frozen_before_retained,
        nonfinite_proposals=tuple(int(value) for value in run.nonfinite_proposals),
        final_proposal_scale=tuple(
            tuple(float(value) for value in chain) for chain in run.final_proposal_scale
        ),
        model_evaluations=(
            tuple(int(value) for value in run.model_evaluations_by_chain)
            if run.model_evaluations_by_chain is not None
            else None
        ),
        model_cache_hits=(
            tuple(int(value) for value in run.model_cache_hits_by_chain)
            if run.model_cache_hits_by_chain is not None
            else None
        ),
        logdensity_evaluations=tuple(
            int(value) for value in run.logdensity_evaluations_by_chain
        ),
        initialization=initialization,
        tail_ess=tail_ess,
        mcse_mean=mcse_mean,
        health=health,
        event_occupancy=occupancy or {},
        event_occupancy_evidence=occupancy_evidence,
        noise_scale_source=(
            "not_applicable"
            if discrete_error
            else "declared_fixed"
            if isinstance(noise, int | float)
            else "declared_prior"
            if isinstance(noise, PriorSpec)
            else dataset.sigma_source
        ),
        noise_scale_by_output=dataset.sigma_by_output,
        chain_method=run.chain_method,
        solver_failures=solver_failures,
        solver_failure_rate=solver_failure_rate,
        log_likelihood=(
            {
                "observed": np.concatenate(retained_log_likelihood_batches, axis=1)
                if len(retained_log_likelihood_batches) > 1
                else retained_log_likelihood_batches[0]
            }
            if retained_log_likelihood_batches is not None
            else None
        ),
        target_preparation={
            "integration_backend": "lsoda" if native_model is not None else "scipy",
            "enabled": prepared_inputs is not None,
            "optimized": target_cache is not None,
            "compiled": compiled_target is not None,
            "compiled_fallback": compiled_fallback,
            "compiled_artifact": compiled_artifact,
            "likelihood_kernel_calls": None
            if target_cache is None
            else target_cache.kernel_calls,
            "likelihood_observations": None
            if target_cache is None
            else target_cache.likelihood_observations,
            "likelihood_blocks": None
            if target_cache is None
            else target_cache.likelihood_blocks,
            "elapsed_seconds": preparation_seconds,
            "group_output_times": (
                [len(group.unique_times) for group in prepared_inputs.group_datasets]
                if prepared_inputs is not None
                else None
            ),
            "schedule_resolutions": (
                [
                    workspace.schedule_resolutions
                    for workspace in prepared_inputs.native_workspaces
                ]
                if prepared_inputs is not None
                else None
            ),
            **worker_metadata,
        },
        sampling_seconds=run.elapsed_seconds,
        bulk_ess_per_second=_ess_per_second(ess, run.elapsed_seconds),
        tail_ess_per_second=_ess_per_second(tail_ess, run.elapsed_seconds),
        inference=inference,
    )


def _is_subsequence(candidate: Sequence[str], whole: Sequence[str]) -> bool:
    """True when ``candidate`` appears in ``whole`` in order (gaps allowed)."""
    iterator = iter(whole)
    return all(item in iterator for item in candidate)


def _global_spine(spec: HierarchicalSpecIR) -> tuple[str, ...]:
    """The single coarse->fine containment spine shared by all parameters.

    Different parameters may vary over fewer levels, so the canonical spine
    is the longest declared one; every other parameter's spine must be an
    ordered subsequence of it (same containment, possibly skipping levels).
    """
    spines = [parameter.spine for parameter in spec.parameters if parameter.spine]
    if not spines:
        msg = "hierarchical spec declares no spine to build a dataset from"
        raise ValueError(msg)
    canonical = max(spines, key=len)
    for spine in spines:
        if not _is_subsequence(spine, canonical):
            msg = (
                f"hierarchical spine {' -> '.join(spine)} is not nested within the "
                f"data's containment {' -> '.join(canonical)}; all parameters must "
                "share one coarse->fine spine"
            )
            raise ValueError(msg)
    return canonical


def _model_time_unit(model: ModelIR) -> str:
    """The model's declared canonical time unit."""
    return model.time_unit


def _validate_observed_output(model: ModelIR, output_name: str) -> None:
    known = {state.name for state in model.states} | {
        derived.name for derived in model.derived_values
    }
    if output_name not in known:
        available = ", ".join(sorted(known)) or "<none>"
        raise ValueError(
            f"unknown observed output {output_name!r}; available model outputs: "
            f"{available}"
        )


def _observed_output_initial(model: ModelIR, output_name: str) -> float:
    """Evaluate a validated state or derived output at time zero."""
    from kinedym.backends.scipy import eval_expression, parameter_environment

    _validate_observed_output(model, output_name)
    env = parameter_environment(model, {})
    env["t"] = 0.0
    env["time"] = 0.0
    for state in model.states:
        env[state.name] = eval_expression(state.initial, env)
    for derived in model.derived_values:
        env[derived.name] = eval_expression(derived.expression, env)
    return float(env[output_name])


def _observed_output_unit(model: ModelIR, output_name: str) -> str:
    for state in model.states:
        if state.name == output_name:
            return state.unit or "unitless"
    for derived in model.derived_values:
        if derived.name == output_name:
            return derived.inferred_unit or "unitless"
    raise ValueError(f"unknown observed output {output_name!r}")


def _fixed_output_noise_value(
    expression: ExpressionIR,
    model: ModelIR,
    output: str,
    *,
    proportional: bool,
    error_model: ErrorModelKind,
    unit_system: UnitSystem | None,
) -> float:
    """Resolve a fixed per-output noise literal into model units."""
    magnitude = _float_value(expression)
    if magnitude is None:
        raise ValueError(
            f"per-output {('proportional ' if proportional else '')}noise must "
            "be a finite numeric value"
        )
    source_unit = getattr(expression, "unit", None)
    target_unit = (
        "unitless"
        if proportional or family_policy(error_model).relative_noise
        else _observed_output_unit(model, output)
    )
    if source_unit is not None:
        system = unit_system or default_unit_system()
        scale, offset = system.conversion_parameters(source_unit, target_unit)
        magnitude = magnitude * scale + offset
    if not np.isfinite(magnitude) or magnitude <= 0:
        raise ValueError("per-output noise must be finite and positive")
    return float(magnitude)


def _output_noise_prior(
    declaration: NoiseModelIR,
    task: EstimationTaskIR,
    model: ModelIR,
    output: str,
    *,
    proportional: bool,
    error_model: ErrorModelKind,
    unit_system: UnitSystem | None,
) -> PriorSpec:
    target_unit = (
        "unitless"
        if proportional or family_policy(error_model).relative_noise
        else _observed_output_unit(model, output)
    )
    if declaration.distribution is None:
        raise ValueError("per-output noise prior must name a distribution")
    prior = _prior_spec_from_ir(
        declaration.distribution,
        declaration.named_arguments,
        declaration.arguments,
        parameter_unit=target_unit,
        context=_prior_expression_context(task, model),
        unit_system=unit_system,
    )
    if prior.support != "positive":
        raise ValueError("observation-noise priors require positive support")
    return prior


def _observation_cell(
    row: Mapping[str, str],
    mapping: ObservationMappingIR,
    path: Path,
    line: int,
    model: ModelIR,
    unit_system: UnitSystem | None,
) -> float:
    value = _numeric_cell(row, mapping.column, path, line)
    if mapping.unit is None:
        return value
    system = unit_system or default_unit_system()
    target_unit = _observed_output_unit(model, mapping.output)
    scale, offset = system.conversion_parameters(mapping.unit, target_unit)
    return value * scale + offset


def _trials_column_for_mapping(
    task: EstimationTaskIR, mapping: ObservationMappingIR
) -> str | None:
    """Return the trial column resolved for one observed output mapping."""
    likelihood = task.likelihood_for(mapping)
    if likelihood.error_model.kind is ErrorModelKind.BINOMIAL:
        return likelihood.error_model.trials_column
    return None


def _build_covariate_arrays(
    task: EstimationTaskIR,
    model: ModelIR,
    covariate_rows: Mapping[str, Sequence[float]],
    individual_of_observation: Sequence[int],
    num_individuals: int,
    finest_codes: Mapping[str, int],
    unit_system: UnitSystem | None,
) -> dict[str, np.ndarray]:
    """Reduce the raw covariate readings into per-finest-group value arrays.

    A ``column`` covariate is collapsed to one value per finest group and
    checked to be constant within that group; a ``table`` covariate is keyed
    by finest-group label, with each finest group required to appear and its
    literal value converted into the model parameter's declared unit.
    """
    if not task.covariates:
        return {}
    param_unit = {parameter.name: parameter.unit for parameter in model.parameters}
    arrays: dict[str, np.ndarray] = {}
    for covariate in task.covariates:
        if covariate.column is not None:
            arrays[covariate.parameter] = _reduce_group_covariate(
                covariate.parameter,
                covariate_rows.get(covariate.parameter, ()),
                individual_of_observation,
                num_individuals,
            )
            continue
        arrays[covariate.parameter] = _table_covariate_array(
            covariate,
            finest_codes,
            param_unit.get(covariate.parameter),
            unit_system,
        )
    return arrays


def _reduce_group_covariate(
    parameter: str,
    raw_values: Sequence[float],
    individual_of_observation: Sequence[int],
    num_individuals: int,
) -> np.ndarray:
    per_group: list[float | None] = [None] * num_individuals
    for value, group in zip(raw_values, individual_of_observation, strict=True):
        current = per_group[group]
        if current is None:
            per_group[group] = value
        elif not np.isclose(current, value, rtol=1e-9, atol=1e-12):
            msg = (
                f"covariate {parameter!r} is not constant within finest-level "
                f"group index {group} ({current!r} then {value!r}); a covariate "
                "column must carry one value per group"
            )
            raise ValueError(msg)
    if any(value is None for value in per_group):
        msg = (
            f"covariate {parameter!r} has no value for at least one finest-level group"
        )
        raise ValueError(msg)
    return np.asarray(per_group, dtype=float)


def _table_covariate_array(
    covariate: CovariateIR,
    finest_codes: Mapping[str, int],
    param_unit: str | None,
    unit_system: UnitSystem | None,
) -> np.ndarray:
    if not finest_codes:
        msg = (
            f"covariate {covariate.parameter!r} uses a literal `{{ label = value }}` "
            "table, which needs a hierarchical { } spec to key group labels against"
        )
        raise ValueError(msg)
    value_by_code: dict[int, float] = {}
    for label, expression in covariate.table:
        code = finest_codes.get(label)
        if code is None:
            msg = (
                f"covariate {covariate.parameter!r} table label {label!r} is not a "
                f"finest-level group; known labels: {sorted(finest_codes)!r}"
            )
            raise ValueError(msg)
        value_by_code[code] = _covariate_literal_value(
            expression, param_unit, unit_system, covariate.parameter
        )
    missing = sorted(
        label for label, code in finest_codes.items() if code not in value_by_code
    )
    if missing:
        msg = (
            f"covariate {covariate.parameter!r} table is missing an entry for "
            f"group(s) {', '.join(missing)}"
        )
        raise ValueError(msg)
    return np.asarray(
        [value_by_code[code] for code in range(len(finest_codes))], dtype=float
    )


def _covariate_literal_value(
    expression: ExpressionIR,
    param_unit: str | None,
    unit_system: UnitSystem | None,
    parameter: str,
) -> float:
    magnitude = _float_value(expression)
    if magnitude is None:
        msg = f"covariate {parameter!r} table value must be a numeric literal"
        raise ValueError(msg)
    literal = expression
    while isinstance(literal, UnaryOpIR):
        literal = literal.operand
    unit = getattr(literal, "unit", None)
    if unit and param_unit:
        system = unit_system or default_unit_system()
        scale, offset = system.conversion_parameters(unit, param_unit)
        magnitude = magnitude * scale + offset
    return magnitude


def _numeric_cell(row: Mapping[str, str], column: str, path: Path, line: int) -> float:
    try:
        value = float(row[column])
        if not np.isfinite(value):
            raise ValueError("value is not finite")
        return value
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"{path}: row {line}, column {column!r}: expected a finite number"
        ) from error


def _group_cell(row: Mapping[str, str], column: str, path: Path, line: int) -> str:
    value = row.get(column)
    if value is None or not value.strip():
        raise ValueError(f"{path}: row {line}, column {column!r}: group label is blank")
    return value.strip()


def _validate_observations(
    dataset: HierarchicalDataset, error_model: ErrorModelKind
) -> None:
    y = np.asarray(dataset.observations)
    if y.size == 0 or not np.all(np.isfinite(y)):
        raise ValueError("observations must be nonempty and finite")
    if (
        len(dataset.times) != len(y)
        or not np.all(np.isfinite(dataset.times))
        or np.any(dataset.times < 0)
    ):
        raise ValueError(
            "observation times must be finite, nonnegative and match observations"
        )
    if any(not np.all(np.isfinite(values)) for values in dataset.covariates.values()):
        raise ValueError("covariate values must be finite")
    output_indices = dataset.output_index_of_observation
    models = dataset.likelihood_by_output
    indices = np.unique(output_indices) if output_indices.size else np.asarray([0])
    for index in indices:
        mask = output_indices == index if output_indices.size else np.ones(y.size, bool)
        output = (
            dataset.observed_outputs[int(index)]
            if dataset.observed_outputs and int(index) < len(dataset.observed_outputs)
            else dataset.observed_output
        )
        kind = models.get(
            output, LikelihoodIR(ErrorModelIR(kind=error_model))
        ).error_model.kind
        values = y[mask]
        trials = None if dataset.trials is None else np.asarray(dataset.trials)[mask]
        validate_observations_numpy(kind, values, trials)


def _validate_csv_columns(
    path: Path, actual: Sequence[str] | None, expected: Sequence[str]
) -> None:
    columns = list(actual or ())
    missing = sorted(set(expected) - set(columns))
    if missing:
        raise ValueError(
            f"data file '{path}' is missing columns {missing!r}; "
            f"expected {list(expected)!r}, found {columns!r}"
        )


def load_hierarchical_dataset(
    task: EstimationTaskIR,
    model: ModelIR,
    *,
    data_root: str | Path = ".",
    unit_system: UnitSystem | None = None,
) -> HierarchicalDataset:
    """Read a task's `data {}` sources into a nested HierarchicalDataset.

    Each ``import(...)`` source is read with the stdlib CSV reader, its
    columns mapped through ``observations``/``col_mapping`` onto the shared
    clean names, and its times converted into the model's time unit (via the
    optional ``[unit]`` annotation). Rows from every source are pooled, the
    declared spine is checked against real containment (a hard error on any
    mismatch), and the nested factor codes / observation index arrays are
    assembled. Level labels are global identifiers: a coarse label shared
    across sources (e.g. ``species = rat``) is one group, and a fine label
    must name the same entity everywhere -- reusing one child label under two
    parents is a crossing the spine cannot express and is rejected by the
    containment check, so identifiers must be unique across pooled sources.

    ``sigma`` is a fallback only: a fixed ``noise = <value>`` when declared,
    else a robust within-group locally detrended scale. Its empirical
    provenance is retained on the dataset. For multiple outputs the first
    output supplies the shared base scale and the remaining per-output
    estimates become relative likelihood-scale multipliers.
    """
    if task.hierarchical_spec is None:
        msg = "load_hierarchical_dataset requires a hierarchical { } spec"
        raise ValueError(msg)
    sources = task.data.sources
    if not sources:
        msg = (
            "hierarchical estimation requires a data { } block with import(){} "
            "sources carrying col_mapping level bindings"
        )
        raise ValueError(msg)
    spine = _global_spine(task.hierarchical_spec)
    model_time_unit = _model_time_unit(model)
    root = Path(data_root)
    system = unit_system

    times_list: list[float] = []
    observations: list[float] = []
    trials_list: list[float] = []
    assignments: list[dict[str, str]] = []
    covariate_columns = {
        covariate.parameter: covariate.column
        for covariate in task.covariates
        if covariate.column is not None
    }
    covariate_rows: dict[str, list[float]] = {name: [] for name in covariate_columns}
    observed_outputs = tuple(
        dict.fromkeys(
            mapping.output for source in sources for mapping in source.observations
        )
    )
    output_lookup = {output: index for index, output in enumerate(observed_outputs)}
    output_indices: list[int] = []

    for source in sources:
        if not source.observations:
            msg = f"data source {source.path!r} must map at least one observation"
            raise ValueError(msg)
        for mapping in source.observations:
            _validate_observed_output(model, mapping.output)
        levels_by_name = {
            mapping.level: mapping.column for mapping in source.level_mappings
        }
        missing = [level for level in spine if level not in levels_by_name]
        if missing:
            msg = (
                f"data source {source.path!r} is missing col_mapping for spine "
                f"level(s) {', '.join(missing)}"
            )
            raise ValueError(msg)
        factor = 1.0
        if source.time_unit is not None:
            if system is None:
                system = default_unit_system()
            factor = system.conversion_factor(source.time_unit, model_time_unit)
        source_path = root / source.path
        trials_columns = {
            mapping.output: _trials_column_for_mapping(task, mapping)
            for mapping in source.observations
        }
        source_trials_columns = tuple(
            column for column in trials_columns.values() if column is not None
        )
        with source_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            expected = (
                source.time_column,
                *(mapping.column for mapping in source.observations),
                *levels_by_name.values(),
                *covariate_columns.values(),
            )
            expected = (*expected, *source_trials_columns)
            _validate_csv_columns(source_path, reader.fieldnames, expected)
            for line, row in enumerate(reader, 2):
                time = round(
                    _numeric_cell(row, source.time_column, source_path, line) * factor,
                    9,
                )
                assignment = {
                    level: _group_cell(row, column, source_path, line)
                    for level, column in levels_by_name.items()
                }
                for mapping in source.observations:
                    times_list.append(time)
                    observations.append(
                        _observation_cell(
                            row,
                            mapping,
                            source_path,
                            line,
                            model,
                            system,
                        )
                    )
                    output_indices.append(output_lookup[mapping.output])
                    trials_column = trials_columns[mapping.output]
                    if any(column is not None for column in trials_columns.values()):
                        trials_list.append(
                            1.0
                            if trials_column is None
                            else _numeric_cell(row, trials_column, source_path, line)
                        )
                    for name, column in covariate_columns.items():
                        covariate_rows[name].append(
                            _numeric_cell(row, column, source_path, line)
                        )
                    assignments.append(dict(assignment))

    errors = validate_spine_containment(spine, assignments)
    if errors:
        detail = "\n  - ".join(errors)
        msg = f"hierarchical data does not satisfy the declared spine:\n  - {detail}"
        raise ValueError(msg)

    # Containment passed, so labels are strictly nested: each label at a
    # level has exactly one parent label at the coarser level. Group identity
    # is therefore the raw label (global identifier), matching
    # validate_spine_containment; the parent recorded when a label is first
    # seen is the same for all its rows.
    code_tables: list[dict[str, int]] = [{} for _ in spine]
    parents: list[list[int]] = [[] for _ in spine]
    individual_of_observation: list[int] = []
    for assignment in assignments:
        parent_code = -1
        finest_code = -1
        for depth, level in enumerate(spine):
            label = assignment[level]
            table = code_tables[depth]
            code = table.get(label)
            if code is None:
                code = len(table)
                table[label] = code
                parents[depth].append(parent_code)
            parent_code = code
            finest_code = code
        individual_of_observation.append(finest_code)

    factors: list[FactorIR] = []
    for depth, level in enumerate(spine):
        if depth == 0:
            factors.append(
                FactorIR(
                    name=level,
                    num_groups=len(code_tables[depth]),
                    parent=None,
                    labels=tuple(code_tables[depth]),
                )
            )
        else:
            factors.append(
                FactorIR(
                    name=level,
                    num_groups=len(code_tables[depth]),
                    parent=spine[depth - 1],
                    parent_of_group=tuple(parents[depth]),
                    labels=tuple(code_tables[depth]),
                )
            )

    if any(not np.isfinite(time) or time < 0 for time in times_list):
        raise ValueError("observation times must be finite and nonnegative")
    unique_times, time_index_of_observation = _index_unique_times(times_list)

    num_individuals = len(code_tables[-1])
    covariates = _build_covariate_arrays(
        task,
        model,
        covariate_rows,
        individual_of_observation,
        num_individuals,
        code_tables[-1],
        unit_system,
    )
    noise_policy = _noise_scale_policy(
        _dataset_noise_spec(task, model, unit_system),
        observations,
        times_list,
        individual_of_observation,
        output_indices,
        len(observed_outputs),
        task.likelihood.error_model.kind,
        output_families=_output_likelihood_families(task, observed_outputs),
    )

    return HierarchicalDataset(
        times=np.asarray(times_list, dtype=float),
        observations=np.asarray(observations, dtype=float),
        initial_amount=_observed_output_initial(model, observed_outputs[0]),
        sigma=noise_policy.scale,
        factors=tuple(factors),
        individual_of_observation=np.asarray(individual_of_observation, dtype=int),
        time_index_of_observation=time_index_of_observation,
        unique_times=unique_times,
        observed_output=observed_outputs[0],
        observed_outputs=observed_outputs,
        output_index_of_observation=np.asarray(output_indices, dtype=int),
        trials=(
            np.asarray(trials_list, dtype=float)
            if any(
                _trials_column_for_mapping(task, mapping) is not None
                for source in sources
                for mapping in source.observations
            )
            else None
        ),
        covariates=covariates,
        noise_scales_by_output=dict(
            zip(observed_outputs, noise_policy.relative_by_output, strict=True)
        ),
        sigma_source=noise_policy.source,
        sigma_by_output=noise_policy.by_output,
    )


def load_dose_events(
    dataset: HierarchicalDataset,
    model: ModelIR,
    *,
    data_root: str | Path = ".",
    unit_system: UnitSystem | None = None,
) -> Mapping[str, RaggedDoseSchedule]:
    """Read each ``at = import(...)`` event's ragged per-individual dose table.

    Individual labels in the dose CSV are matched against
    ``dataset.finest_factor.labels`` -- the same identifiers
    ``individual_of_observation`` indexes -- so dose rows land on the exact
    same finest-group index as that individual's observations. An individual
    with zero rows in the dose file simply gets an empty (but present) slice,
    not an error: a real dosing history can have no further doses to give
    beyond what was recorded. Individuals unknown to the estimation dataset
    are a hard error (a likely data-entry mismatch, not a valid "no dose"
    case).
    """
    events_with_dose_import = [
        event for event in model.events if event.dose_import is not None
    ]
    if not events_with_dose_import:
        return {}
    model_time_unit = _model_time_unit(model)
    root = Path(data_root)
    system = unit_system
    label_to_index = {
        label: index for index, label in enumerate(dataset.finest_factor.labels)
    }
    num_individuals = dataset.num_individuals
    schedules: dict[str, RaggedDoseSchedule] = {}
    for event in events_with_dose_import:
        spec = event.dose_import
        assert spec is not None
        factor = 1.0
        if spec.time_unit is not None:
            if system is None:
                system = default_unit_system()
            factor = system.conversion_factor(spec.time_unit, model_time_unit)
        source_path = root / spec.path
        rows_by_individual: list[list[tuple[float, float]]] = [
            [] for _ in range(num_individuals)
        ]
        with source_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            expected = (
                spec.time_column,
                spec.value_column,
                spec.level_mapping.column,
            )
            _validate_csv_columns(source_path, reader.fieldnames, expected)
            for line, row in enumerate(reader, 2):
                label = _group_cell(row, spec.level_mapping.column, source_path, line)
                index = label_to_index.get(label)
                if index is None:
                    msg = (
                        f"dose schedule {str(source_path)!r} references individual "
                        f"{label!r}, which is not in the estimation dataset"
                    )
                    raise ValueError(msg)
                time = _numeric_cell(row, spec.time_column, source_path, line) * factor
                value = _numeric_cell(row, spec.value_column, source_path, line)
                rows_by_individual[index].append((time, value))
        offsets = [0]
        times: list[float] = []
        values: list[float] = []
        for rows in rows_by_individual:
            rows.sort(key=lambda pair: pair[0])
            for time, value in rows:
                times.append(time)
                values.append(value)
            offsets.append(len(times))
        schedules[event.name] = RaggedDoseSchedule(
            offsets=np.asarray(offsets, dtype=np.int64),
            times=np.asarray(times, dtype=np.float64),
            values=np.asarray(values, dtype=np.float64),
        )
    return schedules


def load_flat_dataset(
    task: EstimationTaskIR,
    model: ModelIR,
    *,
    data_root: str | Path = ".",
    unit_system: UnitSystem | None = None,
) -> HierarchicalDataset:
    """Read a non-hierarchical task's single ``data = import(...)`` source
    into a HierarchicalDataset pooled into one population-level group.

    A task with no ``hierarchical { }`` spec declares no grouping columns, so
    every row is pooled into a single "population" factor with one group and
    no random-effect levels -- a flat (fully pooled) fit, as opposed to
    ``load_hierarchical_dataset``'s nested partial pooling.
    """
    if task.hierarchical_spec is not None:
        msg = "load_flat_dataset is for a task with no hierarchical { } spec"
        raise ValueError(msg)
    if any(source.level_mappings for source in task.data.sources):
        msg = (
            "load_flat_dataset does not drop col_mapping levels; use "
            "load_estimation_dataset for grouped flat estimation"
        )
        raise ValueError(msg)
    sources = task.data.sources
    if len(sources) != 1 or not sources[0].observations:
        msg = (
            "flat estimation requires a `data = import(...)` source with a "
            '`time = "column"` and at least one observations mapping'
        )
        raise ValueError(msg)

    source = sources[0]
    model_time_unit = _model_time_unit(model)
    factor = 1.0
    if source.time_unit is not None:
        system = unit_system or default_unit_system()
        factor = system.conversion_factor(source.time_unit, model_time_unit)

    observed_outputs = tuple(mapping.output for mapping in source.observations)
    for observed_output in observed_outputs:
        _validate_observed_output(model, observed_output)
    output_indices: list[int] = []
    trials_columns = {
        mapping.output: _trials_column_for_mapping(task, mapping)
        for mapping in source.observations
    }
    source_trials_columns = tuple(
        column for column in trials_columns.values() if column is not None
    )

    covariate_columns = {
        covariate.parameter: covariate.column
        for covariate in task.covariates
        if covariate.column is not None
    }
    covariate_rows: dict[str, list[float]] = {name: [] for name in covariate_columns}

    times_list: list[float] = []
    observations: list[float] = []
    trials_list: list[float] = []
    source_path = Path(data_root) / source.path
    with source_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        expected: tuple[str, ...] = (
            source.time_column,
            *(mapping.column for mapping in source.observations),
            *covariate_columns.values(),
        )
        expected = (*expected, *source_trials_columns)
        _validate_csv_columns(source_path, reader.fieldnames, expected)
        for line, row in enumerate(reader, 2):
            time = round(
                _numeric_cell(row, source.time_column, source_path, line) * factor,
                9,
            )
            for output_index_value, mapping in enumerate(source.observations):
                times_list.append(time)
                observations.append(
                    _observation_cell(
                        row,
                        mapping,
                        source_path,
                        line,
                        model,
                        unit_system,
                    )
                )
                output_indices.append(output_index_value)
                trials_column = trials_columns[mapping.output]
                if source_trials_columns:
                    trials_list.append(
                        1.0
                        if trials_column is None
                        else _numeric_cell(row, trials_column, source_path, line)
                    )
                for name, column in covariate_columns.items():
                    covariate_rows[name].append(
                        _numeric_cell(row, column, source_path, line)
                    )

    if any(not np.isfinite(time) or time < 0 for time in times_list):
        raise ValueError("observation times must be finite and nonnegative")
    unique_times, time_index_of_observation = _index_unique_times(times_list)

    covariates = _build_covariate_arrays(
        task,
        model,
        covariate_rows,
        [0] * len(times_list),
        1,
        {},
        unit_system,
    )
    noise_policy = _noise_scale_policy(
        _dataset_noise_spec(task, model, unit_system),
        observations,
        times_list,
        [0] * len(times_list),
        output_indices,
        len(observed_outputs),
        task.likelihood.error_model.kind,
        output_families=_output_likelihood_families(task, observed_outputs),
    )

    return HierarchicalDataset(
        times=np.asarray(times_list, dtype=float),
        observations=np.asarray(observations, dtype=float),
        initial_amount=_observed_output_initial(model, observed_outputs[0]),
        sigma=noise_policy.scale,
        factors=(FactorIR(name="population", num_groups=1),),
        individual_of_observation=np.zeros(len(times_list), dtype=int),
        time_index_of_observation=time_index_of_observation,
        unique_times=unique_times,
        observed_output=observed_outputs[0],
        observed_outputs=observed_outputs,
        output_index_of_observation=np.asarray(output_indices, dtype=int),
        trials=(
            np.asarray(trials_list, dtype=float) if source_trials_columns else None
        ),
        covariates=covariates,
        noise_scales_by_output=dict(
            zip(observed_outputs, noise_policy.relative_by_output, strict=True)
        ),
        sigma_source=noise_policy.source,
        sigma_by_output=noise_policy.by_output,
    )


def _flat_grouping_levels(task: EstimationTaskIR) -> tuple[str, ...] | None:
    """Return the common grouping spine declared by a flat task's sources.

    A flat task can still carry ``col_mapping`` levels. Those levels are
    fixed data groupings, not random-effect levels: pooled parameters are fit
    jointly to all groups, while per-group covariates and separate group ODE
    solves remain meaningful. Returns ``None`` for an ordinary ungrouped
    flat task.
    """
    levels_by_source = [
        tuple(mapping.level for mapping in source.level_mappings)
        for source in task.data.sources
    ]
    if not any(levels_by_source):
        return None
    if not all(levels_by_source):
        msg = "grouped flat estimation requires col_mapping levels on every data source"
        raise ValueError(msg)
    first = levels_by_source[0]
    if any(levels != first for levels in levels_by_source[1:]):
        msg = (
            "grouped flat estimation requires every data source to declare "
            f"the same col_mapping levels; saw {levels_by_source!r}"
        )
        raise ValueError(msg)
    return first


def _synthetic_grouping_task(
    task: EstimationTaskIR, levels: tuple[str, ...]
) -> EstimationTaskIR:
    """Create a loader-only hierarchy for grouped flat data.

    ``load_hierarchical_dataset`` knows how to read a nested factor spine and
    per-group covariates. A flat task that declares grouping columns needs
    that reading machinery without gaining hierarchical posterior structure.
    The synthetic parameter below is deliberately not returned to callers and
    must never be passed to ``random_effects_from_task``: inference continues
    to use the original task, whose effects have no random-effect levels.
    """
    return replace(
        task,
        hierarchical_spec=HierarchicalSpecIR(
            parameters=(
                HierarchicalParameterIR(
                    parameter="__kinedym_grouping_only__",
                    spine=levels,
                ),
            )
        ),
    )


def load_estimation_dataset(
    task: EstimationTaskIR,
    model: ModelIR,
    *,
    data_root: str | Path = ".",
    unit_system: UnitSystem | None = None,
) -> HierarchicalDataset:
    """Read a checked ``estimate { }`` task's data, hierarchical or flat.

    Dispatches to ``load_hierarchical_dataset`` when the task declares a
    ``hierarchical { }`` spec, and to ``load_flat_dataset`` (a single pooled
    group, no random effects) otherwise -- the one entry point
    ``estimate_task_parameters`` uses so callers do not need to know which
    shape a given task's data takes.

    A task with no hierarchical posterior spec but source-level
    ``col_mapping`` bindings is a grouped flat estimation. Such a task is
    loaded with a loader-only synthetic hierarchy so observations keep their
    factor labels and per-group covariates can be reduced; the inference task
    itself remains fully pooled and gains no random-effect dimensions.
    """
    grouping_levels = (
        None if task.hierarchical_spec is not None else _flat_grouping_levels(task)
    )
    if task.hierarchical_spec is not None:
        dataset = load_hierarchical_dataset(
            task, model, data_root=data_root, unit_system=unit_system
        )
    elif grouping_levels is not None:
        dataset = load_hierarchical_dataset(
            _synthetic_grouping_task(task, grouping_levels),
            model,
            data_root=data_root,
            unit_system=unit_system,
        )
    else:
        dataset = load_flat_dataset(
            task, model, data_root=data_root, unit_system=unit_system
        )
    likelihoods = {
        mapping.output: task.likelihood_for(mapping)
        for source in task.data.sources
        for mapping in source.observations
    }
    fixed_noise: dict[str, float] = {}
    fixed_noise_proportional: dict[str, float] = {}
    noise_priors: dict[str, PriorSpec] = {}
    sampled_scales: dict[str, SampledNoise] = {}
    noise_proportional_priors: dict[str, PriorSpec] = {}
    for source in task.data.sources:
        for mapping in source.observations:
            override = mapping.likelihood
            if override is None:
                continue
            resolved = likelihoods[mapping.output]
            for declaration, target, destination in (
                (override.noise, "noise", fixed_noise),
                (
                    override.noise_proportional,
                    "noise_proportional",
                    fixed_noise_proportional,
                ),
            ):
                if declaration is None:
                    continue
                if declaration.value is None:
                    if declaration.distribution is None:
                        continue
                    prior = _output_noise_prior(
                        declaration,
                        task,
                        model,
                        mapping.output,
                        proportional=target == "noise_proportional",
                        error_model=resolved.error_model.kind,
                        unit_system=unit_system,
                    )
                    (noise_priors if target == "noise" else noise_proportional_priors)[
                        mapping.output
                    ] = prior
                    continue
                linked = sampled_noise(declaration.value)
                if linked is not None:
                    if target != "noise" or resolved.error_model.kind not in {
                        ErrorModelKind.NORMAL,
                        ErrorModelKind.LOGNORMAL,
                    }:
                        raise ValueError(
                            "sampled noise requires Normal or lognormal error"
                        )
                    source_unit: str | None
                    if linked.source == "prediction":
                        _validate_observed_output(model, linked.parameter)
                        source_unit = _observed_output_unit(model, linked.parameter)
                    else:
                        fitted = {
                            effect.parameter
                            for effect in random_effects_from_task(
                                task, model, unit_system=unit_system
                            )
                        }
                        if linked.parameter not in fitted:
                            raise ValueError(
                                f"noise parameter {linked.parameter!r} is not fitted"
                            )
                        parameter = next(
                            (
                                parameter
                                for parameter in model.parameters
                                if parameter.name == linked.parameter
                            ),
                            None,
                        )
                        if parameter is None:
                            raise ValueError(
                                "sampled noise must reference a model parameter"
                            )
                        source_unit = parameter.unit
                    system = unit_system or default_unit_system()
                    sampled_scales[mapping.output] = linked.with_units(
                        system.parse(source_unit) if source_unit else None,
                        system.parse(
                            "unitless"
                            if resolved.error_model.kind == ErrorModelKind.LOGNORMAL
                            else _observed_output_unit(model, mapping.output)
                        ),
                        system,
                    )
                    continue
                magnitude = _fixed_output_noise_value(
                    declaration.value,
                    model,
                    mapping.output,
                    proportional=target == "noise_proportional",
                    error_model=resolved.error_model.kind,
                    unit_system=unit_system,
                )
                destination[mapping.output] = magnitude
    return replace(
        dataset,
        likelihood_by_output=likelihoods,
        fixed_noise_by_output=fixed_noise,
        fixed_noise_proportional_by_output=fixed_noise_proportional,
        noise_prior_by_output=noise_priors,
        sampled_noise_by_output=sampled_scales,
        noise_proportional_prior_by_output=noise_proportional_priors,
        dose_events=load_dose_events(
            dataset, model, data_root=data_root, unit_system=unit_system
        ),
    )


def _index_unique_times(times: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    unique_times = sorted(set(times))
    if not unique_times:
        msg = "estimation dataset needs at least one sample time"
        raise ValueError(msg)
    time_to_index = {time: index for index, time in enumerate(unique_times)}
    time_index_of_observation = [time_to_index[time] for time in times]
    return (
        np.asarray(unique_times, dtype=float),
        np.asarray(time_index_of_observation, dtype=int),
    )


@dataclass(frozen=True, slots=True)
class _NoiseScalePolicy:
    scale: float | None
    source: str
    by_output: tuple[float, ...]
    relative_by_output: tuple[float, ...]


def _robust_noise_scale(
    observations: np.ndarray,
    times: np.ndarray,
    groups: np.ndarray,
) -> float:
    """Robust residual-scale proxy after local within-group detrending.

    Three-point windows remove a local linear trajectory before estimating
    scale. The residual is standardized by the noise variance of that linear
    contrast. Sparse groups fall back to first differences, which are still
    preferable to pooling the full trajectory spread.
    """
    local_residuals: list[float] = []
    differences: list[float] = []
    for group in np.unique(groups):
        selected = np.flatnonzero(groups == group)
        ordered = selected[np.argsort(times[selected], kind="stable")]
        differences.extend(float(value) for value in np.diff(observations[ordered]))

        for center in range(1, len(ordered) - 1):
            left, middle, right = ordered[center - 1 : center + 2]
            span = times[right] - times[left]
            if not (span > 0.0 and times[left] < times[middle] < times[right]):
                continue
            right_weight = (times[middle] - times[left]) / span
            left_weight = 1.0 - right_weight
            linear_prediction = (
                left_weight * observations[left] + right_weight * observations[right]
            )
            contrast_sd = np.sqrt(1.0 + left_weight**2 + right_weight**2)
            local_residuals.append(
                float((observations[middle] - linear_prediction) / contrast_sd)
            )

    local_candidates = np.asarray(local_residuals, dtype=float)
    if len(local_candidates) >= 2:
        median = float(np.median(local_candidates))
        scale = 1.4826 * float(np.median(np.abs(local_candidates - median)))
        if np.isfinite(scale) and scale > 0.0:
            return scale
        # Exactly linear or constant-curvature trajectories can have identical
        # contrasts. Do not reintroduce their slope through first differences.
        return max(float(np.median(np.abs(observations))) * 1e-6, 1e-6)

    candidates = np.asarray(differences, dtype=float)
    if len(candidates) >= 2:
        median = float(np.median(candidates))
        scale = 1.4826 * float(np.median(np.abs(candidates - median))) / np.sqrt(2.0)
        if np.isfinite(scale) and scale > 0.0:
            return float(scale)

    median = float(np.median(observations))
    scale = 1.4826 * float(np.median(np.abs(observations - median)))
    if np.isfinite(scale) and scale > 0.0:
        return scale
    return max(float(np.median(np.abs(observations))) * 0.1, 1e-6)


def _dataset_noise_spec(
    task: EstimationTaskIR, model: ModelIR, unit_system: UnitSystem | None
) -> NoiseModelIR | None:
    """Give dataset scale metadata the same fixed value used by inference."""
    noise = task.noise
    if noise is None or noise.value is None:
        return noise
    value = noise_spec_from_task(task, model, unit_system=unit_system)
    assert isinstance(value, float)
    return replace(noise, value=NumberIR(value))


_MIXED_PROPORTIONAL_NOISE_SOURCE = (
    "dimensionless_default_with_empirical_absolute_scales"
)


def _output_likelihood_families(
    task: EstimationTaskIR, observed_outputs: Sequence[str]
) -> tuple[ErrorModelKind, ...]:
    by_output = {
        mapping.output: task.likelihood_for(mapping).error_model.kind
        for source in task.data.sources
        for mapping in source.observations
    }
    return tuple(by_output[output] for output in observed_outputs)


def _noise_scale_policy(
    noise: NoiseModelIR | None,
    observations: Sequence[float],
    times: Sequence[float],
    groups: Sequence[int],
    output_indices: Sequence[int],
    output_count: int,
    error_model: ErrorModelKind,
    *,
    output_families: tuple[ErrorModelKind, ...] | None = None,
) -> _NoiseScalePolicy:
    """Resolve and name the scale policy used at the inference boundary."""
    families = (
        (error_model,) * output_count if output_families is None else output_families
    )
    uses_proportional = ErrorModelKind.PROPORTIONAL in families
    if error_model in DISCRETE_ERROR_KINDS and not uses_proportional:
        # Discrete likelihoods have no residual scale, but dataset consumers
        # still require one neutral per-output multiplier so output identity
        # remains aligned under strict zipping.
        return _NoiseScalePolicy(
            None,
            "not_applicable",
            (),
            (1.0,) * output_count,
        )
    if noise is not None and noise.value is not None:
        fixed = _float_value(noise.value)
        if fixed is not None and fixed > 0:
            return _NoiseScalePolicy(
                fixed,
                "declared_fixed",
                (fixed,) * output_count,
                (1.0,) * output_count,
            )
        raise ValueError("fixed noise must be finite and positive")
    if noise is not None and noise.distribution is not None:
        return _NoiseScalePolicy(None, "declared_prior", (), (1.0,) * output_count)
    observed = np.asarray(observations, dtype=float)
    sample_times = np.asarray(times, dtype=float)
    sample_groups = np.asarray(groups, dtype=int)
    sample_outputs = np.asarray(output_indices, dtype=int)
    if not (
        observed.shape
        == sample_times.shape
        == sample_groups.shape
        == sample_outputs.shape
    ):
        raise ValueError("noise-scale inputs must have matching shapes")
    by_output = tuple(
        1.0
        if uses_proportional
        and (family_policy(kind).relative_noise or kind in DISCRETE_ERROR_KINDS)
        else _robust_noise_scale(
            observed[sample_outputs == output],
            sample_times[sample_outputs == output],
            sample_groups[sample_outputs == output],
        )
        for output, kind in enumerate(families)
    )
    if uses_proportional:
        # The implicit shared scale is a dimensionless multiplier. Only the
        # absolute noise components need a factor in the output's units.
        source = (
            _MIXED_PROPORTIONAL_NOISE_SOURCE
            if any(
                kind not in DISCRETE_ERROR_KINDS
                and not family_policy(kind).relative_noise
                for kind in families
            )
            else "dimensionless_default"
        )
        return _NoiseScalePolicy(1.0, source, by_output, by_output)
    scale = by_output[0]
    return _NoiseScalePolicy(
        scale,
        "empirical_robust_within_group_local_detrending",
        by_output,
        tuple(value / scale for value in by_output),
    )


def _sampler_kwargs_from_task(task: EstimationTaskIR) -> dict[str, Any]:
    return dict(sampler_arguments(task.sampler.options, task.sampler.name))


@dataclass(frozen=True, slots=True)
class PreparedEstimationTask:
    """Validated, data-loaded estimation task reusable across sampler runs."""

    model: ModelIR
    dataset: HierarchicalDataset
    effects: tuple[RandomEffectSpec, ...]
    sampler: str
    solver_options: Any
    noise: PriorSpec | float | None
    noise_proportional: PriorSpec | float | None
    error_model: ErrorModelKind
    sampler_options: Mapping[str, Any]
    native_numerics: NativeInferenceNumerics | None = field(
        init=False, default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        # Resolve conditional scope and reject cycles before a prepared task
        # is cached, serialized, or sent to an execution worker.
        _conditional_plan(
            self.effects, {factor.name: factor for factor in self.dataset.factors}
        )
        from kinedym.backends.native_ode import NativeValueSolverOptions
        from kinedym.native_inference_numerics import resolve_native_inference_numerics
        from kinedym.native_nuts import NativeNutsSolverOptions

        if isinstance(
            self.solver_options, (NativeValueSolverOptions, NativeNutsSolverOptions)
        ):
            object.__setattr__(
                self,
                "native_numerics",
                resolve_native_inference_numerics(
                    self.model,
                    tuple(
                        effect.parameter
                        for effect in self.effects
                        if not effect.inference_only
                    ),
                    self.solver_options,
                ),
            )

    def native_start_template(self) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
        """Return the native NUTS/HMC center and coordinate slices for starts."""
        if self.sampler not in {"nuts", "hmc", "random_hmc"}:
            raise ValueError("native_start_template requires a native NUTS/HMC task")
        layout = _build_target_layout(
            self.effects,
            self.dataset,
            noise=self.noise,
            noise_proportional=self.noise_proportional,
            error_model=self.error_model,
            centered_effects=False,
        )
        return layout.initial.copy(), {
            name: (site.start, site.stop) for name, site in layout.slices.items()
        }

    @property
    def cache_key_manifest(self) -> dict[str, object]:
        """Return the structural inputs that identify compiled work.

        Runtime controls such as draw count, warmup count, chain count, and
        seed are intentionally omitted: changing them should reuse the same
        lowered model and executable. Observation values are omitted as well;
        they affect inference, but not the traced computation's shape.
        """
        solver = (
            self.native_numerics.effective_options()
            if self.native_numerics is not None
            else _cache_value(self.solver_options)
        )
        dataset = self.dataset
        return {
            "schema": 5 if self.native_numerics is not None else 4,
            **_proportional_likelihood_metadata(
                dataset.proportional_likelihood_semantics(self.error_model)
            ),
            "model": self.model.to_json(),
            "dataset": {
                "unique_times": [float(value) for value in dataset.unique_times],
                "observation_shape": list(dataset.observations.shape),
                "individual_index_shape": list(dataset.individual_of_observation.shape),
                "time_index_shape": list(dataset.time_index_of_observation.shape),
                "output_index_shape": list(dataset.output_index_of_observation.shape),
                "num_individuals": dataset.num_individuals,
                "factors": [
                    {
                        "name": factor.name,
                        "num_groups": factor.num_groups,
                        "parent": factor.parent,
                        "parent_of_group": list(factor.parent_of_group),
                    }
                    for factor in dataset.factors
                ],
                "observed_outputs": list(dataset.observed_outputs),
                "noise_scales_by_output": dict(dataset.noise_scales_by_output),
                "likelihood_by_output": {
                    name: _cache_value(value)
                    for name, value in dataset.likelihood_by_output.items()
                },
                "fixed_noise_by_output": dict(dataset.fixed_noise_by_output),
                "fixed_noise_proportional_by_output": dict(
                    dataset.fixed_noise_proportional_by_output
                ),
                "noise_prior_by_output": {
                    name: _cache_value(value)
                    for name, value in dataset.noise_prior_by_output.items()
                },
                "sampled_noise_by_output": {
                    name: _cache_value(value)
                    for name, value in dataset.sampled_noise_by_output.items()
                },
                "noise_proportional_prior_by_output": {
                    name: _cache_value(value)
                    for name, value in (
                        dataset.noise_proportional_prior_by_output.items()
                    )
                },
            },
            "effects": _cache_value(self.effects),
            "sampler": self.sampler,
            "chain_method": self.sampler_options.get(
                "chain_method",
                "serial" if self.sampler == "random_walk" else "vectorized",
            ),
            "solver_options": solver,
            "error_model": self.error_model.value,
            "noise": _cache_value(self.noise),
            "noise_proportional": _cache_value(self.noise_proportional),
        }

    @property
    def cache_key(self) -> str:
        """Return a stable digest for compiled estimation-task reuse."""
        encoded = json.dumps(
            self.cache_key_manifest,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_json(self) -> dict[str, object]:
        """Return the versioned, fully lowered estimation-task description.

        The cache manifest identifies traced structure and intentionally omits
        run controls. The durable resolved payload retains both that manifest
        and all sampler controls so a bundle reader can identify the exact
        prepared inference configuration without reparsing source first.
        """
        return {
            "schema": RESOLVED_ESTIMATION_SCHEMA,
            "cache_key": self.cache_key,
            "cache_key_manifest": self.cache_key_manifest,
            "sampler_options": _cache_value(self.sampler_options),
            "precision_diagnostics_policy": JOINT_DIAGNOSTICS_POLICY,
            "native_numerics": (
                self.native_numerics.to_json()
                if self.native_numerics is not None
                else None
            ),
            **_coordinate_metadata(
                _hierarchy_coordinates(
                    self.model,
                    self.dataset,
                    self.effects,
                    centered=bool(self.sampler_options.get("centered_effects", False)),
                )
            ),
        }

    def run(self, **overrides: Any) -> HierarchicalEstimateResult:
        options = {**self.sampler_options, **overrides}
        from kinedym.backends.native_ode import NativeOdeModel, NativeValueSolverOptions
        from kinedym.native_inference_numerics import NativeInferenceNumerics

        solver_options = self.solver_options
        native_numerics = None
        if isinstance(solver_options, NativeValueSolverOptions):
            native_numerics = self.native_numerics
            native = options.get("native_model")
            if isinstance(native, NativeOdeModel):
                solver_options = NativeValueSolverOptions(
                    rtol=native.rtol, atol=native.atol, max_step=native.max_step
                )
                native_numerics = NativeInferenceNumerics(
                    solver_options, native.resolved_atol, None
                )
        result = estimate_hierarchical_parameters(
            self.model,
            self.dataset,
            self.effects,
            noise=self.noise,
            noise_proportional=self.noise_proportional,
            error_model=self.error_model,
            sampler_kind=self.sampler,
            solver_options=solver_options,
            **options,
        )
        if native_numerics is not None:
            result = replace(
                result,
                target_preparation={
                    **(result.target_preparation or {}),
                    "native_numerics": native_numerics.to_json(),
                },
            )
        return result

    def run_checkpointed(
        self,
        path: str | Path,
        *,
        resume: bool = False,
        every: int = 100,
        **overrides: Any,
    ) -> HierarchicalEstimateResult:
        """Run a native task with atomic checkpoints between draw rounds."""
        from kinedym.demetropolisz import DEMetropolisZRun
        from kinedym.sampler_checkpoint import (
            load_demetropolisz_checkpoint,
            load_native_hmc_checkpoint,
            load_native_nuts_checkpoint,
            load_native_random_hmc_checkpoint,
            load_random_walk_checkpoint,
            save_demetropolisz_checkpoint,
            save_native_hmc_checkpoint,
            save_native_nuts_checkpoint,
            save_native_random_hmc_checkpoint,
            save_random_walk_checkpoint,
        )
        from kinedym.sampling import RandomWalkRun

        options = {**self.sampler_options, **overrides}
        if self.sampler not in {
            "random_walk",
            "demetropolisz",
            "nuts",
            "hmc",
            "random_hmc",
        }:
            raise ValueError(
                "task checkpointing supports native random walk, "
                "DEMetropolisZ, NUTS, HMC, and random HMC"
            )
        if isinstance(every, bool) or every < 2:
            raise ValueError("checkpoint interval must be at least two draws")
        destination = Path(path)
        if resume and not destination.is_file():
            raise ValueError("checkpoint to resume does not exist")
        if not resume and destination.exists():
            raise ValueError("checkpoint already exists; use resume to continue it")
        options.setdefault("retain_log_likelihood", False)
        inference = resolve_inference_profile(
            options.get("profile", "smoke"),
            draws=options.get("draws"),
            tune=options.get("tune"),
            chains=options.get("chains"),
            r_hat_threshold=options.get("r_hat_threshold"),
            ess_threshold=options.get("ess_threshold"),
            mcse_sd_ratio_threshold=options.get("mcse_sd_ratio_threshold"),
            convergence_rhat_max=options.get("convergence_rhat_max"),
            convergence_ess_min=options.get("convergence_ess_min"),
            convergence_tail_ess_min=options.get("convergence_tail_ess_min"),
            convergence_mcse_sd_max=options.get("convergence_mcse_sd_max"),
        )
        if options.get("initial_positions") is not None:
            if self.sampler not in {"nuts", "hmc", "random_hmc", "demetropolisz"}:
                raise ValueError(
                    "initial_positions requires native NUTS, HMC, or DEMetropolisZ"
                )
            if self.sampler == "demetropolisz":
                center = _build_target_layout(
                    self.effects,
                    self.dataset,
                    noise=self.noise,
                    noise_proportional=self.noise_proportional,
                    error_model=self.error_model,
                    centered_effects=False,
                ).initial
            else:
                center, _ = self.native_start_template()
            starts = np.asarray(options["initial_positions"], dtype=float)
            if starts.shape != (inference.chains, center.size) or not np.all(
                np.isfinite(starts)
            ):
                raise ValueError(
                    "initial_positions must be finite with shape "
                    "(chains, dimensions) in native coordinates"
                )
            options["initial_positions"] = starts
        if options.get("max_draws") is not None and every != inference.draws:
            raise ValueError(
                "adaptive checkpoint interval must equal the draw round size"
            )
        hmc = self.sampler in {"hmc", "random_hmc"}
        hamiltonian = hmc or self.sampler == "nuts"
        role_bound_cache = False
        if any(
            effect.parameter == "sigma" or effect.parameter.startswith("sigma_")
            for effect in self.effects
        ):
            legacy_fallback = self.sampler == "random_walk" and (
                not options.get("use_prepared_target", True)
                or not options.get("optimize_target", True)
            )
            cache_layout = _build_target_layout(
                self.effects,
                self.dataset,
                noise=self.noise,
                noise_proportional=self.noise_proportional,
                error_model=self.error_model,
                centered_effects=bool(options.get("centered_effects", False)),
            )
            noise_names = {name for name, _ in cache_layout.observation_noise_sites}
            legacy_misclassified_site = legacy_fallback and any(
                name.startswith("sigma_") and name not in noise_names
                for name, _ in (*cache_layout.positive_sites, *cache_layout.real_sites)
            )
            role_bound_cache = legacy_misclassified_site or any(
                "[" in name for name in noise_names
            )
        changed_adaptive_policy = (
            hamiltonian
            and options.get("max_draws") is not None
            and (
                inference.r_hat_threshold,
                inference.ess_threshold,
                inference.tail_ess_threshold,
                inference.mcse_sd_ratio_threshold,
            )
            != (
                options.get("convergence_rhat_max", 1.01),
                options.get("convergence_ess_min", 400.0),
                options.get("convergence_tail_ess_min", 400.0),
                options.get("convergence_mcse_sd_max", 0.05),
            )
        )
        legacy_schema = (
            "kinedym.estimation-checkpoint-target/v2"
            if self.native_numerics is not None
            else "kinedym.estimation-checkpoint-target/v1"
        )
        identity_payload = {
            "schema": "kinedym.estimation-checkpoint-target/v3"
            if hamiltonian
            else legacy_schema,
            **({"hamiltonian_density": "forward_sensitivity"} if hamiltonian else {}),
            **({"adaptive_precision_policy": "v2"} if changed_adaptive_policy else {}),
            **_proportional_likelihood_metadata(
                self.dataset.proportional_likelihood_semantics(self.error_model)
            ),
            **({"value_cache_site_roles": "v2"} if role_bound_cache else {}),
            "precision_diagnostics_policy": JOINT_DIAGNOSTICS_POLICY,
            "model": self.model.to_json(),
            "dataset": _checkpoint_value(self.dataset),
            "effects": _checkpoint_value(self.effects),
            "sampler": self.sampler,
            "solver_options": (
                self.native_numerics.effective_options()
                if self.native_numerics is not None
                else _checkpoint_value(self.solver_options)
            ),
            "noise": _checkpoint_value(self.noise),
            "noise_proportional": _checkpoint_value(self.noise_proportional),
            "error_model": self.error_model.value,
            "options": _checkpoint_value(
                {name: value for name, value in options.items() if name != "workers"}
                if hmc
                else options
            ),
            "resolved_inference": _checkpoint_value(inference),
            "every": every,
        }
        identity = _checkpoint_target_identity(identity_payload)
        compatible_identities: tuple[str, ...] = ()
        if hmc:
            # Historical HMC admitted only one worker. Keep both the omitted
            # default and explicit workers=1 identities, with every other
            # target/kernel option unchanged. Environment checks still apply.
            legacy_options = {
                name: value for name, value in options.items() if name != "workers"
            }
            compatible_identities = tuple(
                _checkpoint_target_identity(
                    {
                        **{
                            name: value
                            for name, value in identity_payload.items()
                            if name != "hamiltonian_density"
                        },
                        "schema": legacy_schema,
                        "options": _checkpoint_value(legacy),
                    }
                )
                for legacy in (legacy_options, {**legacy_options, "workers": 1})
            )
        state: RandomWalkRun | NativeNutsRun | DEMetropolisZRun | None = None
        if resume:
            if self.sampler == "random_walk":
                state = load_random_walk_checkpoint(
                    destination, target_identity=identity
                )
            elif self.sampler == "demetropolisz":
                state = load_demetropolisz_checkpoint(
                    destination, target_identity=identity
                )
            elif self.sampler == "nuts":
                state = load_native_nuts_checkpoint(
                    destination, target_identity=identity
                )
            elif self.sampler == "random_hmc":
                state = load_native_random_hmc_checkpoint(
                    destination,
                    target_identity=identity,
                    compatible_target_identities=compatible_identities,
                )
            else:
                state = load_native_hmc_checkpoint(
                    destination,
                    target_identity=identity,
                    compatible_target_identities=compatible_identities,
                )
            if state.samples.shape[0] != inference.chains:
                raise ValueError("checkpoint chain count differs from estimation task")

        def save(run: RandomWalkRun | NativeNutsRun | DEMetropolisZRun) -> None:
            if isinstance(run, RandomWalkRun):
                save_random_walk_checkpoint(destination, run, target_identity=identity)
            elif isinstance(run, DEMetropolisZRun):
                save_demetropolisz_checkpoint(
                    destination, run, target_identity=identity
                )
            elif self.sampler == "nuts":
                save_native_nuts_checkpoint(destination, run, target_identity=identity)
            elif self.sampler == "random_hmc":
                save_native_random_hmc_checkpoint(
                    destination, run, target_identity=identity
                )
            else:
                save_native_hmc_checkpoint(destination, run, target_identity=identity)

        return self.run(
            **options,
            _checkpoint_state=state,
            _checkpoint_every=every,
            _checkpoint_callback=save,
        )


def _cache_value(value: Any) -> object:
    """Convert lowered dataclasses and enum values to canonical JSON data."""
    if isinstance(value, float) and not np.isfinite(value):
        # Solver controls such as max_step legitimately default to infinity.
        # Keep a typed sentinel so bundle JSON stays strict and cache keys
        # cannot confuse that value with a user-provided string.
        return {
            "__float__": "nan" if np.isnan(value) else "inf" if value > 0 else "-inf"
        }
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "value") and isinstance(value.value, str):
        return value.value
    if isinstance(value, Mapping):
        return {
            str(key): _cache_value(item)
            for key, item in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_cache_value(item) for item in value]
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if is_dataclass(value) and not isinstance(value, type):
        # `span` is source-file position metadata (offsets/line/column): two
        # expressions with identical meaning get different spans whenever
        # unrelated text earlier in the source shifts (e.g. a different
        # prior's argument list length), which would otherwise make the
        # cache key sensitive to source layout instead of traced structure.
        return {
            item.name: _cache_value(getattr(value, item.name))
            for item in identity_fields(value)
            if item.name != "span"
        }
    raise TypeError(f"cannot serialize {type(value).__name__} for cache key")


def _proportional_likelihood_metadata(semantics: str | None) -> dict[str, str]:
    return {"proportional_likelihood_semantics": semantics} if semantics else {}


def _checkpoint_target_identity(payload: Mapping[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def _checkpoint_value(value: object) -> object:
    """Canonical target input, including data values omitted by compile cache keys."""
    if isinstance(value, np.ndarray):
        return {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "sha256": hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest(),
        }
    if isinstance(value, np.generic):
        return _checkpoint_value(value.item())
    if isinstance(value, Enum):
        return _checkpoint_value(value.value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return _cache_value(value)
    if isinstance(value, Mapping):
        return {
            str(key): _checkpoint_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_checkpoint_value(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _checkpoint_value(getattr(value, item.name))
            for item in identity_fields(value)
            if item.name != "span"
        }
    raise TypeError(f"cannot identify checkpoint input {type(value).__name__}")


def prepare_estimation_task(
    task: EstimationTaskIR,
    model: ModelIR,
    *,
    data_root: str | Path = ".",
    unit_system: UnitSystem | None = None,
    legacy_implicit_scipy: bool = False,
) -> PreparedEstimationTask:
    """Validate and lower a task once for repeated estimation runs."""
    from kinedym.backends.scipy import ScipySolverOptions
    from kinedym.diagnostics import (
        InputBindingError,
        MissingInputError,
        SolverConfigurationError,
    )
    from kinedym.native_nuts import NativeNutsSolverOptions
    from kinedym.stochastic_outputs import has_random_outputs

    if has_random_outputs(model):
        raise ValueError(
            "random output functions cannot be used in estimation; "
            "use an observation likelihood"
        )

    try:
        solver_options = task_integration_solver_options(
            task,
            model,
            legacy_implicit_scipy=legacy_implicit_scipy,
        )
    except ValueError as error:
        raise SolverConfigurationError(str(error)) from error
    if (
        model.root_events
        and isinstance(solver_options, ScipySolverOptions)
        and np.isinf(solver_options.max_step)
    ):
        raise SolverConfigurationError(
            "SciPy estimation with root events requires finite integration "
            "max_step to resolve the fastest expected guard variation"
        )
    if (
        model.root_events
        and isinstance(solver_options, NativeNutsSolverOptions)
        and solver_options.max_step is None
    ):
        raise SolverConfigurationError(
            "native estimation with root events requires finite integration "
            "max_step to resolve the fastest expected guard variation"
        )
    from kinedym.backends.native_ode import NativeValueSolverOptions

    if (
        model.root_events
        and isinstance(solver_options, NativeValueSolverOptions)
        and solver_options.max_step is None
    ):
        raise SolverConfigurationError(
            "native estimation with root events requires finite integration "
            "max_step to resolve the fastest expected guard variation"
        )
    try:
        dataset = load_estimation_dataset(
            task, model, data_root=data_root, unit_system=unit_system
        )
    except FileNotFoundError as error:
        raise MissingInputError(str(error)) from error
    except (OSError, ValueError) as error:
        raise InputBindingError(str(error)) from error
    return PreparedEstimationTask(
        model=model,
        dataset=dataset,
        effects=random_effects_from_task(task, model, unit_system=unit_system),
        sampler=task.sampler.name,
        solver_options=solver_options,
        noise=noise_spec_from_task(task, model, unit_system=unit_system),
        noise_proportional=noise_spec_from_task(
            task, model, proportional=True, unit_system=unit_system
        ),
        error_model=(
            task.error_model.kind
            if task.error_model is not None
            else ErrorModelKind.NORMAL
        ),
        sampler_options=_sampler_kwargs_from_task(task),
    )


def estimate_task_parameters(
    task: EstimationTaskIR,
    model: ModelIR,
    *,
    data_root: str | Path = ".",
    unit_system: UnitSystem | None = None,
) -> HierarchicalEstimateResult:
    """Run a checked ``estimate { }`` task end to end.

    This is the execution bridge a DSL ``estimate { }`` block describes: it
    loads the task's data (hierarchical or flat, see
    ``load_estimation_dataset``), lowers its priors into engine specs (see
    ``random_effects_from_task``), and fits them with
    ``estimate_hierarchical_parameters``. A task with no ``hierarchical { }``
    spec still runs -- as a flat, fully pooled fit over the same engine
    (zero random-effect levels, one population group) -- rather than having
    no execution path at all.

    Sampler, integration, and numerical options are validated against
    executable combinations. NUTS and HMC use native Mici samplers on compiled
    LSODA sensitivities; random walk and DEMetropolisZ use compiled LSODA or
    SciPy integration.
    """
    return prepare_estimation_task(
        task, model, data_root=data_root, unit_system=unit_system
    ).run()


def generate_nested_decay_dataset(
    *,
    k_mu: float = 0.2,
    omega_study: float = 0.25,
    omega_individual: float = 0.15,
    num_studies: int = 4,
    individuals_per_study: int = 6,
    initial_amount: float = 100.0,
    sigma: float = 0.5,
    times: np.ndarray | None = None,
    seed: int = 20260903,
) -> HierarchicalDataset:
    """Synthetic population -> study -> individual exponential-decay data.

    Each study draws a log-normal offset from the population typical rate
    (spread ``omega_study``); each individual within a study draws a further
    log-normal offset (spread ``omega_individual``). The per-individual rate
    generates a noisy decay curve. The known ``k_mu``/``omega_*`` are stored
    on the dataset ``truth`` so recovery can be asserted directly.
    """
    sample_times = (
        np.asarray(times, dtype=float)
        if times is not None
        else np.linspace(0.0, 12.0, 13)
    )
    rng = np.random.default_rng(seed)
    log_mu = np.log(k_mu)

    num_individuals = num_studies * individuals_per_study
    study_offsets = rng.normal(0.0, omega_study, size=num_studies)
    parent_of_individual: list[int] = []
    times_list: list[float] = []
    observations: list[float] = []
    individual_of_observation: list[int] = []
    time_index_of_observation: list[int] = []

    individual = 0
    for study in range(num_studies):
        for _ in range(individuals_per_study):
            eta = rng.normal(0.0, omega_individual)
            log_k = log_mu + study_offsets[study] + eta
            k = float(np.exp(log_k))
            exact = initial_amount * np.exp(-k * sample_times)
            noisy = exact + rng.normal(0.0, sigma, size=len(sample_times))
            for time_index in range(len(sample_times)):
                times_list.append(float(sample_times[time_index]))
                observations.append(float(noisy[time_index]))
                individual_of_observation.append(individual)
                time_index_of_observation.append(time_index)
            parent_of_individual.append(study)
            individual += 1

    factors = (
        FactorIR(name="study", num_groups=num_studies, parent=None),
        FactorIR(
            name="individual",
            num_groups=num_individuals,
            parent="study",
            parent_of_group=tuple(parent_of_individual),
        ),
    )
    return HierarchicalDataset(
        times=np.asarray(times_list, dtype=float),
        observations=np.asarray(observations, dtype=float),
        initial_amount=initial_amount,
        sigma=sigma,
        factors=factors,
        individual_of_observation=np.asarray(individual_of_observation, dtype=int),
        time_index_of_observation=np.asarray(time_index_of_observation, dtype=int),
        unique_times=sample_times,
        observed_output="amount",
        truth={
            "k_mu": k_mu,
            "k_omega_study": omega_study,
            "k_omega_individual": omega_individual,
        },
    )


def generate_deep_decay_dataset(
    *,
    k_mu: float = 0.2,
    levels: Sequence[tuple[str, int, float]] = (
        ("species", 2, 0.30),
        ("study", 3, 0.20),
        ("individual", 4, 0.15),
    ),
    initial_amount: float = 100.0,
    sigma: float = 0.5,
    times: np.ndarray | None = None,
    seed: int = 20260905,
) -> HierarchicalDataset:
    """Synthetic exponential-decay data nested over an arbitrary spine.

    ``levels`` is the coarse->fine spine as ``(name, branching_factor,
    omega)`` triples: each group at a level fans out into ``branching_factor``
    child groups at the next, and contributes a log-normal offset with spread
    ``omega`` to every descendant individual's rate. The per-individual rate
    then generates a noisy decay curve. The known ``k_mu`` and each
    ``k_omega_<name>`` land on the dataset ``truth`` so a deep-hierarchy fit
    can assert recovery directly -- the >=3-level analog of
    ``generate_nested_decay_dataset``.
    """
    if len(levels) < 2:
        msg = "generate_deep_decay_dataset needs at least two nested levels"
        raise ValueError(msg)
    sample_times = (
        np.asarray(times, dtype=float)
        if times is not None
        else np.linspace(0.0, 12.0, 13)
    )
    rng = np.random.default_rng(seed)
    log_mu = np.log(k_mu)

    # Walk the spine coarse->fine, expanding a list of "paths": each path is a
    # tuple of group indices, one per level visited so far, and carries the
    # cumulative sum of that branch's sampled offsets.
    paths: list[tuple[tuple[int, ...], float]] = [((), 0.0)]
    parent_codes_by_level: list[list[int]] = []
    for _name, branching, omega in levels:
        next_paths: list[tuple[tuple[int, ...], float]] = []
        parent_codes: list[int] = []
        for parent_code, (prefix, cum_offset) in enumerate(paths):
            for child in range(branching):
                offset = float(rng.normal(0.0, omega))
                next_paths.append(((*prefix, child), cum_offset + offset))
                parent_codes.append(parent_code)
        parent_codes_by_level.append(parent_codes)
        paths = next_paths

    times_list: list[float] = []
    observations: list[float] = []
    individual_of_observation: list[int] = []
    time_index_of_observation: list[int] = []
    for individual, (_prefix, cum_offset) in enumerate(paths):
        k = float(np.exp(log_mu + cum_offset))
        exact = initial_amount * np.exp(-k * sample_times)
        noisy = exact + rng.normal(0.0, sigma, size=len(sample_times))
        for time_index in range(len(sample_times)):
            times_list.append(float(sample_times[time_index]))
            observations.append(float(noisy[time_index]))
            individual_of_observation.append(individual)
            time_index_of_observation.append(time_index)

    factors: list[FactorIR] = []
    for depth, (name, _branching, _omega) in enumerate(levels):
        num_groups = len(parent_codes_by_level[depth])
        if depth == 0:
            factors.append(FactorIR(name=name, num_groups=num_groups, parent=None))
        else:
            factors.append(
                FactorIR(
                    name=name,
                    num_groups=num_groups,
                    parent=levels[depth - 1][0],
                    parent_of_group=tuple(parent_codes_by_level[depth]),
                )
            )

    truth = {"k_mu": k_mu}
    for name, _branching, omega in levels:
        truth[f"k_omega_{name}"] = omega
    return HierarchicalDataset(
        times=np.asarray(times_list, dtype=float),
        observations=np.asarray(observations, dtype=float),
        initial_amount=initial_amount,
        sigma=sigma,
        factors=tuple(factors),
        individual_of_observation=np.asarray(individual_of_observation, dtype=int),
        time_index_of_observation=np.asarray(time_index_of_observation, dtype=int),
        unique_times=sample_times,
        observed_output="amount",
        truth=truth,
    )
