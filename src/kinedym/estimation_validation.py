"""Validation shared by estimation checking and execution."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from kinedym.backends.solver_options import (
    NativeNutsSolverOptions,
    NativeValueSolverOptions,
    ScipySolverOptions,
)
from kinedym.dataclass_identity import OMIT_WHEN_DEFAULT
from kinedym.distributions import (
    PRIOR_DISTRIBUTIONS,
    SCALE_ARGUMENTS,
    distribution_argument_unit,
    normalize_lognormal_parameters,
    normalize_truncated_lognormal_parameters,
)
from kinedym.estimation_qualification import align_precision_protocol
from kinedym.ir import (
    EstimationIntegrationIR,
    EstimationTaskIR,
    ExpressionIR,
    ModelIR,
    NameIR,
    NumberIR,
)
from kinedym.native_tolerance_authoring import sensitivity_tolerance, state_tolerance
from kinedym.prior_expressions import PriorExpressionContext, prior_argument_value
from kinedym.units import Unit, UnitSystem, default_unit_system

type EstimationSolverOptions = (
    ScipySolverOptions | NativeValueSolverOptions | NativeNutsSolverOptions
)


@dataclass(frozen=True, slots=True)
class SamplerOptionSpec:
    """Static declaration for one sampler option."""

    kind: Literal["integer", "number", "boolean", "name"]
    minimum: float | None
    samplers: frozenset[str]


_COMMON_SAMPLERS = frozenset(
    {"nuts", "hmc", "random_hmc", "random_walk", "demetropolisz"}
)
_HAMILTONIAN_SAMPLERS = frozenset({"nuts", "hmc", "random_hmc"})

SAMPLER_OPTION_SPECS: Mapping[str, SamplerOptionSpec] = {
    "draws": SamplerOptionSpec("integer", 2, _COMMON_SAMPLERS),
    "tune": SamplerOptionSpec("integer", 1, _COMMON_SAMPLERS),
    "chains": SamplerOptionSpec("integer", 1, _COMMON_SAMPLERS),
    "seed": SamplerOptionSpec("integer", 0, _COMMON_SAMPLERS),
    "max_draws": SamplerOptionSpec("integer", 2, _COMMON_SAMPLERS),
    "convergence_rhat_max": SamplerOptionSpec("number", 1, _COMMON_SAMPLERS),
    "convergence_ess_min": SamplerOptionSpec("number", 0, _COMMON_SAMPLERS),
    "convergence_tail_ess_min": SamplerOptionSpec("number", 0, _COMMON_SAMPLERS),
    "convergence_mcse_sd_max": SamplerOptionSpec("number", 0, _COMMON_SAMPLERS),
    "max_tree_depth": SamplerOptionSpec("integer", 1, frozenset({"nuts"})),
    "num_steps": SamplerOptionSpec("integer", 1, frozenset({"hmc"})),
    "min_steps": SamplerOptionSpec("integer", 1, frozenset({"random_hmc"})),
    "max_steps": SamplerOptionSpec("integer", 1, frozenset({"random_hmc"})),
    "target_accept_prob": SamplerOptionSpec(
        "number", 0, _COMMON_SAMPLERS - {"demetropolisz"}
    ),
    "trajectory_length": SamplerOptionSpec("number", 0, frozenset({"hmc"})),
    "step_size": SamplerOptionSpec("number", 0, _HAMILTONIAN_SAMPLERS),
    "proposal_scale": SamplerOptionSpec("number", 0, frozenset({"random_walk"})),
    "adaptation_rate": SamplerOptionSpec("number", 0, frozenset({"random_walk"})),
    "initialize_from_map": SamplerOptionSpec(
        "boolean", None, frozenset({"random_walk", "demetropolisz"})
    ),
    "r_hat_threshold": SamplerOptionSpec("number", 1, _COMMON_SAMPLERS),
    "ess_threshold": SamplerOptionSpec("number", 0, _COMMON_SAMPLERS),
    "mcse_sd_ratio_threshold": SamplerOptionSpec("number", 0, _COMMON_SAMPLERS),
    "dense_mass": SamplerOptionSpec("boolean", None, _HAMILTONIAN_SAMPLERS),
    "auto_mass": SamplerOptionSpec("boolean", None, frozenset({"nuts"})),
    "joint_adaptation": SamplerOptionSpec("boolean", None, frozenset({"nuts"})),
    "chain_method": SamplerOptionSpec("name", None, _HAMILTONIAN_SAMPLERS),
    "profile": SamplerOptionSpec("name", None, _COMMON_SAMPLERS),
}


@dataclass(frozen=True, slots=True)
class IntegrationOptionSpec:
    """Static declaration for one backend integration option."""

    kind: Literal[
        "number", "boolean", "name", "state_tolerance", "sensitivity_tolerance"
    ]


INTEGRATION_OPTION_SPECS: Mapping[str, Mapping[str, IntegrationOptionSpec]] = {
    "lsoda": {
        "rtol": IntegrationOptionSpec("number"),
        "atol": IntegrationOptionSpec("state_tolerance"),
        "max_step": IntegrationOptionSpec("number"),
        "sensitivity_rtol": IntegrationOptionSpec("number"),
        "sensitivity_atol": IntegrationOptionSpec("sensitivity_tolerance"),
        "sensitivity_linear_solver": IntegrationOptionSpec("name"),
    },
    "scipy": {
        "method": IntegrationOptionSpec("name"),
        "rtol": IntegrationOptionSpec("number"),
        "atol": IntegrationOptionSpec("number"),
        "fixed_step": IntegrationOptionSpec("number"),
        "max_step": IntegrationOptionSpec("number"),
    },
}


@dataclass(frozen=True, slots=True)
class InferenceProfile:
    """Named defaults for sampler effort and health interpretation."""

    name: str
    draws: int
    tune: int
    chains: int
    r_hat_threshold: float
    ess_threshold: float
    mcse_sd_ratio_threshold: float


INFERENCE_PROFILES: Mapping[str, InferenceProfile] = {
    "smoke": InferenceProfile("smoke", 600, 600, 2, 1.01, 400.0, 0.05),
    "release": InferenceProfile("release", 600, 600, 4, 1.01, 400.0, 0.05),
}


@dataclass(frozen=True, slots=True)
class ResolvedInferenceProfile:
    """A profile after task/API/CLI overrides have been applied."""

    profile: str
    draws: int
    tune: int
    chains: int
    r_hat_threshold: float
    ess_threshold: float
    mcse_sd_ratio_threshold: float
    overrides: Mapping[str, int | float] = field(default_factory=dict)
    tail_ess_override: float | None = field(default=None, metadata=OMIT_WHEN_DEFAULT)

    @property
    def tail_ess_threshold(self) -> float:
        return (
            self.ess_threshold
            if self.tail_ess_override is None
            else self.tail_ess_override
        )

    def to_json(self) -> dict[str, object]:
        return {
            "profile": self.profile,
            "draws": self.draws,
            "tune": self.tune,
            "chains": self.chains,
            "r_hat_threshold": self.r_hat_threshold,
            "ess_threshold": self.ess_threshold,
            **(
                {"tail_ess_threshold": self.tail_ess_override}
                if self.tail_ess_override is not None
                else {}
            ),
            "mcse_sd_ratio_threshold": self.mcse_sd_ratio_threshold,
            "overrides": dict(self.overrides),
        }


def resolve_inference_profile(
    profile: str = "smoke",
    *,
    draws: int | None = None,
    tune: int | None = None,
    chains: int | None = None,
    r_hat_threshold: float | None = None,
    ess_threshold: float | None = None,
    mcse_sd_ratio_threshold: float | None = None,
    convergence_rhat_max: float | None = None,
    convergence_ess_min: float | None = None,
    convergence_tail_ess_min: float | None = None,
    convergence_mcse_sd_max: float | None = None,
) -> ResolvedInferenceProfile:
    """Resolve and validate named inference defaults plus explicit overrides."""
    if profile not in INFERENCE_PROFILES:
        supported = ", ".join(sorted(INFERENCE_PROFILES))
        raise ValueError(f"inference profile must be one of {supported}")
    defaults = INFERENCE_PROFILES[profile]
    supplied: dict[str, int | float | None] = {
        "draws": draws,
        "tune": tune,
        "chains": chains,
        "r_hat_threshold": r_hat_threshold,
        "ess_threshold": ess_threshold,
        "mcse_sd_ratio_threshold": mcse_sd_ratio_threshold,
    }
    for name, value in (
        ("r_hat_threshold", convergence_rhat_max),
        ("ess_threshold", convergence_ess_min),
        ("mcse_sd_ratio_threshold", convergence_mcse_sd_max),
    ):
        if value is not None:
            if supplied[name] is not None and supplied[name] != value:
                raise ValueError(f"{name} differs from its convergence threshold")
            supplied[name] = value
    resolved: dict[str, int | float] = {
        name: getattr(defaults, name) if value is None else value
        for name, value in supplied.items()
    }
    for name, minimum in (("draws", 2), ("tune", 1), ("chains", 1)):
        value = resolved[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    for name in ("ess_threshold", "mcse_sd_ratio_threshold"):
        value = float(resolved[name])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if convergence_tail_ess_min is not None and (
        not math.isfinite(convergence_tail_ess_min) or convergence_tail_ess_min <= 0
    ):
        raise ValueError("convergence_tail_ess_min must be finite and positive")
    resolved_r_hat = float(resolved["r_hat_threshold"])
    if not math.isfinite(resolved_r_hat) or resolved_r_hat < 1.0:
        raise ValueError("r_hat_threshold must be finite and at least 1")
    overrides = {name: value for name, value in supplied.items() if value is not None}
    return ResolvedInferenceProfile(
        profile=profile,
        draws=int(resolved["draws"]),
        tune=int(resolved["tune"]),
        chains=int(resolved["chains"]),
        r_hat_threshold=resolved_r_hat,
        ess_threshold=float(resolved["ess_threshold"]),
        mcse_sd_ratio_threshold=float(resolved["mcse_sd_ratio_threshold"]),
        overrides=overrides,
        tail_ess_override=(
            convergence_tail_ess_min
            if convergence_tail_ess_min != resolved["ess_threshold"]
            else None
        ),
    )


def estimation_chain_count(
    sampler_options: Mapping[str, int | float | bool | str],
) -> int:
    """Return the number of chains selected by the profile and overrides."""
    profile = sampler_options.get("profile", "smoke")
    chains = sampler_options.get("chains")
    if not isinstance(profile, str):
        raise ValueError("inference profile must be a name")
    if chains is not None and not isinstance(chains, int):
        raise ValueError("chains must be an integer >= 1")
    return resolve_inference_profile(profile, chains=chains).chains


def validate_estimation_workers(
    workers: int, sampler_options: Mapping[str, int | float | bool | str]
) -> None:
    """Check a Run's process budget against its resolved chain count."""
    chains = estimation_chain_count(sampler_options)
    if (
        isinstance(workers, bool)
        or not isinstance(workers, int)
        or not 1 <= workers <= chains
    ):
        raise ValueError("workers must be an integer between 1 and chains")


DSL_SAMPLERS = frozenset({"nuts", "hmc", "random_hmc", "random_walk", "demetropolisz"})

SCIPY_ESTIMATION_METHODS = frozenset(
    {"LSODA", "RK45", "RK23", "DOP853", "Radau", "BDF"}
)


BOUNDED_PRIOR_FAMILIES = frozenset({"uniform", "truncnormal"})
ESTIMATION_PRIOR_SUPPORTS = frozenset({"positive", "real"})


def _prior_number(
    value: object,
    name: str,
    *,
    expected_unit: str | Unit | None = None,
    unit_system: UnitSystem | None = None,
    scale_only: bool = False,
    context: PriorExpressionContext | None = None,
) -> float:
    system = unit_system or default_unit_system()
    target = (
        system.parse(expected_unit) if isinstance(expected_unit, str) else expected_unit
    )
    return prior_argument_value(
        value,
        name,
        expected_unit=target,
        unit_system=system,
        scale_only=scale_only,
        context=context,
    )


def estimation_prior_parameters(
    distribution: str,
    arguments: Sequence[object],
    named_arguments: Mapping[str, object],
    *,
    parameter_unit: str | Unit | None = None,
    unit_system: UnitSystem | None = None,
    context: PriorExpressionContext | None = None,
) -> dict[str, float]:
    """Validate and lower one estimation prior call to finite floats.

    ``lognormal`` is handled specially and always returned as the canonical
    ``{"meanlog", "sdlog"}`` pair, whichever spelling the caller used. That
    parameterization is now shared with forward Monte Carlo, so the same
    ``lognormal(meanlog =, sdlog =)`` / ``lognormal(gm =, gsd =)`` call means
    the same thing in a `priors` block and a `vary` block.
    """
    family = distribution.lower()
    numeric_arguments = {
        name: value for name, value in named_arguments.items() if name != "support"
    }
    system = unit_system or default_unit_system()

    def expected_unit(name: str) -> Unit | None:
        return distribution_argument_unit(family, name, parameter_unit, system)

    if family in {"lognormal", "trunclognormal"}:
        if arguments:
            raise ValueError(f"{family} prior arguments must be named")
        reduced = {
            name: _prior_number(
                value,
                name,
                expected_unit=expected_unit(name),
                unit_system=system,
                scale_only=name in SCALE_ARGUMENTS,
                context=context,
            )
            for name, value in numeric_arguments.items()
        }
        parameters = (
            normalize_lognormal_parameters(reduced)
            if family == "lognormal"
            else normalize_truncated_lognormal_parameters(reduced)
        )
        estimation_prior_support(family, named_arguments, parameters=parameters)
        return parameters
    schema = PRIOR_DISTRIBUTIONS.get(family)
    if schema is None:
        supported = ", ".join(PRIOR_DISTRIBUTIONS)
        raise ValueError(f"unsupported prior distribution {family!r}; use {supported}")
    if arguments:
        raise ValueError(f"{family} prior arguments must be named")
    provided = set(numeric_arguments)
    allowed = schema.required | schema.optional
    missing = sorted(schema.required - provided)
    unknown = sorted(provided - allowed)
    if missing:
        raise ValueError(f"{family} prior is missing argument(s): {', '.join(missing)}")
    if unknown:
        if set(unknown) <= {"lower", "upper"}:
            raise ValueError(
                f"explicit bounds are not supported for a {family!r} prior; "
                "use truncnormal for a bounded normal"
            )
        raise ValueError(
            f"{family} prior has unknown argument(s): {', '.join(unknown)}"
        )

    parameters = {
        name: _prior_number(
            value,
            name,
            expected_unit=expected_unit(name),
            unit_system=system,
            scale_only=name in SCALE_ARGUMENTS,
            context=context,
        )
        for name, value in numeric_arguments.items()
    }
    for name in schema.positive:
        if parameters[name] <= 0:
            raise ValueError(f"{family} prior argument {name!r} must be positive")
    lower = parameters.get("lower")
    upper = parameters.get("upper")
    estimation_prior_support(family, named_arguments, parameters=parameters)
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError(
            f"{family} prior lower bound must be less than its upper bound"
        )
    return parameters


def estimation_prior_support(
    distribution: str,
    named_arguments: Mapping[str, object],
    *,
    parameters: Mapping[str, float],
) -> str:
    """Resolve support after converting prior arguments to the target units."""
    value = named_arguments.get("support")
    if value is not None and (not isinstance(value, NameIR) or len(value.parts) != 1):
        raise ValueError("prior support must be `positive` or `real`")
    return resolve_prior_support(
        distribution, parameters, None if value is None else value.parts[0]
    )


def resolve_prior_support(
    distribution: str, parameters: Mapping[str, float], support: str | None = None
) -> str:
    """Choose inference coordinates without changing a bounded distribution.

    Bounds that include negative values need natural-scale coordinates. Bounds
    entirely on the nonnegative half-line retain positive inference coordinates.
    The distribution itself always enforces its finite interval.
    """
    family = distribution.lower()
    lower, upper = parameters.get("lower"), parameters.get("upper")
    if family == "normal" and (lower is not None or upper is not None):
        raise ValueError(
            "normal does not accept bounds; "
            "use truncnormal with explicit lower/upper bounds"
        )
    if support is None:
        signed = (
            family in BOUNDED_PRIOR_FAMILIES and lower is not None and lower < 0
        ) or family in {"normal", "student_t"}
        support = "real" if signed else "positive"
    support = support.lower()
    if support not in ESTIMATION_PRIOR_SUPPORTS:
        raise ValueError("prior support must be `positive` or `real`")
    if family in {"normal", "student_t"} and support == "positive":
        explicit = (
            "truncnormal(mean =, sd =, lower = 0)"
            if family == "normal"
            else "folded_student_t(df =, loc =, scale =)"
        )
        raise ValueError(
            f"{family} has real support; use {explicit} for a positive distribution"
        )
    if support == "real":
        if family not in {"normal", "student_t"} | BOUNDED_PRIOR_FAMILIES:
            raise ValueError(
                f"{family} prior has intrinsically positive support; support = real "
                "is available only for normal, student_t, uniform, and truncnormal"
            )
        if family not in BOUNDED_PRIOR_FAMILIES and (
            lower is not None or upper is not None
        ):
            raise ValueError("support = real cannot be combined with prior bounds")
    else:
        if lower is not None and lower < 0:
            raise ValueError(
                f"{family} prior with positive support requires "
                "a nonnegative lower bound"
            )
        if upper is not None and upper <= 0:
            raise ValueError(
                f"{family} prior with positive support requires a positive upper bound"
            )
    return support


def sampler_arguments(
    options: Mapping[str, ExpressionIR],
    sampler: str = "nuts",
) -> dict[str, int | float | bool | str]:
    if "workers" in options:
        raise ValueError("set workers in the execution options, for example --workers")
    unknown = set(options) - SAMPLER_OPTION_SPECS.keys()
    if unknown:
        raise ValueError(f"unknown sampler options: {', '.join(sorted(unknown))}")
    if sampler == "nuts" and {
        name
        for name in options
        if SAMPLER_OPTION_SPECS[name].samplers == frozenset({"hmc"})
    }:
        raise ValueError("trajectory_length and num_steps apply only to HMC")
    if sampler != "random_hmc" and {"min_steps", "max_steps"} & set(options):
        raise ValueError("min_steps and max_steps apply only to random_hmc")
    if sampler == "hmc" and "max_tree_depth" in options:
        raise ValueError("max_tree_depth applies only to NUTS")
    if sampler == "random_hmc" and {
        "num_steps",
        "trajectory_length",
        "max_tree_depth",
    } & set(options):
        raise ValueError(
            "random_hmc uses min_steps and max_steps, "
            "not num_steps, trajectory_length, or max_tree_depth"
        )
    if ("joint_adaptation" in options or "auto_mass" in options) and sampler != "nuts":
        name = "joint_adaptation" if "joint_adaptation" in options else "auto_mass"
        raise ValueError(f"{name} applies only to native NUTS")
    if sampler in _HAMILTONIAN_SAMPLERS:
        random_walk_options = {
            name
            for name in options
            if "random_walk" in SAMPLER_OPTION_SPECS[name].samplers
            and sampler not in SAMPLER_OPTION_SPECS[name].samplers
        }
        if random_walk_options:
            raise ValueError(
                f"{sampler} does not accept random-walk option(s): "
                + ", ".join(sorted(random_walk_options))
            )
    if sampler in {"random_walk", "demetropolisz"}:
        gradient_options = sorted(
            name
            for name in options
            if sampler not in SAMPLER_OPTION_SPECS[name].samplers
            and SAMPLER_OPTION_SPECS[name].samplers <= _HAMILTONIAN_SAMPLERS
        )
        if gradient_options:
            raise ValueError(
                f"{sampler} does not accept gradient sampler option(s): "
                + ", ".join(gradient_options)
            )
        invalid = sorted(
            name
            for name in options
            if sampler not in SAMPLER_OPTION_SPECS[name].samplers
        )
        if invalid:
            raise ValueError(
                f"{sampler} does not accept unsupported sampler option(s): "
                + ", ".join(invalid)
            )
    if {"trajectory_length", "num_steps"} <= set(options):
        raise ValueError("HMC accepts trajectory_length or num_steps, not both")
    result: dict[str, int | float | bool | str] = {}
    for name, expression in options.items():
        if SAMPLER_OPTION_SPECS[name].kind == "boolean":
            if not isinstance(expression, NameIR) or expression.parts not in {
                ("true",),
                ("false",),
            }:
                raise ValueError(f"{name} must be true or false")
            result[name] = expression.parts == ("true",)
            continue
        if name == "chain_method":
            if not isinstance(expression, NameIR) or len(expression.parts) != 1:
                raise ValueError(
                    "chain_method must be vectorized, parallel, or sequential"
                )
            chain_method = expression.parts[0].lower()
            if chain_method not in {"vectorized", "parallel", "sequential"}:
                raise ValueError(
                    "chain_method must be vectorized, parallel, or sequential"
                )
            result[name] = chain_method
            continue
        if name == "profile":
            if not isinstance(expression, NameIR) or len(expression.parts) != 1:
                raise ValueError("profile must be smoke or release")
            profile = expression.parts[0].lower()
            if profile not in INFERENCE_PROFILES:
                raise ValueError("profile must be smoke or release")
            result[name] = profile
            continue
        if (
            not isinstance(expression, NumberIR)
            or expression.unit is not None
            or not math.isfinite(expression.value)
        ):
            raise ValueError(f"sampler {name} must be a finite unitless number")
        value = expression.value
        spec = SAMPLER_OPTION_SPECS[name]
        if spec.kind == "integer":
            assert spec.minimum is not None
            if not value.is_integer() or value < spec.minimum:
                raise ValueError(
                    f"sampler {name} must be an integer >= {int(spec.minimum)}"
                )
            if name == "seed" and value > 2**32 - 1:
                raise ValueError("sampler seed must fit an unsigned 32-bit integer")
            result[name] = int(value)
        elif name == "target_accept_prob":
            if not 0 < value < 1:
                raise ValueError("target_accept_prob must be strictly between 0 and 1")
            result[name] = value
        elif name in {"r_hat_threshold", "convergence_rhat_max"}:
            if value < 1:
                raise ValueError(f"sampler {name} must be at least 1")
            result[name] = value
        else:
            if value <= 0:
                raise ValueError(f"sampler {name} must be positive")
            result[name] = value
    if result.get("auto_mass") is True and "dense_mass" in result:
        raise ValueError("auto_mass cannot be combined with dense_mass")
    has_min = "min_steps" in result
    has_max = "max_steps" in result
    if has_min != has_max:
        raise ValueError("random_hmc accepts min_steps and max_steps together")
    if has_min and has_max:
        minimum = result["min_steps"]
        maximum = result["max_steps"]
        if (
            not isinstance(minimum, int)
            or not isinstance(maximum, int)
            or maximum <= minimum
        ):
            raise ValueError("max_steps must be greater than min_steps")
    align_precision_protocol(result)
    return result


def _integration_number(expression: ExpressionIR, name: str) -> float:
    if (
        not isinstance(expression, NumberIR)
        or expression.unit is not None
        or not math.isfinite(expression.value)
    ):
        raise ValueError(f"integration {name} must be a finite unitless number")
    return float(expression.value)


def _integration_name(expression: ExpressionIR, name: str) -> str:
    if not isinstance(expression, NameIR) or len(expression.parts) != 1:
        raise ValueError(f"integration {name} must be an unqualified name")
    return expression.parts[0]


def integration_solver_options(
    integration: EstimationIntegrationIR | None,
    *,
    sampler: str,
    default_value_backend: Literal["lsoda", "scipy"] = "lsoda",
) -> EstimationSolverOptions:
    """Validate and lower estimation integration settings to backend options."""
    native_hamiltonian = sampler in _HAMILTONIAN_SAMPLERS
    arguments = integration.arguments if integration is not None else ()
    options = integration.options if integration is not None else {}
    backend = integration.backend if integration is not None else "auto"
    if backend == "auto":
        if {"method", "fixed_step"} & options.keys():
            backend = "scipy"
        elif sampler in {"random_walk", "demetropolisz"}:
            backend = default_value_backend
        else:
            backend = "lsoda"
    if backend not in {"scipy", "lsoda"}:
        raise ValueError("integration backend must be scipy or lsoda, or use auto")
    if native_hamiltonian and backend != "lsoda":
        raise ValueError(f"native {sampler.upper()} requires lsoda integration")
    native_value = sampler in {"random_walk", "demetropolisz"} and backend == "lsoda"
    if backend == "lsoda" and not (native_hamiltonian or native_value):
        raise ValueError("lsoda integration requires a native Kinedym sampler")

    if arguments:
        raise ValueError("integration options must be named")
    if backend == "lsoda":
        if native_value:
            unsupported = sorted(
                set(options)
                & {
                    "sensitivity_rtol",
                    "sensitivity_atol",
                    "sensitivity_linear_solver",
                }
            )
            if unsupported:
                raise ValueError(
                    "value-only lsoda does not accept sensitivity option(s): "
                    + ", ".join(unsupported)
                )
        unknown = sorted(set(options) - INTEGRATION_OPTION_SPECS[backend].keys())
        if unknown:
            raise ValueError(
                f"unknown {backend} integration options: " + ", ".join(unknown)
            )
        native_rtol = (
            _integration_number(options["rtol"], "rtol") if "rtol" in options else 1e-9
        )
        native_atol = state_tolerance(options["atol"]) if "atol" in options else 1e-12
        native_max_step = (
            _integration_number(options["max_step"], "max_step")
            if "max_step" in options
            else None
        )
        if native_value:
            return NativeValueSolverOptions(
                rtol=native_rtol, atol=native_atol, max_step=native_max_step
            )
        return NativeNutsSolverOptions(
            rtol=native_rtol,
            atol=native_atol,
            max_step=native_max_step,
            sensitivity_rtol=(
                _integration_number(options["sensitivity_rtol"], "sensitivity_rtol")
                if "sensitivity_rtol" in options
                else None
            ),
            sensitivity_atol=(
                sensitivity_tolerance(options["sensitivity_atol"])
                if "sensitivity_atol" in options
                else None
            ),
            sensitivity_linear_solver=(
                _integration_name(
                    options["sensitivity_linear_solver"],
                    "sensitivity_linear_solver",
                )
                if "sensitivity_linear_solver" in options
                else "shared_state"
            ),
        )
    unknown = sorted(set(options) - INTEGRATION_OPTION_SPECS["scipy"].keys())
    if unknown:
        raise ValueError(f"unknown scipy integration options: {', '.join(unknown)}")
    method = (
        _integration_name(options["method"], "method")
        if "method" in options
        else "LSODA"
    )
    if method not in SCIPY_ESTIMATION_METHODS:
        supported = ", ".join(sorted(SCIPY_ESTIMATION_METHODS))
        raise ValueError(f"scipy estimation method must be one of {supported}")
    fixed_step = (
        _integration_number(options["fixed_step"], "fixed_step")
        if "fixed_step" in options
        else None
    )
    return ScipySolverOptions(
        method=method,
        rtol=(
            _integration_number(options["rtol"], "rtol") if "rtol" in options else 1e-9
        ),
        atol=(
            _integration_number(options["atol"], "atol") if "atol" in options else 1e-12
        ),
        fixed_step=fixed_step,
        max_step=(
            _integration_number(options["max_step"], "max_step")
            if "max_step" in options
            else math.inf
        ),
    )


def task_integration_solver_options(
    task: EstimationTaskIR, model: ModelIR, *, legacy_implicit_scipy: bool = False
) -> EstimationSolverOptions:
    """Resolve the solver, including the implicit default recorded by older Runs."""
    default_value_backend: Literal["lsoda", "scipy"] = "lsoda"
    if legacy_implicit_scipy or (
        (task.integration is None or task.integration.backend == "auto")
        and (not model.states or model.discrete_system is not None)
    ):
        default_value_backend = "scipy"
    return integration_solver_options(
        task.integration,
        sampler=task.sampler.name,
        default_value_backend=default_value_backend,
    )
