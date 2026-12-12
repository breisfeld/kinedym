"""Bounded native posterior gradient for flat and explicit hierarchies.

This is a bounded full-target gradient, not a generic derivative engine.
Unsupported prior, hierarchy, likelihood and event semantics fail during setup.
The ODE derivative comes from LSODA forward sensitivities; supported
statistical derivatives are analytic in the sampler's coordinates.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from scipy.special import betaln, digamma, gammaln, log_ndtr, xlog1py, xlogy

from kinedym._truncated_lognormal import logpdf as truncated_lognormal_logpdf
from kinedym.backends.native_derivative_codegen import (
    NativeDerivativeCodegenError,
    _differentiate_expression,
)
from kinedym.backends.native_ode import NativeOdeModel
from kinedym.backends.numeric_plan import (
    NumericPlan,
    build_numeric_plan,
    contains_forcing_call,
)
from kinedym.backends.scipy import eval_expression
from kinedym.checker.dependencies import expression_dependencies
from kinedym.conditional import (
    AFFINE_ARGUMENTS,
    ConditionalDistributionSpec,
    references,
)
from kinedym.distributions import CONDITIONAL_DISTRIBUTIONS
from kinedym.estimation_qualification import EventSignatureRecorder
from kinedym.hierarchical import PriorSpec, _build_target_layout
from kinedym.ir import (
    BinaryOperator,
    BinaryOpIR,
    ErrorModelKind,
    ExpressionIR,
    FunctionCallIR,
    ModelIR,
    NameIR,
    NumberIR,
    UnaryOperator,
    UnaryOpIR,
    UnitAnnotatedIR,
)
from kinedym.likelihood_families import (
    lognormal_log_density,
    noise_scale,
)
from kinedym.prepared_target import PreparedTargetInputs
from kinedym.solver_tolerances import AbsoluteTolerance, SensitivityAbsoluteTolerance


class UnsupportedNativeGradientError(ValueError):
    """The requested fit is outside this explicitly bounded gradient slice.

    Per the retirement plan's decision on unsupported native-gradient models,
    the message names the unsupported feature and points at the working
    native random-walk route instead of falling back silently.
    """

    def __init__(self, message: str) -> None:
        super().__init__(
            f"{message}; this fit is outside the native gradient target; "
            "sample it with `random_walk()` instead"
        )
        self.feature_message = message

    def __reduce__(self) -> tuple[type[UnsupportedNativeGradientError], tuple[str]]:
        return (type(self), (self.feature_message,))


def _strip_units(expression: ExpressionIR) -> ExpressionIR:
    if isinstance(expression, UnitAnnotatedIR):
        return _strip_units(expression.expression)
    if isinstance(expression, UnaryOpIR):
        return UnaryOpIR(expression.operator, _strip_units(expression.operand))
    if isinstance(expression, BinaryOpIR):
        return BinaryOpIR(
            expression.operator,
            _strip_units(expression.left),
            _strip_units(expression.right),
        )
    if isinstance(expression, FunctionCallIR):
        return FunctionCallIR(
            expression.name,
            tuple(_strip_units(argument) for argument in expression.arguments),
            {
                name: _strip_units(argument)
                for name, argument in expression.named_arguments.items()
            },
        )
    if isinstance(expression, NumberIR | NameIR):
        return expression
    raise UnsupportedNativeGradientError(
        "derived model parameter derivative is not evaluable"
    )


def _algebraic_parameter_columns(
    model: ModelIR,
    plan: NumericPlan,
    fitted: tuple[str, ...],
) -> tuple[tuple[str, ...], dict[str, tuple[tuple[int, ExpressionIR], ...]]]:
    """Sensitivity columns plus the chain rule into algebraic parameters.

    Generated tangents hold every other parameter column fixed. A model
    parameter computed from fitted parameters is an extra column, and its
    total derivative with respect to each fitted parameter scales that column.
    The factor is algebraic, so it is constant during one group's solve.
    """
    expressions = {
        parameter.name: parameter.expression for parameter in model.parameters
    }
    dependencies = {
        name: expression_dependencies(expression)
        for name, expression in expressions.items()
    }
    fitted_names = set(fitted)
    dynamic_names = set(plan.state_names) | {"t", "time"}
    inline = {
        name: expression
        for name, expression in expressions.items()
        if name not in fitted_names
    }

    def reaches(name: str) -> tuple[bool, bool]:
        pending = list(dependencies.get(name, ()))
        seen: set[str] = set()
        hits_fitted = False
        hits_dynamic = name in expressions and contains_forcing_call(expressions[name])
        while pending:
            dependency = pending.pop()
            if dependency in fitted_names:
                hits_fitted = True
            if dependency in dynamic_names:
                hits_dynamic = True
            if dependency in seen or dependency not in dependencies:
                continue
            seen.add(dependency)
            if contains_forcing_call(expressions[dependency]):
                hits_dynamic = True
            pending.extend(dependencies[dependency])
        return hits_fitted, hits_dynamic

    dependents: list[str] = []
    for parameter in model.parameters:
        if parameter.name in fitted_names:
            continue
        hits_fitted, hits_dynamic = reaches(parameter.name)
        if not hits_fitted:
            continue
        if hits_dynamic:
            raise UnsupportedNativeGradientError(
                f"derived model parameter {parameter.name!r} depending on "
                "states or time"
            )
        dependents.append(parameter.name)
    sensitivity_ids = (*fitted, *dependents)
    known = set(plan.parameter_names)
    chain: dict[str, tuple[tuple[int, ExpressionIR], ...]] = {}
    for fitted_name in fitted:
        factors: list[tuple[int, ExpressionIR]] = []
        for dependent in dependents:
            try:
                derivative = _differentiate_expression(
                    expressions[dependent], fitted_name, inline
                )
            except NativeDerivativeCodegenError as error:
                raise UnsupportedNativeGradientError(
                    f"derived model parameter {dependent!r} has no supported "
                    f"derivative with respect to {fitted_name!r}"
                ) from error
            stripped = _strip_units(derivative)
            if isinstance(stripped, NumberIR) and float(stripped.value) == 0.0:
                continue
            unknown = expression_dependencies(stripped) - known
            if unknown:
                raise UnsupportedNativeGradientError(
                    f"derived model parameter {dependent!r} derivative "
                    f"references {sorted(unknown)}"
                )
            factors.append((sensitivity_ids.index(dependent), stripped))
        chain[fitted_name] = tuple(factors)
    return sensitivity_ids, chain


_FLAT_PRIOR_FAMILIES = frozenset(
    {
        "normal",
        "halfnormal",
        "halfcauchy",
        "lognormal",
        "uniform",
        "loguniform",
        "mcsim_loguniform",
        "exponential",
        "gamma",
        "invgamma",
        "student_t",
        "beta",
        "truncnormal",
        "trunclognormal",
        "folded_student_t",
    }
)


def _student_t_terms(
    x: float, df: float, loc: float, scale: float
) -> tuple[float, float]:
    """Student-t log density and score on the natural scale."""
    centered = x - loc
    ratio = centered / scale
    return (
        math.lgamma((df + 1.0) / 2.0)
        - math.lgamma(df / 2.0)
        - 0.5 * math.log(df * math.pi)
        - math.log(scale)
        - 0.5 * (df + 1.0) * math.log1p(ratio * ratio / df),
        -(df + 1.0) * centered / (df * scale * scale + centered * centered),
    )


def _discrete_likelihood_terms(
    kind: ErrorModelKind,
    observed: np.ndarray,
    predicted: np.ndarray,
    trials: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Count log densities and their derivatives with respect to predictions."""
    if kind is ErrorModelKind.POISSON:
        pointwise = xlogy(observed, predicted) - predicted - gammaln(observed + 1)
        derivative = np.full_like(predicted, -1.0)
        np.divide(observed, predicted, out=derivative, where=predicted > 0)
        derivative[predicted > 0] -= 1.0
        return pointwise, derivative
    if kind is ErrorModelKind.BINOMIAL:
        if trials is None:
            raise ValueError("binomial observations require trial counts")
        failures = trials - observed
        pointwise = (
            gammaln(trials + 1)
            - gammaln(observed + 1)
            - gammaln(failures + 1)
            + xlogy(observed, predicted)
            + xlog1py(failures, -predicted)
        )
    elif kind is ErrorModelKind.BERNOULLI:
        failures = 1 - observed
        pointwise = xlogy(observed, predicted) + xlog1py(failures, -predicted)
    else:
        raise ValueError(f"unsupported discrete likelihood {kind.value}")
    derivative = np.zeros_like(predicted)
    np.divide(observed, predicted, out=derivative, where=predicted > 0)
    second = np.zeros_like(predicted)
    np.divide(failures, 1 - predicted, out=second, where=predicted < 1)
    derivative -= second
    return pointwise, derivative


def _flat_prior_logpdf(spec: PriorSpec, x: float) -> tuple[float, float]:
    """Return ``(log p(x), d log p / dx)`` for a flat-parameter prior.

    ``-inf`` with a zero derivative is returned outside the support.
    """
    p, family = spec.parameters, spec.distribution
    half_log_2pi = 0.5 * math.log(2.0 * math.pi)
    if family == "uniform":
        low, high = float(p["lower"]), float(p["upper"])
        if not low <= x <= high:
            return -math.inf, 0.0
        return -math.log(high - low), 0.0
    if family in {"loguniform", "mcsim_loguniform"}:
        from kinedym._loguniform import log_ratio

        low, high = p["lower"], p["upper"]
        if not low <= x <= high:
            return -math.inf, 0.0
        normalizer = (
            high - low if family == "mcsim_loguniform" else log_ratio(low, high)
        )
        return -math.log(x) - math.log(normalizer), -1.0 / x
    if family == "lognormal":
        if x <= 0:
            return -math.inf, 0.0
        mean, sd = float(p["meanlog"]), float(p["sdlog"])
        log_x = math.log(x)
        z = (log_x - mean) / sd
        return (
            -0.5 * z * z - math.log(sd) - log_x - half_log_2pi,
            -(1.0 + z / sd) / x,
        )
    if family == "trunclognormal":
        if x <= 0:
            return -math.inf, 0.0
        density = float(truncated_lognormal_logpdf(x, p))
        if not math.isfinite(density):
            return -math.inf, 0.0
        mean, sd = float(p["meanlog"]), float(p["sdlog"])
        return density, -(1.0 + (math.log(x) - mean) / sd**2) / x
    if family == "beta":
        if not 0 < x < 1:
            return -math.inf, 0.0
        alpha, beta = float(p["alpha"]), float(p["beta"])
        return (
            (alpha - 1.0) * math.log(x)
            + (beta - 1.0) * math.log1p(-x)
            - float(betaln(alpha, beta)),
            (alpha - 1.0) / x - (beta - 1.0) / (1.0 - x),
        )
    if family == "truncnormal":
        mean, sd = float(p["mean"]), float(p["sd"])
        low, high = float(p["lower"]), float(p.get("upper", math.inf))
        if not low <= x <= high:
            return -math.inf, 0.0
        density = float(
            stats.truncnorm.logpdf(
                x, (low - mean) / sd, (high - mean) / sd, loc=mean, scale=sd
            )
        )
        if not math.isfinite(density):
            return -math.inf, 0.0
        return density, -(x - mean) / sd**2
    if family == "halfcauchy":
        if x < 0:
            return -math.inf, 0.0
        scale = float(p["scale"])
        ratio = x / scale
        return (
            math.log(2.0 / (math.pi * scale)) - math.log1p(ratio * ratio),
            -2.0 * x / (scale * scale + x * x),
        )
    if family == "exponential":
        if x < 0:
            return -math.inf, 0.0
        rate = float(p["rate"])
        return math.log(rate) - rate * x, -rate
    if family == "gamma":
        if x <= 0:
            return -math.inf, 0.0
        shape, rate = float(p["shape"]), float(p["rate"])
        return (
            shape * math.log(rate)
            - math.lgamma(shape)
            + (shape - 1.0) * math.log(x)
            - rate * x,
            (shape - 1.0) / x - rate,
        )
    if family == "invgamma":
        if x <= 0:
            return -math.inf, 0.0
        shape, scale = float(p["shape"]), float(p["scale"])
        return (
            shape * math.log(scale)
            - math.lgamma(shape)
            - (shape + 1.0) * math.log(x)
            - scale / x,
            -(shape + 1.0) / x + scale / (x * x),
        )
    if family == "student_t":
        df = float(p["df"])
        loc, scale = float(p.get("loc", 0.0)), float(p["scale"])
        return _student_t_terms(x, df, loc, scale)
    if family == "folded_student_t":
        if x < 0:
            return -math.inf, 0.0
        df = float(p["df"])
        loc, scale = float(p.get("loc", 0.0)), float(p["scale"])
        positive_density, positive_score = _student_t_terms(x, df, loc, scale)
        reflected_density, reflected_score = _student_t_terms(-x, df, loc, scale)
        density = float(np.logaddexp(positive_density, reflected_density))
        if not math.isfinite(density):
            return -math.inf, 0.0
        score = (
            math.exp(positive_density - density) * positive_score
            - math.exp(reflected_density - density) * reflected_score
        )
        return density, score
    if family not in {"normal", "halfnormal"}:
        raise ValueError(f"unsupported native gradient prior {family!r}")
    mean, sd = float(p.get("mean", 0.0)), float(p["sd"])
    if family == "halfnormal" and x < 0:
        return -math.inf, 0.0
    z = (x - mean) / sd
    constant = (
        -math.log(sd)
        - half_log_2pi
        + (math.log(2.0) if family == "halfnormal" else 0.0)
    )
    return -0.5 * z * z + constant, -z / sd


_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)

_FamilyTerms = tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]


def _truncated_normal_terms(
    y: np.ndarray,
    mean: np.ndarray,
    sd: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> _FamilyTerms:
    """Normal density renormalized on ``[lower, upper]`` (bounds may be infinite).

    The interval mass uses the same lower-tail reflection as
    `kinedym._truncated_lognormal.logpdf`.
    """
    alpha = (lower - mean) / sd
    beta = (upper - mean) / sd
    reflect = alpha > 0
    left = np.where(reflect, -beta, alpha)
    right = np.where(reflect, -alpha, beta)
    with np.errstate(all="ignore"):
        log_left = np.where(np.isfinite(left), log_ndtr(left), -np.inf)
        log_right = np.where(np.isfinite(right), log_ndtr(right), 0.0)
        log_mass = log_right + np.log(-np.expm1(log_left - log_right))
        lower_ratio = np.where(
            np.isfinite(alpha), np.exp(-0.5 * alpha**2 - _HALF_LOG_2PI - log_mass), 0.0
        )
        upper_ratio = np.where(
            np.isfinite(beta), np.exp(-0.5 * beta**2 - _HALF_LOG_2PI - log_mass), 0.0
        )
        alpha_term = np.where(np.isfinite(alpha), alpha * lower_ratio, 0.0)
        beta_term = np.where(np.isfinite(beta), beta * upper_ratio, 0.0)
    z = (y - mean) / sd
    return (
        -0.5 * z**2 - np.log(sd) - _HALF_LOG_2PI - log_mass,
        -z / sd,
        {
            "mean": (z - lower_ratio + upper_ratio) / sd,
            "sd": (z**2 - 1.0 - alpha_term + beta_term) / sd,
            "lower": lower_ratio / sd,
            "upper": -upper_ratio / sd,
        },
    )


def _student_t_family_terms(
    x: np.ndarray, df: np.ndarray, loc: np.ndarray, scale: np.ndarray
) -> _FamilyTerms:
    ratio = (x - loc) / scale
    squared = ratio**2
    weight = (df + 1.0) / (df + squared)
    value_score = -weight * ratio / scale
    return (
        gammaln((df + 1.0) / 2.0)
        - gammaln(df / 2.0)
        - 0.5 * np.log(df * math.pi)
        - np.log(scale)
        - 0.5 * (df + 1.0) * np.log1p(squared / df),
        value_score,
        {
            "df": 0.5 * (digamma((df + 1.0) / 2.0) - digamma(df / 2.0))
            - 0.5 / df
            - 0.5 * np.log1p(squared / df)
            + 0.5 * weight * squared / df,
            "loc": -value_score,
            "scale": (weight * squared - 1.0) / scale,
        },
    )


def _conditional_family_terms(
    family: str, value: np.ndarray, parameters: Mapping[str, np.ndarray]
) -> _FamilyTerms | None:
    """Natural-scale conditional log density with value and argument scores.

    Matches `kinedym.conditional.conditional_logpdf`. Returns ``None`` when an
    argument is invalid or any value lies outside the family's support.
    """
    x = np.asarray(value, dtype=float)
    p = {
        name: np.broadcast_to(np.asarray(item, dtype=float), x.shape)
        for name, item in parameters.items()
    }
    if not np.all(np.isfinite(x)) or not all(
        np.all(np.isfinite(item)) for item in p.values()
    ):
        return None
    if any(np.any(p[name] <= 0) for name in CONDITIONAL_DISTRIBUTIONS[family].positive):
        return None
    if "lower" in p and "upper" in p and np.any(p["upper"] <= p["lower"]):
        return None
    terms: _FamilyTerms
    with np.errstate(all="ignore"):
        if family == "normal":
            mean, sd = p["mean"], p["sd"]
            z = (x - mean) / sd
            terms = (
                -0.5 * z**2 - np.log(sd) - _HALF_LOG_2PI,
                -z / sd,
                {"mean": z / sd, "sd": (z**2 - 1.0) / sd},
            )
        elif family == "lognormal":
            if np.any(x <= 0):
                return None
            mean, sd = p["meanlog"], p["sdlog"]
            log_x = np.log(x)
            z = (log_x - mean) / sd
            terms = (
                -0.5 * z**2 - np.log(sd) - _HALF_LOG_2PI - log_x,
                -(1.0 + z / sd) / x,
                {"meanlog": z / sd, "sdlog": (z**2 - 1.0) / sd},
            )
        elif family == "trunclognormal":
            lower = p["lower"]
            upper = p.get("upper", np.full(x.shape, np.inf))
            if (
                np.any(lower < 0)
                or np.any(x <= 0)
                or np.any(x < lower)
                or np.any(x > upper)
            ):
                return None
            log_x = np.log(x)
            density, log_score, scores = _truncated_normal_terms(
                log_x,
                p["meanlog"],
                p["sdlog"],
                np.where(lower > 0, np.log(lower), -np.inf),
                np.log(upper),
            )
            bound_scores = {"lower": np.where(lower > 0, scores["lower"] / lower, 0.0)}
            if "upper" in p:
                bound_scores["upper"] = scores["upper"] / upper
            terms = (
                density - log_x,
                (log_score - 1.0) / x,
                {"meanlog": scores["mean"], "sdlog": scores["sd"], **bound_scores},
            )
        elif family == "truncnormal":
            lower = p["lower"]
            upper = p.get("upper", np.full(x.shape, np.inf))
            if np.any(x < lower) or np.any(x > upper):
                return None
            density, value_score, scores = _truncated_normal_terms(
                x, p["mean"], p["sd"], lower, upper
            )
            if "upper" not in p:
                del scores["upper"]
            terms = density, value_score, scores
        elif family == "uniform":
            lower, upper = p["lower"], p["upper"]
            if np.any(x < lower) or np.any(x > upper):
                return None
            width = upper - lower
            terms = (
                -np.log(width),
                np.zeros_like(x),
                {"lower": 1.0 / width, "upper": -1.0 / width},
            )
        elif family in {"loguniform", "mcsim_loguniform"}:
            lower, upper = p["lower"], p["upper"]
            if np.any(x < lower) or np.any(x > upper):
                return None
            if family == "mcsim_loguniform":
                normalizer = upper - lower
                scores = {"lower": 1.0 / normalizer, "upper": -1.0 / normalizer}
            else:
                from kinedym._loguniform import log_ratio_array

                normalizer = log_ratio_array(lower, upper)
                scores = {
                    "lower": 1.0 / (lower * normalizer),
                    "upper": -1.0 / (upper * normalizer),
                }
            terms = -np.log(x) - np.log(normalizer), -1.0 / x, scores
        elif family == "halfnormal":
            if np.any(x < 0):
                return None
            sd = p["sd"]
            z = x / sd
            terms = (
                math.log(2.0) - 0.5 * z**2 - np.log(sd) - _HALF_LOG_2PI,
                -z / sd,
                {"sd": (z**2 - 1.0) / sd},
            )
        elif family == "halfcauchy":
            if np.any(x < 0):
                return None
            scale = p["scale"]
            denominator = scale**2 + x**2
            terms = (
                math.log(2.0 / math.pi) - np.log(scale) - np.log1p((x / scale) ** 2),
                -2.0 * x / denominator,
                {"scale": -1.0 / scale + 2.0 * x**2 / (scale * denominator)},
            )
        elif family == "student_t":
            terms = _student_t_family_terms(x, p["df"], p["loc"], p["scale"])
        elif family == "folded_student_t":
            if np.any(x < 0):
                return None
            positive = _student_t_family_terms(x, p["df"], p["loc"], p["scale"])
            reflected = _student_t_family_terms(-x, p["df"], p["loc"], p["scale"])
            density = np.logaddexp(positive[0], reflected[0])
            positive_weight = np.exp(positive[0] - density)
            reflected_weight = np.exp(reflected[0] - density)
            terms = (
                density,
                positive_weight * positive[1] - reflected_weight * reflected[1],
                {
                    name: positive_weight * positive[2][name]
                    + reflected_weight * reflected[2][name]
                    for name in positive[2]
                },
            )
        elif family == "beta":
            if np.any(x <= 0) or np.any(x >= 1):
                return None
            alpha, beta = p["alpha"], p["beta"]
            total = digamma(alpha + beta)
            terms = (
                (alpha - 1.0) * np.log(x)
                + (beta - 1.0) * np.log1p(-x)
                - betaln(alpha, beta),
                (alpha - 1.0) / x - (beta - 1.0) / (1.0 - x),
                {
                    "alpha": np.log(x) - digamma(alpha) + total,
                    "beta": np.log1p(-x) - digamma(beta) + total,
                },
            )
        elif family == "gamma":
            if np.any(x <= 0):
                return None
            shape, rate = p["shape"], p["rate"]
            terms = (
                shape * np.log(rate)
                - gammaln(shape)
                + (shape - 1.0) * np.log(x)
                - rate * x,
                (shape - 1.0) / x - rate,
                {
                    "shape": np.log(rate) - digamma(shape) + np.log(x),
                    "rate": shape / rate - x,
                },
            )
        elif family == "invgamma":
            if np.any(x <= 0):
                return None
            shape, scale = p["shape"], p["scale"]
            terms = (
                shape * np.log(scale)
                - gammaln(shape)
                - (shape + 1.0) * np.log(x)
                - scale / x,
                -(shape + 1.0) / x + scale / x**2,
                {
                    "shape": np.log(scale) - digamma(shape) - np.log(x),
                    "scale": shape / scale - 1.0 / x,
                },
            )
        elif family == "exponential":
            if np.any(x < 0):
                return None
            rate = p["rate"]
            terms = (
                np.log(rate) - rate * x,
                np.full_like(x, 0.0) - rate,
                {"rate": 1.0 / rate - x},
            )
        else:
            raise ValueError(f"unsupported conditional family {family!r}")
    density, value_score, scores = terms
    if not np.all(np.isfinite(density)):
        return None
    return density, value_score, scores


@dataclass(frozen=True)
class _EstimatedSpread:
    name: str
    exponent: float


@dataclass(frozen=True)
class _DifferentiatedValue:
    value: np.ndarray
    pullback: Callable[[np.ndarray, np.ndarray], None]
    valid: bool = True


@dataclass(frozen=True, eq=False)
class _NoncenteredStep:
    """One node of the offset-to-centered map, retained for its gradient."""

    site: slice
    offsets: np.ndarray
    location: _DifferentiatedValue
    scale: _DifferentiatedValue


@dataclass(frozen=True, eq=False)
class _LegacyLevel:
    """One non-centered legacy level, ``latent += omega * eta[mapping]``.

    ``parent`` resets the latent to another parameter's population value.
    ``variability`` names a parameter whose population value is the variance,
    replacing the level's own omega site and its ``omega_prior``.
    """

    factor: str
    mapping: np.ndarray
    omega_prior: PriorSpec | None
    parent: str | None
    variability: str | None


@dataclass(frozen=True, eq=False)
class _LegacyChain:
    """Finest-group link values of a legacy effect and their derivatives.

    ``offsets`` holds ``(omega index, omega, d omega / d q, eta start,
    mapping)`` for the levels after the last parent reset.
    """

    latent: np.ndarray
    base_index: int
    base_slope: float
    offsets: tuple[tuple[int, float, float, int, np.ndarray], ...]


def _differentiable_expression(expression: ExpressionIR) -> bool:
    """Arithmetic supported by the native conditional-expression pullback."""
    if isinstance(expression, (NumberIR, NameIR)):
        return True
    if isinstance(expression, UnaryOpIR):
        return expression.operator in {UnaryOperator.PLUS, UnaryOperator.MINUS} and (
            _differentiable_expression(expression.operand)
        )
    if isinstance(expression, BinaryOpIR):
        return (
            expression.operator
            in {
                BinaryOperator.ADD,
                BinaryOperator.SUBTRACT,
                BinaryOperator.MULTIPLY,
                BinaryOperator.DIVIDE,
                BinaryOperator.POWER,
            }
            and _differentiable_expression(expression.left)
            and _differentiable_expression(expression.right)
        )
    if isinstance(expression, FunctionCallIR) and not expression.named_arguments:
        if expression.name in {"population", "parent", "at"}:
            return True
        return (
            expression.name in {"exp", "log", "sqrt", "abs"}
            and len(expression.arguments) == 1
            and _differentiable_expression(expression.arguments[0])
        )
    return False


def _fixed_exponent(expression: ExpressionIR) -> float | None:
    """Recognize constant exponents that have no coordinate derivative."""
    if isinstance(expression, NumberIR):
        return float(expression.value)
    if isinstance(expression, UnaryOpIR):
        value = _fixed_exponent(expression.operand)
        if value is not None and expression.operator in {
            UnaryOperator.PLUS,
            UnaryOperator.MINUS,
        }:
            return -value if expression.operator is UnaryOperator.MINUS else value
    return None


def _spread_reference(
    expr: ExpressionIR | None, spreads: set[str]
) -> float | _EstimatedSpread | None:
    """Fixed conditional scale, or the name of an estimated spread."""
    if isinstance(expr, NumberIR):
        return float(expr.value)
    if (
        isinstance(expr, FunctionCallIR)
        and expr.name == "population"
        and len(expr.arguments) == 1
        and not expr.named_arguments
        and isinstance(expr.arguments[0], NameIR)
        and len(expr.arguments[0].parts) == 1
        and expr.arguments[0].parts[0] in spreads
    ):
        return _EstimatedSpread(expr.arguments[0].parts[0], 1.0)
    if (
        isinstance(expr, FunctionCallIR)
        and expr.name == "sqrt"
        and len(expr.arguments) == 1
        and not expr.named_arguments
    ):
        inner = _spread_reference(expr.arguments[0], spreads)
        if isinstance(inner, _EstimatedSpread) and inner.exponent == 1.0:
            return _EstimatedSpread(inner.name, 0.5)
    return None


def _parent(expr: ExpressionIR | None, parameter: str) -> bool:
    return (
        isinstance(expr, FunctionCallIR)
        and expr.name == "parent"
        and len(expr.arguments) == 1
        and not expr.named_arguments
        and isinstance(expr.arguments[0], NameIR)
        and expr.arguments[0].parts == (parameter,)
    )


def _log_parent(expr: ExpressionIR | None, parameter: str) -> bool:
    if not isinstance(expr, FunctionCallIR) or expr.name != "log":
        return False
    if len(expr.arguments) != 1 or expr.named_arguments:
        return False
    return _parent(expr.arguments[0], parameter)


def _population_mean(expr: ExpressionIR | None, *, logged: bool) -> str | None:
    if logged:
        if (
            not isinstance(expr, FunctionCallIR)
            or expr.name != "log"
            or len(expr.arguments) != 1
            or expr.named_arguments
        ):
            return None
        expr = expr.arguments[0]
    if (
        isinstance(expr, FunctionCallIR)
        and expr.name == "population"
        and len(expr.arguments) == 1
        and not expr.named_arguments
        and isinstance(expr.arguments[0], NameIR)
        and len(expr.arguments[0].parts) == 1
    ):
        return expr.arguments[0].parts[0]
    return None


def _group_mean(
    expr: ExpressionIR | None, *, logged: bool
) -> tuple[str, str, str | None] | None:
    if logged:
        if (
            not isinstance(expr, FunctionCallIR)
            or expr.name != "log"
            or len(expr.arguments) != 1
            or expr.named_arguments
        ):
            return None
        expr = expr.arguments[0]
    if not isinstance(expr, FunctionCallIR) or expr.named_arguments:
        return None
    if expr.name == "parent" and len(expr.arguments) == 1:
        source = expr.arguments[0]
        if isinstance(source, NameIR) and len(source.parts) == 1:
            return "parent", source.parts[0], None
    if expr.name == "at" and len(expr.arguments) == 2:
        source, factor = expr.arguments
        if (
            isinstance(source, NameIR)
            and len(source.parts) == 1
            and isinstance(factor, NameIR)
            and len(factor.parts) == 1
        ):
            return "at", source.parts[0], factor.parts[0]
    return None


def _affine_parent_offset(
    expr: ExpressionIR | None, parameter: str
) -> tuple[str, float] | None:
    if not isinstance(expr, BinaryOpIR) or expr.operator not in {
        BinaryOperator.ADD,
        BinaryOperator.SUBTRACT,
    }:
        return None
    if _parent(expr.left, parameter):
        offset = _population_mean(expr.right, logged=False)
        if offset is not None:
            return offset, 1.0 if expr.operator is BinaryOperator.ADD else -1.0
    if expr.operator is BinaryOperator.ADD and _parent(expr.right, parameter):
        offset = _population_mean(expr.left, logged=False)
        if offset is not None:
            return offset, 1.0
    return None


def _multiplicative_parent_scale(
    expr: ExpressionIR | None, parameter: str
) -> tuple[str, float] | None:
    if (
        not isinstance(expr, FunctionCallIR)
        or expr.name != "log"
        or len(expr.arguments) != 1
        or expr.named_arguments
    ):
        return None
    product = expr.arguments[0]
    if not isinstance(product, BinaryOpIR) or product.operator not in {
        BinaryOperator.MULTIPLY,
        BinaryOperator.DIVIDE,
    }:
        return None
    if _parent(product.left, parameter):
        scale = _population_mean(product.right, logged=False)
        if scale is not None:
            return scale, 1.0 if product.operator is BinaryOperator.MULTIPLY else -1.0
    if product.operator is BinaryOperator.MULTIPLY and _parent(
        product.right, parameter
    ):
        scale = _population_mean(product.left, logged=False)
        if scale is not None:
            return scale, 1.0
    return None


class NativeLognormalGradientTarget:
    """Analytic target for supported flat and explicit hierarchical fits.

    Explicit hierarchies accept every conditional family whose arguments are
    differentiable expressions; lognormal, Normal and fixed-df Student-t
    levels with recognized means and scales take a residual fast path.
    Every hierarchical effect reaches the finest factor. Observations use
    Normal, proportional, combined, lognormal, Poisson, binomial or Bernoulli
    likelihoods, with supported fixed or estimated noise for continuous families.
    Fixed imported-dose and parameter-independent expression events and
    distinct root events are handled by the native sensitivity solver;
    coincident, initial, or truncating terminal roots fail. Other
    unsupported schedules fail at creation.
    """

    def __init__(
        self,
        task: Any,
        *,
        workdir: Path | None = None,
        cache_root: Path | None = None,
        rtol: float = 1e-9,
        atol: AbsoluteTolerance = 1e-12,
        sensitivity_rtol: float | None = 1e-7,
        sensitivity_atol: SensitivityAbsoluteTolerance | None = 1e-9,
        sensitivity_linear_solver: str = "shared_state",
        max_step: float | None = None,
        _consistent_hamiltonian_density: bool | None = None,
    ) -> None:
        from kinedym.native_nuts import NativeNutsSolverOptions

        self._consistent_hamiltonian_density = (
            task.sampler in {"nuts", "hmc", "random_hmc"}
            if _consistent_hamiltonian_density is None
            else _consistent_hamiltonian_density
        )

        if any(
            level.conditional is not None and level.conditional.conditioned is not None
            for effect in task.effects
            for level in effect.levels
        ):
            raise UnsupportedNativeGradientError(
                "conditioned distributions require random_walk"
            )
        if task.dataset.sampled_noise_by_output:
            raise UnsupportedNativeGradientError(
                "parameter-bound observation noise requires random_walk"
            )
        if max_step is None and isinstance(
            task.solver_options, NativeNutsSolverOptions
        ):
            max_step = task.solver_options.max_step
        if task.sampler_options.get("centered_effects", False):
            raise UnsupportedNativeGradientError("centered effect coordinates")
        self.layout = _build_target_layout(
            task.effects,
            task.dataset,
            noise=task.noise,
            noise_proportional=task.noise_proportional,
            error_model=task.error_model,
            centered_effects=False,
        )
        layout = self.layout
        legacy_effects = {
            effect.parameter
            for effect in task.effects
            if effect.levels
            and all(level.conditional is None for level in effect.levels)
        }
        if legacy_effects and layout.conditional_plan is not None:
            raise UnsupportedNativeGradientError(
                "mixed legacy and explicit hierarchies are unsupported"
            )
        omega_sites = {
            f"{effect.parameter}_omega_{level.factor}"
            for effect in task.effects
            for level in effect.levels
            if level.conditional is None and level.variability_parameter is None
        }
        self.noise_sites = layout.observation_noise_sites
        for _, spec in self.noise_sites:
            if spec.distribution not in _FLAT_PRIOR_FAMILIES - {"student_t"}:
                raise UnsupportedNativeGradientError(
                    "unsupported noise prior for native gradient"
                )
        output_models = tuple(
            (
                task.dataset.likelihood_by_output[output].error_model.kind
                if output in task.dataset.likelihood_by_output
                else task.error_model
            )
            for output in layout.observed_outputs
        )
        supported = {
            ErrorModelKind.NORMAL,
            ErrorModelKind.PROPORTIONAL,
            ErrorModelKind.COMBINED,
            ErrorModelKind.LOGNORMAL,
            ErrorModelKind.POISSON,
            ErrorModelKind.BINOMIAL,
            ErrorModelKind.BERNOULLI,
        }
        if any(model not in supported for model in output_models):
            raise UnsupportedNativeGradientError(
                "requires supported continuous or count observations"
            )
        self.output_models = output_models
        self.continuous_outputs = np.asarray(
            [
                model
                in {
                    ErrorModelKind.NORMAL,
                    ErrorModelKind.PROPORTIONAL,
                    ErrorModelKind.COMBINED,
                    ErrorModelKind.LOGNORMAL,
                }
                for model in output_models
            ],
            dtype=bool,
        )
        self.gaussian_outputs = np.asarray(
            [
                model
                in {
                    ErrorModelKind.NORMAL,
                    ErrorModelKind.PROPORTIONAL,
                    ErrorModelKind.COMBINED,
                }
                for model in output_models
            ],
            dtype=bool,
        )
        self.proportional_outputs = np.asarray(
            [model is ErrorModelKind.PROPORTIONAL for model in output_models],
            dtype=bool,
        )
        self.combined_outputs = np.asarray(
            [model is ErrorModelKind.COMBINED for model in output_models], dtype=bool
        )
        self.lognormal_outputs = np.asarray(
            [model is ErrorModelKind.LOGNORMAL for model in output_models], dtype=bool
        )
        self.effects = tuple(task.effects)
        self.all_parameters = tuple(effect.parameter for effect in self.effects)
        if len(set(self.all_parameters)) != len(self.all_parameters):
            raise UnsupportedNativeGradientError("duplicate fitted parameters")
        # Inference-only effects (e.g. hierarchy spreads) never enter the ODE.
        self.ode_effects = tuple(
            effect for effect in self.effects if not effect.inference_only
        )
        self.parameters = tuple(effect.parameter for effect in self.ode_effects)
        spread_parameters = {
            effect.parameter
            for effect in self.effects
            if effect.inference_only
            and not effect.levels
            and effect.mu_prior is not None
            and effect.mu_prior.support == "positive"
        }
        # Each level holds a residual-path spread, or the full spec of a level
        # evaluated through the generic per-family path.
        self.levels: dict[
            str,
            tuple[
                tuple[
                    str,
                    float
                    | _EstimatedSpread
                    | ExpressionIR
                    | ConditionalDistributionSpec,
                    np.ndarray | None,
                ],
                ...,
            ],
        ] = {}
        self.legacy_levels: dict[str, tuple[_LegacyLevel, ...]] = {}
        self.hierarchy_positive: dict[str, bool] = {}
        self.population_means: dict[tuple[str, str], str] = {}
        self.group_means: dict[tuple[str, str], tuple[str, np.ndarray]] = {}
        self.coordinate_shifts: dict[tuple[str, str], tuple[str, float]] = {}
        self.expression_means: dict[tuple[str, str], ExpressionIR] = {}
        self.student_t_df: dict[tuple[str, str], float] = {}
        conditional_plan = self.layout.conditional_plan
        # Non-centered nodes map sampler offsets to the centered coordinates
        # the density below is written in; see `_centered_position`.
        self.noncentered_nodes: tuple[
            tuple[tuple[str, str], ConditionalDistributionSpec, slice], ...
        ] = (
            ()
            if conditional_plan is None
            else tuple(
                (key, level.conditional, self.layout.slices[f"{key[0]}_eta_{key[1]}"])
                for key in conditional_plan.order
                for level in (conditional_plan.nodes[key][1],)
                if level.conditional is not None
                and level.conditional.coordinate == "noncentered"
            )
        )
        effects_by_name = {effect.parameter: effect for effect in self.effects}
        self.population_positive = {
            effect.parameter: effect.mu_prior.support == "positive"
            for effect in self.effects
            if effect.mu_prior is not None
        }
        # Explicit nodes use log coordinates for positive-support families and
        # natural coordinates otherwise, independently of the population prior.
        self.node_positive: dict[tuple[str, str], bool] = (
            {}
            if layout.conditional_plan is None
            else {
                key: level.conditional.positive
                for key, (_, level) in layout.conditional_plan.nodes.items()
                if level.conditional is not None
            }
        )

        def check_references(
            expression: ExpressionIR, key: tuple[str, str], role: str
        ) -> None:
            assert layout.conditional_plan is not None
            for ref in references(expression):
                binding = layout.conditional_plan.bindings[key, ref]
                if binding is None and effects_by_name[ref[1]].mu_prior is None:
                    raise UnsupportedNativeGradientError(
                        f"conditional {role} reference requires population prior"
                    )
                if binding is not None and (
                    f"{binding[0]}_eta_{binding[1]}" not in layout.slices
                ):
                    raise UnsupportedNativeGradientError(
                        f"conditional {role} reference requires explicit node"
                    )

        def matching_population(name: str | None, positive: bool) -> bool:
            if name is None:
                return True
            source = effects_by_name.get(name)
            return (
                source is not None
                and source.mu_prior is not None
                and (source.mu_prior.support == "positive") == positive
            )

        for effect in self.effects:
            prior = effect.mu_prior
            if not effect.levels:
                if prior is None or prior.distribution not in _FLAT_PRIOR_FAMILIES:
                    raise UnsupportedNativeGradientError(
                        "unsupported flat prior for native gradient"
                    )
                if prior.distribution == "student_t" and prior.support != "real":
                    raise UnsupportedNativeGradientError(
                        "student_t flat prior requires real support"
                    )
                self.levels[effect.parameter] = ()
                continue
            legacy = effect.parameter in legacy_effects
            # Group-only effects (no population prior) have explicit
            # conditionals at every level, all on the generic path.
            positive = prior is not None and prior.support == "positive"
            if prior is not None:
                if (
                    positive
                    and prior.distribution not in _FLAT_PRIOR_FAMILIES - {"student_t"}
                ) or (
                    not positive
                    and prior.distribution
                    not in {"normal", "student_t", "uniform", "truncnormal"}
                ):
                    raise UnsupportedNativeGradientError(
                        "requires a supported hierarchy population prior"
                    )
                self.hierarchy_positive[effect.parameter] = positive
            if legacy:
                entries: list[_LegacyLevel] = []
                for level in effect.levels:
                    own_omega = level.variability_parameter is None
                    if (
                        (
                            level.parent_parameter is None
                            and not level.conditional_on_parent
                        )
                        or level.factor not in layout.ancestor_maps
                        or (
                            own_omega
                            and (
                                level.omega_prior.support != "positive"
                                or level.omega_prior.distribution
                                not in _FLAT_PRIOR_FAMILIES - {"student_t"}
                            )
                        )
                    ):
                        raise UnsupportedNativeGradientError(
                            "requires independent legacy omega levels"
                        )
                    parent = (
                        None
                        if level.parent_parameter in (None, effect.parameter)
                        else level.parent_parameter
                    )
                    for source in (parent, level.variability_parameter):
                        if (
                            source is not None
                            and source not in self.population_positive
                        ):
                            raise UnsupportedNativeGradientError(
                                "legacy parent and variability parameters "
                                "require population priors"
                            )
                    entries.append(
                        _LegacyLevel(
                            level.factor,
                            layout.ancestor_maps[level.factor],
                            level.omega_prior if own_omega else None,
                            parent,
                            level.variability_parameter,
                        )
                    )
                if len({entry.factor for entry in entries}) != len(entries):
                    raise UnsupportedNativeGradientError("duplicate legacy factor")
                self.legacy_levels[effect.parameter] = tuple(entries)
                self.levels[effect.parameter] = ()
                continue
            parent_factor: str | None = None
            levels = []
            for level in effect.levels:
                factor = layout.factors_by_name[level.factor]
                spec = level.conditional
                student_t = spec is not None and spec.distribution == "student_t"
                scale_name = "sdlog" if positive else ("scale" if student_t else "sd")
                mean_name = "meanlog" if positive else ("loc" if student_t else "mean")
                df = (
                    _fixed_exponent(spec.parameters["df"])
                    if student_t and spec is not None
                    else None
                )
                mean_expr = None if spec is None else spec.parameters.get(mean_name)
                spread_expr = None if spec is None else spec.parameters.get(scale_name)
                spread = _spread_reference(spread_expr, spread_parameters)
                expression_spread = (
                    spread is None
                    and spread_expr is not None
                    and _differentiable_expression(spread_expr)
                )
                population_mean = _population_mean(mean_expr, logged=positive)
                parent_centered = (
                    _log_parent(mean_expr, effect.parameter)
                    if positive
                    else _parent(mean_expr, effect.parameter)
                )
                group_mean = (
                    None if parent_centered else _group_mean(mean_expr, logged=positive)
                )
                coordinate_shift = (
                    _multiplicative_parent_scale(mean_expr, effect.parameter)
                    if positive
                    else _affine_parent_offset(mean_expr, effect.parameter)
                )
                expression_mean = (
                    mean_expr is not None
                    and not (
                        parent_centered
                        or population_mean is not None
                        or group_mean is not None
                        or coordinate_shift is not None
                    )
                    and _differentiable_expression(mean_expr)
                )
                if factor.parent != parent_factor or spec is None:
                    raise UnsupportedNativeGradientError(
                        "requires supported conditional mean and scale"
                    )
                assert layout.conditional_plan is not None
                key = (effect.parameter, factor.name)
                parent_index = (
                    None
                    if factor.parent is None
                    else np.asarray(factor.parent_of_group, dtype=int)
                )
                bound_nodes = {
                    layout.conditional_plan.bindings[key, ref]
                    for expression in spec.parameters.values()
                    for ref in references(expression)
                }
                residual = (
                    prior is not None
                    and spec.distribution
                    in ({"lognormal"} if positive else {"normal", "student_t"})
                    and (df is None or (math.isfinite(df) and df > 0))
                    and (not student_t or df is not None)
                    and (spread is not None or expression_spread)
                    and (
                        parent_centered
                        or population_mean is not None
                        or group_mean is not None
                        or coordinate_shift is not None
                        or expression_mean
                    )
                    and matching_population(population_mean, positive)
                    and matching_population(
                        None if group_mean is None else group_mean[1], positive
                    )
                    and matching_population(
                        None if coordinate_shift is None else coordinate_shift[0],
                        positive,
                    )
                    and all(
                        node is None or self.node_positive[node] == positive
                        for node in bound_nodes
                    )
                )
                if not residual:
                    for name, expression in spec.parameters.items():
                        if not _differentiable_expression(expression):
                            raise UnsupportedNativeGradientError(
                                f"conditional {spec.distribution} argument "
                                f"{name!r} is not differentiable"
                            )
                        check_references(expression, key, "argument")
                    levels.append((factor.name, spec, parent_index))
                    parent_factor = factor.name
                    continue
                if df is not None:
                    self.student_t_df[effect.parameter, factor.name] = df
                if population_mean is not None:
                    self.population_means[effect.parameter, factor.name] = (
                        population_mean
                    )
                if group_mean is not None:
                    binding = layout.conditional_plan.bindings[
                        (effect.parameter, factor.name), group_mean
                    ]
                    if binding is None:
                        self.population_means[effect.parameter, factor.name] = (
                            group_mean[1]
                        )
                    else:
                        source_site = f"{binding[0]}_eta_{binding[1]}"
                        mapping = layout.conditional_plan.indices[
                            factor.name, binding[1]
                        ]
                        self.group_means[effect.parameter, factor.name] = (
                            source_site,
                            mapping,
                        )
                if coordinate_shift is not None:
                    self.coordinate_shifts[effect.parameter, factor.name] = (
                        coordinate_shift
                    )
                if expression_mean:
                    assert mean_expr is not None
                    check_references(mean_expr, key, "mean")
                    self.expression_means[key] = mean_expr
                if expression_spread:
                    assert spread_expr is not None
                    check_references(spread_expr, key, "scale")
                    spread = spread_expr
                assert spread is not None
                if isinstance(spread, float) and (
                    not math.isfinite(spread) or spread <= 0
                ):
                    raise UnsupportedNativeGradientError("invalid conditional scale")
                levels.append((factor.name, spread, parent_index))
                parent_factor = factor.name
            if parent_factor != task.dataset.finest_factor.name:
                raise UnsupportedNativeGradientError("effect must reach finest factor")
            self.levels[effect.parameter] = tuple(levels)
        if {
            name
            for name, _ in (*layout.positive_sites, *layout.real_sites)
            if name not in {noise for noise, _ in self.noise_sites}
        } != {
            f"{parameter}_mu" for parameter in self.population_positive
        } | omega_sites:
            raise UnsupportedNativeGradientError("additional free positive sites")
        expected_eta = {
            f"{parameter}_eta_{factor}"
            for parameter, levels in self.levels.items()
            for factor, _, _ in levels
        } | {
            f"{parameter}_eta_{level.factor}"
            for parameter, legacy_levels in self.legacy_levels.items()
            for level in legacy_levels
        }
        if {name for name, _ in layout.eta_sites} != expected_eta:
            raise UnsupportedNativeGradientError("additional hierarchy coordinates")

        plan = build_numeric_plan(
            task.model, allow_scheduled_jumps=True, allow_root_events=True
        )
        if not set(self.parameters) <= set(plan.parameter_names):
            raise UnsupportedNativeGradientError(
                "fitted parameter absent from ODE model"
            )
        # Tangent columns hold every other parameter fixed. Algebraic model
        # parameters computed from fitted ones are extra columns, scaled by
        # their total derivatives. Those factors are evaluated per group.
        sensitivity_ids, self.parameter_chain = _algebraic_parameter_columns(
            task.model, plan, tuple(self.parameters)
        )
        self.native = NativeOdeModel(
            task.model,
            plan,
            workdir=workdir,
            cache_root=cache_root,
            forward_sensitivities=True,
            sensitivity_parameter_ids=sensitivity_ids,
            rtol=rtol,
            atol=atol,
            sensitivity_rtol=sensitivity_rtol,
            sensitivity_atol=sensitivity_atol,
            sensitivity_linear_solver=sensitivity_linear_solver,
            max_step=max_step,
        )
        try:
            self.prepared = PreparedTargetInputs(
                task.model,
                task.dataset,
                task.effects,
                layout,
                task.solver_options,
                native_model=self.native,
                numeric_plan=plan,
            )
            sigmas, proportionals = self._noise_scales(layout.initial)
            continuous_sigmas = sigmas[self.continuous_outputs]
            if not np.all(np.isfinite(continuous_sigmas)) or np.any(
                continuous_sigmas <= 0
            ):
                raise UnsupportedNativeGradientError("requires positive noise")
            combined_proportionals = proportionals[self.combined_outputs]
            if not np.all(np.isfinite(combined_proportionals)) or np.any(
                combined_proportionals < 0
            ):
                raise UnsupportedNativeGradientError(
                    "requires nonnegative proportional noise"
                )
            # Site whose log-scale coordinate scales each output's sigma.
            noise_names = {name for name, _ in self.noise_sites}
            fixed = np.isfinite(layout.fixed_noise_by_output)
            self.output_sigma_site: tuple[str | None, ...] = tuple(
                output.sigma_site
                if output.sigma_site is not None
                else None
                if fixed[index] or layout.fixed_sigma is not None
                else "sigma"
                if "sigma" in noise_names
                else None
                for index, output in enumerate(self.prepared.outputs)
            )
            fixed_proportional = np.isfinite(layout.fixed_noise_proportional_by_output)
            self.output_proportional_site: tuple[str | None, ...] = tuple(
                output.proportional_site
                if output.proportional_site is not None
                else None
                if fixed_proportional[index] or layout.fixed_sigma_prop is not None
                else "sigma_proportional"
                if "sigma_proportional" in noise_names
                else None
                for index, output in enumerate(self.prepared.outputs)
            )
            observed = np.asarray(self.prepared.dataset.observations)
            is_lognormal = self.lognormal_outputs[
                np.asarray(layout.observation_output_index, dtype=int)
            ]
            if np.any(is_lognormal & (observed <= 0)):
                raise UnsupportedNativeGradientError(
                    "lognormal observations must be positive"
                )
            dataset = self.prepared.dataset
            self.group_rows = tuple(
                np.flatnonzero(dataset.individual_of_observation == group)
                for group in range(layout.finest_groups)
            )
            self.group_time_positions = tuple(
                np.searchsorted(
                    self.prepared.group_indices[group],
                    dataset.time_index_of_observation[rows],
                )
                for group, rows in enumerate(self.group_rows)
            )
            self.output_columns = np.asarray(self.prepared.output_columns, dtype=int)
        except BaseException:
            self.native.close()
            raise

    def _noise_positive(self, q: np.ndarray) -> dict[str, float]:
        return {
            name: math.exp(float(q[self.layout.slices[name].start]))
            for name, _ in self.noise_sites
        }

    def _noise_scales(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sigmas, proportionals = self.prepared.noise_values(self._noise_positive(q))
        return sigmas.copy(), proportionals.copy()

    def _noise_prior_terms(self, q: np.ndarray, grad: np.ndarray | None) -> float:
        """Log prior plus log-Jacobian of the estimated noise scales."""
        logp = 0.0
        for name, spec in self.noise_sites:
            index = self.layout.slices[name].start
            value = math.exp(float(q[index]))
            term, slope = _flat_prior_logpdf(spec, value)
            if not math.isfinite(term):
                return -math.inf
            logp += term + float(q[index])
            if grad is not None:
                grad[index] += slope * value + 1.0
        return logp

    def close(self) -> None:
        self.native.close()

    def __enter__(self) -> NativeLognormalGradientTarget:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _expression_value(
        self,
        expression: ExpressionIR,
        key: tuple[str, str],
        q: np.ndarray,
    ) -> _DifferentiatedValue:
        """Evaluate a validated expression and retain its coordinate pullback."""
        plan = self.layout.conditional_plan
        assert plan is not None
        groups = plan.factors[key[1]].num_groups

        if isinstance(expression, NumberIR):
            return _DifferentiatedValue(
                np.full(groups, expression.value), lambda _weights, _grad: None
            )
        if isinstance(expression, NameIR) or (
            isinstance(expression, FunctionCallIR)
            and expression.name in {"population", "parent", "at"}
        ):
            ref = (
                ("population", expression.parts[0], None)
                if isinstance(expression, NameIR)
                else references(expression)[0]
            )
            source = ref[1]
            binding = plan.bindings[key, ref]
            if binding is None:
                site = self.layout.slices[f"{source}_mu"]
                indices = np.full(groups, site.start, dtype=int)
                positive = self.population_positive[source]
            else:
                site = self.layout.slices[f"{binding[0]}_eta_{binding[1]}"]
                indices = site.start + plan.indices[key[1], binding[1]]
                positive = self.node_positive[binding]
            coordinate = q[indices]
            value = np.exp(coordinate) if positive else coordinate

            def pullback(weights: np.ndarray, grad: np.ndarray) -> None:
                np.add.at(grad, indices, weights * value if positive else weights)

            return _DifferentiatedValue(
                value, pullback, bool(np.all(np.isfinite(value)))
            )
        if isinstance(expression, UnaryOpIR):
            operand = self._expression_value(expression.operand, key, q)
            sign = -1.0 if expression.operator is UnaryOperator.MINUS else 1.0
            return _DifferentiatedValue(
                sign * operand.value,
                lambda weights, grad: operand.pullback(sign * weights, grad),
                operand.valid,
            )
        if isinstance(expression, BinaryOpIR):
            left = self._expression_value(expression.left, key, q)
            right = self._expression_value(expression.right, key, q)
            a, b = left.value, right.value
            with np.errstate(all="ignore"):
                if expression.operator is BinaryOperator.ADD:
                    value, da, db = a + b, np.ones(groups), np.ones(groups)
                elif expression.operator is BinaryOperator.SUBTRACT:
                    value, da, db = a - b, np.ones(groups), -np.ones(groups)
                elif expression.operator is BinaryOperator.MULTIPLY:
                    value, da, db = a * b, b, a
                elif expression.operator is BinaryOperator.DIVIDE:
                    value, da, db = a / b, 1 / b, -a / b**2
                else:
                    exponent = _fixed_exponent(expression.right)
                    value = np.power(a, b)
                    da = np.zeros(groups) if exponent == 0.0 else b * np.power(a, b - 1)
                    db = (
                        np.zeros(groups)
                        if exponent is not None
                        else np.where(a == 0, 0.0, value * np.log(a))
                    )
                    if np.any(a < 0) and (
                        exponent is None or not exponent.is_integer()
                    ):
                        return _DifferentiatedValue(
                            value, lambda _weights, _grad: None, False
                        )

            def pullback(weights: np.ndarray, grad: np.ndarray) -> None:
                left.pullback(weights * da, grad)
                right.pullback(weights * db, grad)

            return _DifferentiatedValue(
                value,
                pullback,
                left.valid
                and right.valid
                and bool(
                    np.all(np.isfinite(value))
                    and np.all(np.isfinite(da))
                    and np.all(np.isfinite(db))
                ),
            )
        if isinstance(expression, FunctionCallIR):
            operand = self._expression_value(expression.arguments[0], key, q)
            x = operand.value
            with np.errstate(all="ignore"):
                if expression.name == "exp":
                    value = np.exp(x)
                    derivative = value
                elif expression.name == "log":
                    value = np.log(x)
                    derivative = 1 / x
                elif expression.name == "sqrt":
                    value = np.sqrt(x)
                    derivative = 0.5 / value
                else:
                    value = np.abs(x)
                    derivative = np.sign(x)
            return _DifferentiatedValue(
                value,
                lambda weights, grad: operand.pullback(weights * derivative, grad),
                operand.valid
                and bool(
                    np.all(np.isfinite(value)) and np.all(np.isfinite(derivative))
                ),
            )
        raise UnsupportedNativeGradientError("unsupported conditional expression")

    def _statistical_terms(
        self, q: np.ndarray, grad: np.ndarray | None
    ) -> tuple[float, dict[str, np.ndarray]]:
        logp = 0.0
        physical: dict[str, np.ndarray] = {}
        constant = 0.5 * math.log(2.0 * math.pi)
        # Flat effects first: hierarchy levels may use them as spreads.
        for effect in sorted(
            self.effects,
            key=lambda e: bool(
                self.levels[e.parameter] or self.legacy_levels.get(e.parameter)
            ),
        ):
            parameter = effect.parameter
            if effect.mu_prior is None:
                for factor, spec, _ in self.levels[parameter]:
                    assert isinstance(spec, ConditionalDistributionSpec)
                    level_logp = self._generic_level_terms(
                        (parameter, factor), spec, q, grad
                    )
                    if not math.isfinite(level_logp):
                        return -math.inf, {}
                    logp += level_logp
                finest = (parameter, self.levels[parameter][-1][0])
                coordinate = q[self.layout.slices[f"{finest[0]}_eta_{finest[1]}"]]
                with np.errstate(over="ignore"):
                    physical[parameter] = (
                        np.exp(coordinate) if self.node_positive[finest] else coordinate
                    )
                continue
            if parameter in self.legacy_levels:
                mu_index = self.layout.slices[f"{parameter}_mu"].start
                positive = self.hierarchy_positive[parameter]
                population = (
                    math.exp(float(q[mu_index])) if positive else float(q[mu_index])
                )
                term, slope = _flat_prior_logpdf(effect.mu_prior, population)
                if not math.isfinite(term):
                    return -math.inf, {}
                logp += term + (float(q[mu_index]) if positive else 0.0)
                if grad is not None:
                    grad[mu_index] += slope * population + 1.0 if positive else slope
                for level in self.legacy_levels[parameter]:
                    if level.omega_prior is not None:
                        omega_index = self.layout.slices[
                            f"{parameter}_omega_{level.factor}"
                        ].start
                        omega = math.exp(float(q[omega_index]))
                        if omega <= 0:
                            return -math.inf, {}
                        omega_term, omega_slope = _flat_prior_logpdf(
                            level.omega_prior, omega
                        )
                        if not math.isfinite(omega_term):
                            return -math.inf, {}
                        logp += omega_term + float(q[omega_index])
                        if grad is not None:
                            grad[omega_index] += omega_slope * omega + 1.0
                    eta_site = self.layout.slices[f"{parameter}_eta_{level.factor}"]
                    eta = q[eta_site]
                    logp -= 0.5 * float(np.sum(eta**2))
                    if grad is not None:
                        grad[eta_site] -= eta
                chain = self._legacy_chain(parameter, q)
                if chain is None:
                    return -math.inf, {}
                with np.errstate(over="ignore"):
                    values = np.exp(chain.latent) if positive else chain.latent
                if not np.all(np.isfinite(values)):
                    return -math.inf, {}
                physical[parameter] = values
                continue
            if not self.levels[parameter]:
                site_index = self.layout.slices[f"{parameter}_mu"].start
                positive = effect.mu_prior.support == "positive"
                value = (
                    math.exp(float(q[site_index])) if positive else float(q[site_index])
                )
                term, slope = _flat_prior_logpdf(effect.mu_prior, value)
                if not math.isfinite(term):
                    return -math.inf, {}
                logp += term + (float(q[site_index]) if positive else 0.0)
                if grad is not None:
                    grad[site_index] += (slope * value + 1.0) if positive else slope
                physical[parameter] = np.full(self.layout.finest_groups, value)
                continue
            mu_index = self.layout.slices[f"{parameter}_mu"].start
            if effect.mu_prior.distribution == "lognormal":
                prior = effect.mu_prior.parameters
                mean = float(prior["meanlog"])
                sd = float(prior["sdlog"])
                residual = float(q[mu_index]) - mean
                logp += -0.5 * (residual / sd) ** 2 - math.log(sd) - constant
                if grad is not None:
                    grad[mu_index] -= residual / sd**2
            else:
                positive = self.hierarchy_positive[parameter]
                value = math.exp(float(q[mu_index])) if positive else float(q[mu_index])
                term, slope = _flat_prior_logpdf(effect.mu_prior, value)
                if not math.isfinite(term):
                    return -math.inf, {}
                logp += term + (float(q[mu_index]) if positive else 0.0)
                if grad is not None:
                    grad[mu_index] += (slope * value + 1.0) if positive else slope
            parent_index = mu_index
            for factor, spread, parent_map in self.levels[parameter]:
                if isinstance(spread, ConditionalDistributionSpec):
                    level_logp = self._generic_level_terms(
                        (parameter, factor), spread, q, grad
                    )
                    if not math.isfinite(level_logp):
                        return -math.inf, {}
                    logp += level_logp
                    parent_index = self.layout.slices[f"{parameter}_eta_{factor}"].start
                    continue
                scale_value: _DifferentiatedValue | None
                conditional_sd: float | np.ndarray
                if isinstance(spread, ExpressionIR):
                    scale_value = self._expression_value(spread, (parameter, factor), q)
                    conditional_sd = scale_value.value
                elif isinstance(spread, float):
                    scale_value = None
                    conditional_sd = spread
                else:
                    scale_value = None
                    conditional_sd = float(physical[spread.name][0]) ** spread.exponent
                if (
                    (scale_value is not None and not scale_value.valid)
                    or not np.all(np.isfinite(conditional_sd))
                    or np.any(np.asarray(conditional_sd) <= 0)
                ):
                    return -math.inf, {}
                site = self.layout.slices[f"{parameter}_eta_{factor}"]
                child = q[site]
                expression_mean = self.expression_means.get((parameter, factor))
                mean_value = (
                    self._expression_value(expression_mean, (parameter, factor), q)
                    if expression_mean is not None
                    else None
                )
                if mean_value is not None and not mean_value.valid:
                    return -math.inf, {}
                mean_parameter = self.population_means.get((parameter, factor))
                group_mean = self.group_means.get((parameter, factor))
                mean_index = (
                    self.layout.slices[f"{mean_parameter}_mu"].start
                    if mean_parameter is not None
                    else parent_index
                )
                if mean_value is not None:
                    parent = mean_value.value
                elif group_mean is not None:
                    source_site, mapping = group_mean
                    parent = q[self.layout.slices[source_site]][mapping]
                elif mean_parameter is not None or parent_map is None:
                    parent = q[mean_index]
                else:
                    parent = q[mean_index + parent_map]
                coordinate_shift = self.coordinate_shifts.get((parameter, factor))
                if coordinate_shift is not None:
                    shift_index = self.layout.slices[f"{coordinate_shift[0]}_mu"].start
                    parent = parent + coordinate_shift[1] * q[shift_index]
                residuals = child - parent
                squared = (residuals / conditional_sd) ** 2
                df = self.student_t_df.get((parameter, factor))
                if df is None:
                    logp += float(
                        np.sum(-0.5 * squared - np.log(conditional_sd) - constant)
                    )
                    scale_score = squared - 1.0
                    # Divide in stages: a finite SD can have an overflowing
                    # square, or an underflowing square even for zero residuals.
                    contributions = (residuals / conditional_sd) / conditional_sd
                else:
                    log_constant = (
                        math.lgamma((df + 1.0) / 2.0)
                        - math.lgamma(df / 2.0)
                        - 0.5 * math.log(df * math.pi)
                    )
                    logp += float(
                        np.sum(
                            log_constant
                            - np.log(conditional_sd)
                            - 0.5 * (df + 1.0) * np.log1p(squared / df)
                        )
                    )
                    weight = (df + 1.0) / (df + squared)
                    scale_score = weight * squared - 1.0
                    contributions = (
                        weight * (residuals / conditional_sd)
                    ) / conditional_sd
                if grad is not None:
                    if isinstance(spread, _EstimatedSpread):
                        grad[self.layout.slices[f"{spread.name}_mu"].start] += (
                            spread.exponent * float(np.sum(scale_score))
                        )
                    if scale_value is not None:
                        scale_value.pullback(scale_score / conditional_sd, grad)
                    grad[site] -= contributions
                    if coordinate_shift is not None:
                        grad[shift_index] += coordinate_shift[1] * float(
                            np.sum(contributions)
                        )
                    if mean_value is not None:
                        mean_value.pullback(contributions, grad)
                    elif group_mean is not None:
                        np.add.at(
                            grad,
                            self.layout.slices[source_site].start + mapping,
                            contributions,
                        )
                    elif mean_parameter is not None or parent_map is None:
                        grad[mean_index] += float(np.sum(contributions))
                    else:
                        np.add.at(grad, mean_index + parent_map, contributions)
                parent_index = site.start
            finest = (parameter, self.levels[parameter][-1][0])
            coordinate = q[self.layout.slices[f"{finest[0]}_eta_{finest[1]}"]]
            physical[parameter] = (
                np.exp(coordinate) if self.node_positive[finest] else coordinate
            )
        return logp, physical

    def _generic_level_terms(
        self,
        key: tuple[str, str],
        spec: ConditionalDistributionSpec,
        q: np.ndarray,
        grad: np.ndarray | None,
    ) -> float:
        """Conditional density of one explicit node for any supported family.

        Every argument goes through the differentiated-expression pullback.
        Positive-support families add the log-coordinate Jacobian.
        """
        site = self.layout.slices[f"{key[0]}_eta_{key[1]}"]
        coordinate = q[site]
        with np.errstate(over="ignore"):
            value = np.exp(coordinate) if spec.positive else coordinate
        arguments = {
            name: self._expression_value(expression, key, q)
            for name, expression in spec.parameters.items()
        }
        if not all(argument.valid for argument in arguments.values()):
            return -math.inf
        terms = _conditional_family_terms(
            spec.distribution,
            value,
            {name: argument.value for name, argument in arguments.items()},
        )
        if terms is None:
            return -math.inf
        density, value_score, scores = terms
        logp = float(np.sum(density))
        if spec.positive:
            logp += float(np.sum(coordinate))
        if grad is not None:
            grad[site] += value_score * value + 1.0 if spec.positive else value_score
            for name, argument in arguments.items():
                argument.pullback(scores[name], grad)
        return logp

    def _legacy_chain(self, parameter: str, q: np.ndarray) -> _LegacyChain | None:
        """Assemble a legacy effect's link values as `assemble_hierarchical_values`.

        Returns ``None`` when a log-link parent or a variance is not positive.
        """
        positive = self.hierarchy_positive[parameter]
        base_index = self.layout.slices[f"{parameter}_mu"].start
        base_value, base_slope = float(q[base_index]), 1.0
        offsets: list[tuple[int, float, float, int, np.ndarray]] = []
        for level in self.legacy_levels[parameter]:
            if level.parent is not None:
                base_index = self.layout.slices[f"{level.parent}_mu"].start
                coordinate = float(q[base_index])
                if self.population_positive[level.parent]:
                    if positive:
                        base_value, base_slope = coordinate, 1.0
                    else:
                        base_value = base_slope = math.exp(coordinate)
                elif positive:
                    if coordinate <= 0:
                        return None
                    base_value, base_slope = math.log(coordinate), 1.0 / coordinate
                else:
                    base_value, base_slope = coordinate, 1.0
                offsets = []
            if level.variability is None:
                omega_index = self.layout.slices[
                    f"{parameter}_omega_{level.factor}"
                ].start
                omega = omega_slope = math.exp(float(q[omega_index]))
            else:
                omega_index = self.layout.slices[f"{level.variability}_mu"].start
                coordinate = float(q[omega_index])
                if self.population_positive[level.variability]:
                    variance = variance_slope = math.exp(coordinate)
                else:
                    variance, variance_slope = coordinate, 1.0
                if variance <= 0:
                    return None
                omega = math.sqrt(variance)
                omega_slope = 0.5 * variance_slope / omega
            offsets.append(
                (
                    omega_index,
                    omega,
                    omega_slope,
                    self.layout.slices[f"{parameter}_eta_{level.factor}"].start,
                    level.mapping,
                )
            )
        latent = np.full(self.layout.finest_groups, base_value)
        for _, omega, _, eta_start, mapping in offsets:
            latent = latent + omega * q[eta_start + mapping]
        return _LegacyChain(latent, base_index, base_slope, tuple(offsets))

    def _centered_position(
        self, position: np.ndarray
    ) -> tuple[np.ndarray, float, list[_NoncenteredStep]] | None:
        """Map sampler offsets ``z`` to centered coordinates ``loc + scale * z``.

        Nodes are visited in dependency order, so every location and scale
        reads already-centered parent and population coordinates. The map is
        triangular with log-determinant ``sum(log scale)``. Returns ``None``
        for a position whose location or scale is invalid.
        """
        q = np.array(position, dtype=float)
        log_determinant = 0.0
        steps: list[_NoncenteredStep] = []
        for key, spec, site in self.noncentered_nodes:
            location_name, scale_name = AFFINE_ARGUMENTS[spec.distribution]
            location = self._expression_value(spec.parameters[location_name], key, q)
            scale = self._expression_value(spec.parameters[scale_name], key, q)
            if (
                not location.valid
                or not scale.valid
                or not np.all(np.isfinite(scale.value))
                or np.any(scale.value <= 0)
            ):
                return None
            offsets = q[site].copy()
            q[site] = location.value + scale.value * offsets
            log_determinant += float(np.sum(np.log(scale.value)))
            steps.append(_NoncenteredStep(site, offsets, location, scale))
        return q, log_determinant, steps

    @staticmethod
    def _offset_gradient(steps: list[_NoncenteredStep], grad: np.ndarray) -> None:
        """Pull a centered-coordinate gradient back to sampler offsets in place.

        ``grad`` must already include the log-determinant's derivatives. In
        reverse dependency order each node's centered gradient is complete
        before it is converted to ``scale * g`` and pushed to its location
        and scale inputs.
        """
        for step in reversed(steps):
            centered = grad[step.site].copy()
            grad[step.site] = step.scale.value * centered
            step.location.pullback(centered, grad)
            step.scale.pullback(centered * step.offsets, grad)

    def _evaluate(
        self,
        position: np.ndarray,
        *,
        gradient: bool,
        record_signature: EventSignatureRecorder | None = None,
    ) -> tuple[float, np.ndarray | None]:
        if not self.noncentered_nodes:
            return self._evaluate_centered(
                position, gradient=gradient, record_signature=record_signature
            )
        u = np.asarray(position, dtype=float)
        if u.shape != self.layout.initial.shape:
            raise ValueError("native gradient coordinate shape mismatch")
        if not np.all(np.isfinite(u)):
            raise ValueError("native gradient coordinates must be finite")
        mapped = self._centered_position(u)
        if mapped is None or not np.all(np.isfinite(mapped[0])):
            return -math.inf, np.zeros_like(u) if gradient else None
        q, log_determinant, steps = mapped
        logp, grad = self._evaluate_centered(
            q, gradient=gradient, record_signature=record_signature
        )
        if not math.isfinite(logp):
            return -math.inf, np.zeros_like(u) if gradient else None
        if grad is not None:
            for step in steps:
                step.scale.pullback(1.0 / step.scale.value, grad)
            self._offset_gradient(steps, grad)
        return logp + log_determinant, grad

    def _evaluate_centered(
        self,
        position: np.ndarray,
        *,
        gradient: bool,
        record_signature: EventSignatureRecorder | None = None,
    ) -> tuple[float, np.ndarray | None]:
        q = np.asarray(position, dtype=float)
        if q.shape != self.layout.initial.shape:
            raise ValueError("native gradient coordinate shape mismatch")
        if not np.all(np.isfinite(q)):
            raise ValueError("native gradient coordinates must be finite")
        if np.max(q) > 700:
            return -math.inf, np.zeros_like(q) if gradient else None
        grad = np.zeros_like(q) if gradient else None
        logp, physical = self._statistical_terms(q, grad)
        logp += self._noise_prior_terms(q, grad)
        if not math.isfinite(logp):
            return -math.inf, np.zeros_like(q) if gradient else None
        sigmas, proportionals = self._noise_scales(q)
        legacy_chains: dict[str, _LegacyChain] = {}
        if gradient:
            for parameter in self.legacy_levels:
                chain = self._legacy_chain(parameter, q)
                # _statistical_terms already rejected positions without a chain.
                assert chain is not None
                legacy_chains[parameter] = chain
        dataset = self.prepared.dataset
        observed = np.asarray(dataset.observations)
        output_index = np.asarray(self.layout.observation_output_index, dtype=int)
        constant = 0.5 * math.log(2.0 * math.pi)
        for group, workspace in enumerate(self.prepared.native_workspaces):
            rows = self.group_rows[group]
            if not len(rows):
                continue
            parameters = {
                name: float(values[group])
                for name, values in physical.items()
                if name in self.parameters
            }
            parameters.update(self.prepared.covariates[group])
            if gradient:
                solution = workspace.solve_with_sensitivities(parameters)
            else:
                solution = workspace.solve(parameters)
            if record_signature is not None:
                record_signature(
                    group, tuple(name for _, name in self.native.root_trace())
                )
            times = self.group_time_positions[group]
            outputs = output_index[rows]
            columns = self.output_columns[outputs]
            prediction = (
                np.asarray(
                    [
                        solution.outputs[self.native.output_names[column]][time]
                        for time, column in zip(times, columns, strict=True)
                    ]
                )
                if gradient
                else solution[times, columns]
            )
            obs = observed[rows]
            sigma = sigmas[outputs]
            proportional = proportionals[outputs]
            if not np.all(np.isfinite(prediction)):
                return -math.inf, np.zeros_like(q) if gradient else None
            is_lognormal = self.lognormal_outputs[outputs]
            if np.any(is_lognormal & (prediction <= 0)):
                return -math.inf, np.zeros_like(q) if gradient else None
            pointwise = np.empty_like(prediction)
            derivative = np.empty_like(prediction) if grad is not None else None
            gaussian = self.gaussian_outputs[outputs]
            proportional_mask = self.proportional_outputs[outputs]
            combined = self.combined_outputs[outputs]
            scale = sigma.copy()
            with np.errstate(over="ignore", under="ignore"):
                scale[proportional_mask] = noise_scale(
                    ErrorModelKind.PROPORTIONAL,
                    prediction[proportional_mask],
                    sigma[proportional_mask],
                    0.0,
                    np,
                )
                scale[combined] = noise_scale(
                    ErrorModelKind.COMBINED,
                    prediction[combined],
                    sigma[combined],
                    proportional[combined],
                    np,
                )
            if np.any(gaussian):
                if np.any(gaussian & ((scale <= 0) | ~np.isfinite(scale))):
                    return -math.inf, np.zeros_like(q) if gradient else None
                residual = (obs[gaussian] - prediction[gaussian]) / scale[gaussian]
                pointwise[gaussian] = (
                    -0.5 * residual**2 - np.log(scale[gaussian]) - constant
                )
                if derivative is not None:
                    scale_slope = np.zeros_like(prediction)
                    scale_slope[proportional_mask] = sigma[proportional_mask] * np.sign(
                        prediction[proportional_mask]
                    )
                    scale_slope[combined] = proportional[combined] * np.sign(
                        prediction[combined]
                    )
                    derivative[gaussian] = (
                        residual / scale[gaussian]
                        + (residual**2 - 1.0) * scale_slope[gaussian] / scale[gaussian]
                    )
            log_ratio = np.empty(0)
            if np.any(is_lognormal):
                pointwise[is_lognormal], log_ratio = lognormal_log_density(
                    obs[is_lognormal], prediction[is_lognormal], sigma[is_lognormal]
                )
                if derivative is not None:
                    derivative[is_lognormal] = log_ratio / (
                        sigma[is_lognormal] ** 2 * prediction[is_lognormal]
                    )
            for kind in (
                ErrorModelKind.POISSON,
                ErrorModelKind.BINOMIAL,
                ErrorModelKind.BERNOULLI,
            ):
                mask = np.asarray(
                    [self.output_models[output] is kind for output in outputs],
                    dtype=bool,
                )
                if not np.any(mask):
                    continue
                values = prediction[mask]
                if np.any(values < 0) or (
                    kind is not ErrorModelKind.POISSON and np.any(values > 1)
                ):
                    return -math.inf, np.zeros_like(q) if gradient else None
                trials = None if dataset.trials is None else dataset.trials[rows[mask]]
                terms, slopes = _discrete_likelihood_terms(
                    kind, obs[mask], values, trials
                )
                pointwise[mask] = terms
                if derivative is not None:
                    derivative[mask] = slopes
            if not np.all(np.isfinite(pointwise)):
                return -math.inf, np.zeros_like(q) if gradient else None
            logp += float(np.sum(pointwise))
            if grad is not None:
                assert derivative is not None
                # Noise-site gradients include each scale's log derivative.
                z = np.zeros_like(prediction)
                z[gaussian] = (obs[gaussian] - prediction[gaussian]) / scale[gaussian]
                z[is_lognormal] = log_ratio / sigma[is_lognormal]
                for output in np.unique(outputs):
                    index = int(output)
                    if not self.continuous_outputs[index]:
                        continue
                    output_rows = outputs == output
                    noise_slope = z[output_rows] ** 2 - 1.0
                    sigma_site = self.output_sigma_site[index]
                    if sigma_site is not None:
                        if self.combined_outputs[index]:
                            sigma_factor = sigma[output_rows] / scale[output_rows]
                        else:
                            sigma_factor = np.ones(np.count_nonzero(output_rows))
                        grad[self.layout.slices[sigma_site].start] += float(
                            np.sum(noise_slope * sigma_factor)
                        )
                    proportional_site = self.output_proportional_site[index]
                    if proportional_site is not None and self.combined_outputs[index]:
                        grad[self.layout.slices[proportional_site].start] += float(
                            np.sum(
                                noise_slope
                                * proportional[output_rows]
                                * np.abs(prediction[output_rows])
                                / scale[output_rows]
                            )
                        )
                sensitivity = solution.output_sensitivities[times, columns, :]
                physical_gradient = np.sum(derivative[:, None] * sensitivity, axis=0)
                parameter_environment = {
                    name: float(workspace.parameters[index])
                    for index, name in enumerate(workspace.plan.parameter_names)
                }
                for parameter_index, parameter in enumerate(self.parameters):
                    contribution = physical_gradient[parameter_index]
                    for column, factor in self.parameter_chain[parameter]:
                        contribution = contribution + physical_gradient[
                            column
                        ] * eval_expression(factor, parameter_environment)
                    if parameter in self.legacy_levels:
                        weighted = contribution * (
                            physical[parameter][group]
                            if self.hierarchy_positive[parameter]
                            else 1.0
                        )
                        chain = legacy_chains[parameter]
                        grad[chain.base_index] += weighted * chain.base_slope
                        for (
                            omega_index,
                            omega,
                            omega_slope,
                            eta_start,
                            mapping,
                        ) in chain.offsets:
                            eta_index = eta_start + mapping[group]
                            grad[eta_index] += weighted * omega
                            grad[omega_index] += weighted * omega_slope * q[eta_index]
                        continue
                    if not self.levels[parameter]:
                        effect = self.ode_effects[parameter_index]
                        assert effect.mu_prior is not None
                        scale = (
                            physical[parameter][group]
                            if effect.mu_prior.support == "positive"
                            else 1.0
                        )
                        grad[self.layout.slices[f"{parameter}_mu"].start] += (
                            contribution * scale
                        )
                        continue
                    finest = self.levels[parameter][-1][0]
                    site = self.layout.slices[f"{parameter}_eta_{finest}"]
                    grad[site.start + group] += contribution * (
                        physical[parameter][group]
                        if self.node_positive[parameter, finest]
                        else 1.0
                    )
        return logp, grad

    def log_density_and_grad(self, position: np.ndarray) -> tuple[float, np.ndarray]:
        logp, grad = self._evaluate(position, gradient=True)
        assert grad is not None
        return logp, grad

    def log_density(self, position: np.ndarray) -> float:
        # Mici may reuse the density returned by the gradient callback. NUTS/HMC
        # must see the same numerical Hamiltonian whether that cache is warm
        # or cold: value-only and sensitivity integration can round differently.
        logp, _ = self._evaluate(
            position, gradient=self._consistent_hamiltonian_density
        )
        return logp

    def replay_event_signatures(
        self, position: np.ndarray, record_signature: EventSignatureRecorder
    ) -> bool:
        from kinedym.backends.native_ode import NativeOdeNumericalError

        try:
            logp, _ = self._evaluate(
                position,
                gradient=self._consistent_hamiltonian_density,
                record_signature=record_signature,
            )
        except NativeOdeNumericalError:
            return False
        return math.isfinite(logp)

    def pointwise_log_likelihood(self, position: np.ndarray) -> np.ndarray:
        """Evaluate observed-data terms for one retained target position."""
        q = np.asarray(position, dtype=float)
        if q.shape != self.layout.initial.shape or not np.all(np.isfinite(q)):
            raise ValueError("native gradient coordinate shape mismatch")
        if self.noncentered_nodes:
            mapped = self._centered_position(q)
            if mapped is None:
                raise ValueError("retained native NUTS draw has invalid likelihood")
            q = mapped[0]
        if np.max(q) > 700:
            raise ValueError("retained native NUTS draw has invalid likelihood")
        statistical_logp, physical = self._statistical_terms(q, None)
        if not math.isfinite(statistical_logp + self._noise_prior_terms(q, None)):
            raise ValueError("retained native NUTS draw has invalid likelihood")
        predictions = np.stack(
            [
                self.prepared.predict_group(group, physical)
                for group in range(self.layout.finest_groups)
            ]
        )
        pointwise = self.prepared.pointwise(self._noise_positive(q), predictions)
        if pointwise is None or not np.all(np.isfinite(pointwise)):
            raise ValueError("retained native NUTS draw has invalid likelihood")
        return pointwise
