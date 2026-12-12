"""Shared distribution signatures and argument units.

Context availability is explicit. Numeric support, transformations, expression
scopes, and backend implementations remain with their respective consumers.
"""

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from kinedym.units import Unit, UnitSystem

DistributionContext = Literal["forward", "prior", "conditional"]
_ALL: frozenset[DistributionContext] = frozenset({"forward", "prior", "conditional"})
_FORWARD: frozenset[DistributionContext] = frozenset({"forward"})


@dataclass(frozen=True, slots=True)
class DistributionSchema:
    """Canonical arguments plus authored unit roles and context exceptions.

    ``positive`` describes nondegenerate continuous density parameters. Forward
    samplers retain their own numeric checks (including deterministic limits).
    Lognormal alternate keywords lower to the canonical signature below.
    """

    arguments: tuple[str, ...]
    contexts: frozenset[DistributionContext] = _ALL
    positive: tuple[str, ...] = ()
    dimensionless: tuple[str, ...] = ()
    reciprocal: tuple[str, ...] = ()
    optional: frozenset[str] = frozenset()

    @property
    def required(self) -> frozenset[str]:
        return frozenset(self.arguments)


DISTRIBUTION_SCHEMAS: Mapping[str, DistributionSchema] = MappingProxyType(
    {
        "normal": DistributionSchema(
            ("mean", "sd"),
            positive=("sd",),
        ),
        "lognormal": DistributionSchema(
            ("meanlog", "sdlog"),
            positive=("sdlog",),
            dimensionless=("meanlog", "sdlog", "gsd"),
        ),
        "trunclognormal": DistributionSchema(
            ("meanlog", "sdlog", "lower"),
            positive=("sdlog",),
            optional=frozenset({"upper"}),
            dimensionless=("meanlog", "sdlog", "gsd"),
        ),
        "uniform": DistributionSchema(("lower", "upper")),
        "loguniform": DistributionSchema(
            ("lower", "upper"), positive=("lower", "upper")
        ),
        "mcsim_loguniform": DistributionSchema(
            ("lower", "upper"),
            contexts=frozenset({"prior", "conditional"}),
            positive=("lower", "upper"),
        ),
        "halfnormal": DistributionSchema(("sd",), positive=("sd",)),
        "halfcauchy": DistributionSchema(("scale",), positive=("scale",)),
        "cauchy": DistributionSchema(
            ("scale",), contexts=_FORWARD, positive=("scale",)
        ),
        "student_t": DistributionSchema(
            ("df", "loc", "scale"),
            positive=("df", "scale"),
            dimensionless=("df",),
        ),
        "genlognormal": DistributionSchema(
            ("mean", "sd_normal", "sd_log"),
            contexts=_FORWARD,
            positive=("sd_log",),
            dimensionless=("sd_log",),
        ),
        "piecewise_density": DistributionSchema(
            ("minimum", "left", "right", "maximum"), contexts=_FORWARD
        ),
        "folded_student_t": DistributionSchema(
            ("df", "loc", "scale"),
            positive=("df", "scale"),
            dimensionless=("df",),
        ),
        "truncnormal": DistributionSchema(
            ("mean", "sd", "lower"),
            positive=("sd",),
            optional=frozenset({"upper"}),
        ),
        "beta": DistributionSchema(
            ("alpha", "beta"),
            positive=("alpha", "beta"),
            dimensionless=("alpha", "beta"),
        ),
        "scaled_beta": DistributionSchema(
            ("alpha", "beta", "lower", "upper"),
            contexts=_FORWARD,
            positive=("alpha", "beta"),
            dimensionless=("alpha", "beta"),
        ),
        "gamma": DistributionSchema(
            ("shape", "rate"),
            positive=("shape", "rate"),
            dimensionless=("shape",),
            reciprocal=("rate",),
        ),
        "invgamma": DistributionSchema(
            ("shape", "scale"),
            positive=("shape", "scale"),
            dimensionless=("shape",),
        ),
        "truncinvgamma": DistributionSchema(
            ("shape", "scale", "lower", "upper"),
            contexts=_FORWARD,
            positive=("shape", "scale"),
            dimensionless=("shape",),
        ),
        "exponential": DistributionSchema(
            ("rate",), positive=("rate",), reciprocal=("rate",)
        ),
        "poisson": DistributionSchema(
            ("rate",), contexts=_FORWARD, dimensionless=("rate",)
        ),
        "binomial": DistributionSchema(
            ("probability", "trials"),
            contexts=_FORWARD,
            dimensionless=("probability", "trials"),
        ),
        "negative_binomial": DistributionSchema(
            ("failures", "probability"),
            contexts=_FORWARD,
            dimensionless=("failures", "probability"),
        ),
        "binomial_beta": DistributionSchema(
            ("expectation", "alpha", "beta"),
            contexts=_FORWARD,
            positive=("alpha", "beta"),
            dimensionless=("expectation", "alpha", "beta"),
        ),
    }
)


def _schemas_for(context: DistributionContext) -> Mapping[str, DistributionSchema]:
    return MappingProxyType(
        {
            name: schema
            for name, schema in DISTRIBUTION_SCHEMAS.items()
            if context in schema.contexts
        }
    )


FORWARD_DISTRIBUTIONS = _schemas_for("forward")
PRIOR_DISTRIBUTIONS = _schemas_for("prior")
CONDITIONAL_DISTRIBUTIONS = _schemas_for("conditional")
# Scale quantities do not acquire affine unit offsets in prior conversion.
SCALE_ARGUMENTS = frozenset({"sd", "scale", "sdlog", "gsd", "rate"})


def distribution_argument_unit(
    distribution: str,
    label: int | str,
    parameter_unit: str | Unit | None,
    unit_system: UnitSystem,
) -> Unit | None:
    """Resolve an argument's dimension in checking and numeric lowering."""
    schema = DISTRIBUTION_SCHEMAS.get(distribution)
    dimensionless = unit_system.parse("unitless")
    if schema is not None and label in schema.dimensionless:
        return dimensionless
    if parameter_unit is None:
        return None
    target = (
        unit_system.parse(parameter_unit)
        if isinstance(parameter_unit, str)
        else parameter_unit
    )
    if schema is not None and label in schema.reciprocal:
        return unit_system.divide(dimensionless, target)
    return target


# `lognormal(...)` is parameterized the same way in every context (montecarlo
# `vary`, estimation `priors`, hierarchical omega, and `noise ~ ...`). It takes
# exactly one *location* keyword and one *scale* keyword; each keyword names its
# own scale, so any of the four combinations is unambiguous:
#
#   location:  meanlog  -- mean of the underlying normal (log scale)
#              gm       -- geometric mean == median (natural scale)
#   scale:     sdlog    -- SD of the underlying normal (log scale)
#              gsd      -- geometric SD, > 1 (natural scale)
#
# Everything lowers to the canonical (meanlog, sdlog) pair. The older bare
# `mean`/`sd` spelling is rejected: it silently meant log-scale in a montecarlo
# task but natural-scale in an estimation prior, an easy off-by-exp() mistake.
LOGNORMAL_LOCATION_KEYWORDS: tuple[str, str] = ("meanlog", "gm")
LOGNORMAL_SCALE_KEYWORDS: tuple[str, str] = ("sdlog", "gsd")
LOGNORMAL_KEYWORDS: frozenset[str] = frozenset(
    LOGNORMAL_LOCATION_KEYWORDS + LOGNORMAL_SCALE_KEYWORDS
)
_LOGNORMAL_LEGACY_HINT: Mapping[str, str] = {
    "mean": "meanlog (log-scale mean) or gm (geometric mean / median)",
    "mu": "meanlog",
    "median": "gm",
    "sd": "sdlog (log-scale SD) or gsd (geometric SD)",
    "sigma": "sdlog",
    "variance": "sdlog (pass a standard deviation, not a variance)",
}


def lognormal_keyword_error(
    provided: Collection[str], *, truncated: bool = False
) -> str | None:
    """Return an error message if `provided` is not exactly one lognormal
    location keyword plus one scale keyword, else ``None``.

    With ``truncated=True``, also require ``lower`` and permit ``upper``.

    Shared by the checker and the runtime so a montecarlo `vary` entry and an
    estimation prior reject (and accept) the same calls.
    """
    names = set(provided)
    if truncated:
        if "lower" not in names:
            return "trunclognormal requires a natural-scale lower bound"
        names -= {"lower", "upper"}
    locations = names & {*LOGNORMAL_LOCATION_KEYWORDS}
    scales = names & {*LOGNORMAL_SCALE_KEYWORDS}
    unknown = names - LOGNORMAL_KEYWORDS
    if len(locations) == 1 and len(scales) == 1 and not unknown:
        return None
    legacy = [name for name in sorted(names) if name in _LOGNORMAL_LEGACY_HINT]
    hint = ""
    if legacy:
        hint = (
            " ("
            + "; ".join(
                f"use {_LOGNORMAL_LEGACY_HINT[name]} instead of {name!r}"
                for name in legacy
            )
            + ")"
        )
    elif unknown:
        hint = f" (unexpected: {', '.join(sorted(unknown))})"
    return (
        "lognormal takes one location keyword (meanlog or gm) and one scale "
        "keyword (sdlog or gsd)" + hint
    )


def normalize_lognormal_parameters(values: Mapping[str, float]) -> dict[str, float]:
    """Validate a lognormal parameter mapping and lower it to the canonical
    ``{"meanlog", "sdlog"}`` pair.

    Accepts any (location, scale) keyword combination. Raises ``ValueError`` on
    an unrecognized/incomplete keyword set or an out-of-range value
    (``sdlog <= 0``, ``gm <= 0``, ``gsd <= 1``, or a non-finite parameter).
    """
    error = lognormal_keyword_error(values.keys())
    if error is not None:
        raise ValueError(error)
    if "gm" in values:
        gm = float(values["gm"])
        if gm <= 0:
            raise ValueError("lognormal gm (geometric mean) must be positive")
        meanlog = math.log(gm)
    else:
        meanlog = float(values["meanlog"])
    if "gsd" in values:
        gsd = float(values["gsd"])
        if gsd <= 1:
            raise ValueError(
                "lognormal gsd (geometric SD) must be greater than 1; it is a "
                "multiplicative spread, so gsd = 1 is a point mass"
            )
        sdlog = math.log(gsd)
    else:
        sdlog = float(values["sdlog"])
        if sdlog <= 0:
            raise ValueError("lognormal sdlog must be positive")
    if not math.isfinite(meanlog) or not math.isfinite(sdlog):
        raise ValueError("lognormal parameters must be finite")
    return {"meanlog": meanlog, "sdlog": sdlog}


def normalize_truncated_lognormal_parameters(
    values: Mapping[str, float],
) -> dict[str, float]:
    """Normalize a bounded lognormal prior to canonical parameters.

    Accepts any lognormal location/scale keyword pair for the underlying
    lognormal, plus natural-space ``lower`` and optional ``upper`` bounds.
    Zero is a valid lower bound. An omitted or infinite upper bound is omitted
    from the canonical mapping, meaning no upper truncation.
    This is the direct Kinedym representation of MCSim's
    ``TruncLogNormal(gm, gsd, lower, upper)``.
    """
    error = lognormal_keyword_error(values.keys(), truncated=True)
    if error is not None:
        raise ValueError(error)
    location_scale = normalize_lognormal_parameters(
        {name: value for name, value in values.items() if name in LOGNORMAL_KEYWORDS}
    )
    lower = float(values["lower"])
    upper = float(values.get("upper", float("inf")))
    if not (math.isfinite(lower) and lower >= 0.0):
        raise ValueError("trunclognormal lower bound must be finite and nonnegative")
    if math.isnan(upper) or upper <= lower:
        raise ValueError("trunclognormal upper bound must exceed its lower bound")
    result = dict(location_scale)
    result["lower"] = lower
    if math.isfinite(upper):
        result["upper"] = upper
    return result
