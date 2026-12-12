"""Explicit continuous conditional distributions and scoped hierarchy graphs.

Model semantics live here, independently of sampler coordinates and ODE solvers.
Explicit nodes use natural coordinates (real support) or log coordinates
(positive support). Legacy random effects retain their non-centered coordinates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kinedym.dataclass_identity import OMIT_WHEN_DEFAULT
from kinedym.distributions import CONDITIONAL_DISTRIBUTIONS, lognormal_keyword_error
from kinedym.ir import (
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    NameIR,
    NumberIR,
    UnaryOpIR,
)

if TYPE_CHECKING:
    from kinedym.hierarchical import FactorIR, LevelEffectSpec, RandomEffectSpec

_REAL = {"normal", "student_t", "uniform", "truncnormal"}
_FUNCTIONS = {"exp", "log", "sqrt", "abs"}
_SCOPES = {"population", "parent", "at"}


def _identifier(expression: ExpressionIR) -> str:
    if not isinstance(expression, NameIR) or len(expression.parts) != 1:
        raise ValueError("conditional scope arguments must be identifiers")
    return expression.parts[0]


def references(expression: ExpressionIR) -> tuple[tuple[str, str, str | None], ...]:
    """Validate a numeric expression and collect explicitly scoped references."""
    if isinstance(expression, NumberIR):
        if expression.unit is not None:
            raise ValueError(
                "numeric conditional specs require model-unit expressions; "
                "prepare unit literals with the model before constructing a spec"
            )
        if not np.isfinite(expression.value):
            raise ValueError("conditional constants must be finite")
        return ()
    if isinstance(expression, NameIR):
        return (("population", _identifier(expression), None),)
    if isinstance(expression, UnaryOpIR) and expression.operator in {"+", "-"}:
        return references(expression.operand)
    if isinstance(expression, BinaryOpIR) and expression.operator in {
        "+",
        "-",
        "*",
        "/",
        "^",
    }:
        return references(expression.left) + references(expression.right)
    if isinstance(expression, FunctionCallIR) and not expression.named_arguments:
        if expression.name in _SCOPES:
            count = 2 if expression.name == "at" else 1
            if len(expression.arguments) != count:
                raise ValueError(
                    f"{expression.name} requires {count} identifier argument(s)"
                )
            return (
                (
                    expression.name,
                    _identifier(expression.arguments[0]),
                    _identifier(expression.arguments[1]) if count == 2 else None,
                ),
            )
        if expression.name in _FUNCTIONS and len(expression.arguments) == 1:
            return references(expression.arguments[0])
    raise ValueError(
        "unsupported conditional expression; use arithmetic, exp/log/sqrt/abs, "
        "population(), parent(), or at()"
    )


@dataclass(frozen=True)
class ConditionalDistributionSpec:
    """Distribution of a group value, not a prior on its spread."""

    distribution: str
    parameters: Mapping[str, ExpressionIR]
    conditioned: float | None = None
    initial: float | None = None
    #: Sampling coordinate: the group's own (log) value, or a standardized
    #: offset ``z`` with ``coordinate = location + scale * z``. It changes
    #: sampler geometry only. Omitted from identities while centered.
    coordinate: Literal["centered", "noncentered"] = field(
        default="centered", metadata=OMIT_WHEN_DEFAULT
    )

    def __post_init__(self) -> None:
        family = self.distribution.lower()
        parameters = dict(self.parameters)
        for name in ("conditioned", "initial"):
            numeric = self.conditioned if name == "conditioned" else self.initial
            expression = parameters.pop(name, None)
            if expression is not None:
                if numeric is not None:
                    raise ValueError(f"{name} value specified twice")
                # Unit lowering resolves constants to the parameter's numeric unit.
                if references(expression):
                    raise ValueError(f"{name} requires a fixed numeric expression")
                from kinedym.backends.scipy import eval_expression

                try:
                    with np.errstate(invalid="raise", divide="raise", over="raise"):
                        value = eval_expression(expression, {})
                except (ArithmeticError, TypeError, ValueError) as constant_error:
                    raise ValueError(
                        f"{name} expression must have a finite real value"
                    ) from constant_error
                object.__setattr__(self, name, value)
            numeric = self.conditioned if name == "conditioned" else self.initial
            if numeric is not None and not np.isfinite(numeric):
                raise ValueError(f"{name} value must be finite")
        if self.initial is not None and self.conditioned is not None:
            raise ValueError("initial and conditioned cannot both be specified")
        if family in {"lognormal", "trunclognormal"}:
            error = lognormal_keyword_error(
                parameters, truncated=family == "trunclognormal"
            )
            if error is not None:
                raise ValueError(error)
            if "gm" in parameters:
                parameters["meanlog"] = FunctionCallIR("log", (parameters.pop("gm"),))
            if "gsd" in parameters:
                parameters["sdlog"] = FunctionCallIR("log", (parameters.pop("gsd"),))
        if family not in CONDITIONAL_DISTRIBUTIONS:
            raise ValueError(
                f"unsupported conditional family {family!r}; "
                f"supported: {', '.join(CONDITIONAL_DISTRIBUTIONS)}"
            )
        if self.initial is not None and family not in _REAL and self.initial <= 0:
            raise ValueError(
                "initial value for a positive conditional must be positive"
            )
        required = CONDITIONAL_DISTRIBUTIONS[family].required
        if (
            not required <= parameters.keys()
            or parameters.keys() - required - CONDITIONAL_DISTRIBUTIONS[family].optional
        ):
            raise ValueError(
                f"{family} conditional requires named arguments: "
                f"{', '.join(sorted(required))}"
            )
        for expression in parameters.values():
            references(expression)
        if self.coordinate not in {"centered", "noncentered"}:
            raise ValueError(f"unknown hierarchy coordinate {self.coordinate!r}")
        if self.coordinate == "noncentered":
            from kinedym.hierarchy_coordinates import noncentered_unsupported_reason

            reason = noncentered_unsupported_reason(
                family, explicit=True, conditioned=self.conditioned is not None
            )
            if reason is not None:
                raise ValueError(f"noncentered coordinates unavailable: {reason}")
        object.__setattr__(self, "distribution", family)
        object.__setattr__(self, "parameters", MappingProxyType(parameters))

    @property
    def positive(self) -> bool:
        return self.distribution not in _REAL

    @classmethod
    def from_call(cls, call: FunctionCallIR) -> ConditionalDistributionSpec:
        if call.arguments:
            raise ValueError("conditional distribution arguments must be named")
        return cls(call.name, call.named_arguments)


def conditional_logpdf(
    spec: ConditionalDistributionSpec,
    value: Any,
    parameters: Mapping[str, Any],
    xp: Any = np,
) -> Any:
    """Natural-scale density; invalid dynamic parameters reject.

    Safe substitute parameters prevent invalid proposals from constructing
    broken distributions. `mcsim_loguniform` explicitly retains the legacy
    MCSim factor rather than a normalized probability density.
    """
    if spec.distribution == "trunclognormal":
        from kinedym._truncated_lognormal import logpdf

        return logpdf(value, parameters, xp)
    value = xp.asarray(value)
    p = dict(parameters)
    valid: Any = xp.isfinite(value)
    for name, item in p.items():
        valid = valid & xp.isfinite(item)
        if name in CONDITIONAL_DISTRIBUTIONS[spec.distribution].positive:
            valid = valid & (item > 0)
            p[name] = xp.where(xp.isfinite(item) & (item > 0), item, 1.0)
        else:
            p[name] = xp.where(xp.isfinite(item), item, 0.0)
    if "lower" in p and "upper" in p:
        ordered = p["upper"] > p["lower"]
        valid = valid & ordered
        p["upper"] = xp.where(ordered, p["upper"], p["lower"] + 1.0)
    family = spec.distribution
    from scipy import stats

    if family == "normal":
        result = stats.norm.logpdf(value, loc=p["mean"], scale=p["sd"])
    elif family == "student_t":
        result = stats.t.logpdf(value, p["df"], loc=p["loc"], scale=p["scale"])
    elif family == "folded_student_t":
        base = stats.t(p["df"], loc=p["loc"], scale=p["scale"])
        result = np.logaddexp(base.logpdf(value), base.logpdf(-value))
        valid = valid & (value >= 0)
    elif family == "lognormal":
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            result = stats.lognorm.logpdf(value, p["sdlog"], scale=np.exp(p["meanlog"]))
        # SciPy divides by exp(meanlog) first; recover representable densities.
        recover = valid & (value > 0) & ~xp.isfinite(result)
        if xp.any(recover):
            from kinedym.likelihood_families import lognormal_logpdf_log_space

            safe_value = xp.where(recover, value, 1.0)
            result = xp.where(
                recover,
                lognormal_logpdf_log_space(safe_value, p["meanlog"], p["sdlog"]),
                result,
            )
    elif family == "gamma":
        result = stats.gamma.logpdf(value, p["shape"], scale=1 / p["rate"])
    elif family == "invgamma":
        result = stats.invgamma.logpdf(value, p["shape"], scale=p["scale"])
    elif family == "beta":
        result = stats.beta.logpdf(value, p["alpha"], p["beta"])
    elif family == "exponential":
        result = stats.expon.logpdf(value, scale=1 / p["rate"])
    elif family == "halfnormal":
        result = stats.halfnorm.logpdf(value, scale=p["sd"])
    elif family == "halfcauchy":
        result = stats.halfcauchy.logpdf(value, scale=p["scale"])
    elif family == "uniform":
        result = stats.uniform.logpdf(
            value, loc=p["lower"], scale=p["upper"] - p["lower"]
        )
    elif family in {"loguniform", "mcsim_loguniform"}:
        from kinedym._loguniform import log_ratio_array

        valid = valid & (value >= p["lower"]) & (value <= p["upper"])
        safe_value = xp.where(valid, value, 1.0)
        normalizer = (
            p["upper"] - p["lower"]
            if family == "mcsim_loguniform"
            else log_ratio_array(p["lower"], p["upper"])
        )
        result = -xp.log(safe_value) - xp.log(normalizer)
    else:
        result = stats.truncnorm.logpdf(
            value,
            (p["lower"] - p["mean"]) / p["sd"],
            (p.get("upper", np.inf) - p["mean"]) / p["sd"],
            loc=p["mean"],
            scale=p["sd"],
        )
    return xp.where(valid & xp.isfinite(result), result, -xp.inf)


AFFINE_ARGUMENTS = {
    "normal": ("mean", "sd"),
    "lognormal": ("meanlog", "sdlog"),
    "student_t": ("loc", "scale"),
}


def noncentered_affine(
    spec: ConditionalDistributionSpec, parameters: Mapping[str, Any]
) -> tuple[Any, Any]:
    """Location and scale of ``coordinate = location + scale * z``.

    The coordinate is the value for normal/student_t and its log for lognormal.
    """
    location, scale = AFFINE_ARGUMENTS[spec.distribution]
    return parameters[location], parameters[scale]


def standardized_logpdf(
    spec: ConditionalDistributionSpec, z: Any, parameters: Mapping[str, Any]
) -> Any:
    """Density of a non-centered offset: the family at location 0, scale 1.

    Together with the affine map this is exactly the centered density plus
    its coordinate Jacobian, without the large cancelling terms at small scale.
    """
    from scipy import stats

    if spec.distribution == "student_t":
        df = parameters["df"]
        return np.where(
            np.isfinite(df) & (df > 0),
            stats.t.logpdf(z, np.where(df > 0, df, 1.0)),
            -np.inf,
        )
    return stats.norm.logpdf(z)


Node = tuple[str, str]
Reference = tuple[str, str, str | None]


class ConditionalPlan:
    """Validated DAG of scalar group distributions with explicit scope binding."""

    def __init__(
        self, effects: Sequence[RandomEffectSpec], factors: Mapping[str, FactorIR]
    ) -> None:
        self.effects = tuple(effects)
        self.factors = dict(factors)
        self.parameters = {effect.parameter for effect in effects}
        self.populations = {
            effect.parameter for effect in effects if effect.mu_prior is not None
        }
        if len(self.parameters) != len(effects):
            raise ValueError("duplicate hierarchy parameter")
        self.nodes: dict[Node, tuple[RandomEffectSpec, LevelEffectSpec]] = {}
        for effect in effects:
            for level in effect.levels:
                key = (effect.parameter, level.factor)
                if key in self.nodes:
                    raise ValueError(f"duplicate conditional node {key}")
                if level.factor not in factors:
                    raise ValueError(f"unknown hierarchy factor {level.factor!r}")
                self.nodes[key] = (effect, level)
        self.ancestors: dict[str, tuple[str, ...]] = {}
        for name in factors:
            checked_factor = factors[name]
            if checked_factor.num_groups < 1:
                raise ValueError(f"factor {name!r} must have at least one group")
            if (
                checked_factor.parent is not None
                and checked_factor.parent in factors
                and (
                    len(checked_factor.parent_of_group) != checked_factor.num_groups
                    or any(
                        not isinstance(index, (int, np.integer))
                        or index < 0
                        or index >= factors[checked_factor.parent].num_groups
                        for index in checked_factor.parent_of_group
                    )
                )
            ):
                raise ValueError(f"invalid parent-group map for factor {name!r}")
            path: list[str] = []
            cursor = factors[name].parent
            while cursor is not None:
                if cursor == name or cursor in path:
                    raise ValueError("cyclic factor hierarchy")
                if cursor not in factors:
                    raise ValueError(f"unknown parent factor {cursor!r}")
                path.append(cursor)
                cursor = factors[cursor].parent
            self.ancestors[name] = tuple(path)
        self.bindings: dict[tuple[Node, Reference], Node | None] = {}
        dependencies: dict[Node, set[Node]] = {}
        for key, (effect, level) in self.nodes.items():
            refs: list[Reference] = []
            if level.conditional is not None:
                for expression in level.conditional.parameters.values():
                    refs.extend(references(expression))
            else:
                if level.parent_parameter is not None or level.conditional_on_parent:
                    refs.append(
                        (
                            "parent"
                            if level.parent_parameter in {None, effect.parameter}
                            else "population",
                            level.parent_parameter or effect.parameter,
                            None,
                        )
                    )
                if level.variability_parameter is not None:
                    refs.append(("population", level.variability_parameter, None))
            dependencies[key] = set()
            for ref in refs:
                scope, parameter, factor = ref
                if parameter not in self.parameters:
                    raise ValueError(
                        f"conditional reference {parameter!r} "
                        "has no declared population prior or group distribution"
                    )
                target = None
                if scope == "parent":
                    target = next(
                        (
                            (parameter, a)
                            for a in self.ancestors[key[1]]
                            if (parameter, a) in self.nodes
                        ),
                        None,
                    )
                elif scope == "at":
                    if factor not in (key[1], *self.ancestors[key[1]]):
                        raise ValueError(
                            f"{key}: at({parameter}, {factor}) "
                            "is not at the same or an ancestor level"
                        )
                    target = (parameter, str(factor))
                    if target not in self.nodes:
                        raise ValueError(f"unknown conditional node {target}")
                if target is None and parameter not in self.populations:
                    raise ValueError(
                        f"conditional reference {parameter!r} has no declared "
                        "population prior; parent() fallback requires a population"
                    )
                self.bindings[(key, ref)] = target
                if target is not None:
                    dependencies[key].add(target)
        ordered: list[Node] = []
        pending = dict(dependencies)
        while pending:
            ready = sorted(key for key, deps in pending.items() if deps <= set(ordered))
            if not ready:
                raise ValueError(f"cyclic conditional dependencies: {sorted(pending)}")
            ordered.extend(ready)
            for key in ready:
                del pending[key]
        self.order = tuple(ordered)
        self.indices: dict[tuple[str, str], np.ndarray] = {}
        for name, group_factor in factors.items():
            indices = np.arange(group_factor.num_groups)
            self.indices[name, name] = indices
            cursor = name
            for ancestor in self.ancestors[name]:
                indices = np.asarray(factors[cursor].parent_of_group, dtype=int)[
                    indices
                ]
                self.indices[name, ancestor] = indices
                cursor = ancestor
        self.explicit_sites = frozenset(
            f"{p}_eta_{f}"
            for (p, f), (_, level) in self.nodes.items()
            if level.conditional is not None
        )

    def evaluate(
        self,
        populations: Mapping[str, Any],
        omega: Mapping[Node, Any],
        coordinates: Mapping[Node, Any],
        finest: str,
        xp: Any = np,
        *,
        density: bool = True,
        initialize: bool = False,
        coordinates_out: dict[Node, Any] | None = None,
    ) -> tuple[dict[str, Any], Any, dict[Node, Any]]:
        """Assemble group values and, optionally, their joint log density.

        ``coordinates_out`` receives the standardized offset used for each
        non-centered node; a centered node's coordinate is its (log) value.
        """
        if finest not in self.factors or any(
            factor not in (finest, *self.ancestors[finest]) for _, factor in self.nodes
        ):
            raise ValueError(
                "conditional nodes must belong to the finest factor's ancestry"
            )
        values: dict[Node, Any] = {}
        total: Any = xp.asarray(0.0)
        expression_domains_valid: Any = xp.asarray(True)

        def resolve(key: Node, ref: Reference) -> Any:
            target = self.bindings[key, ref]
            if target is None:
                return xp.asarray(populations[ref[1]])[..., None]
            return values[target][..., self.indices[key[1], target[1]]]

        def expression_value(expression: ExpressionIR, key: Node) -> Any:
            nonlocal expression_domains_valid
            if isinstance(expression, NumberIR):
                return xp.asarray(expression.value)
            if isinstance(expression, NameIR):
                return resolve(key, ("population", _identifier(expression), None))
            if isinstance(expression, UnaryOpIR):
                operand = expression_value(expression.operand, key)
                return -operand if expression.operator == "-" else operand
            if isinstance(expression, BinaryOpIR):
                a, b = (
                    expression_value(expression.left, key),
                    expression_value(expression.right, key),
                )
                return {
                    "+": xp.add,
                    "-": xp.subtract,
                    "*": xp.multiply,
                    "/": xp.divide,
                    "^": xp.power,
                }[expression.operator](a, b)
            if isinstance(expression, FunctionCallIR):
                if expression.name in _SCOPES:
                    return resolve(key, references(expression)[0])
                operand = expression_value(expression.arguments[0], key)
                if expression.name in {"sqrt", "log"}:
                    valid = xp.isfinite(operand) & (
                        operand >= 0 if expression.name == "sqrt" else operand > 0
                    )
                    expression_domains_valid = expression_domains_valid & (
                        xp.all(valid, axis=-1) if xp.ndim(valid) else valid
                    )
                    # Substitute before evaluating so a rejected variance/GM
                    # cannot produce NaNs in the masked result.
                    safe = xp.where(valid & (operand > 0), operand, 1.0)
                    result = getattr(xp, expression.name)(safe)
                    return xp.where(operand == 0, 0.0, result)
                return getattr(xp, expression.name)(operand)
            raise ValueError("invalid conditional expression")

        for key in self.order:
            effect, level = self.nodes[key]
            q = xp.asarray(coordinates[key])
            if (
                level.conditional is not None
                and level.conditional.coordinate == "noncentered"
            ):
                spec = level.conditional
                parameters = {
                    name: expression_value(expr, key)
                    for name, expr in spec.parameters.items()
                }
                location, scale = noncentered_affine(spec, parameters)
                if initialize:
                    # The location is the conditional's center: z = 0, unless
                    # an explicit initial value fixes the starting group value.
                    start = (
                        xp.zeros(q.shape)
                        if spec.initial is None
                        else (
                            (xp.log(spec.initial) if spec.positive else spec.initial)
                            - location
                        )
                        / scale
                    )
                    q = xp.broadcast_to(start, q.shape)
                coordinate = location + scale * q
                value = xp.exp(coordinate) if spec.positive else coordinate
                if density or initialize:
                    affine_valid = (
                        xp.isfinite(location) & xp.isfinite(scale) & (scale > 0)
                    )
                    logp = standardized_logpdf(spec, q, parameters)
                    total = total + xp.sum(
                        xp.where(affine_valid, logp, -xp.inf), axis=-1
                    )
                if coordinates_out is not None:
                    coordinates_out[key] = q
            elif level.conditional is not None:
                spec = level.conditional
                value = (
                    xp.full(
                        (*q.shape[:-1], self.factors[key[1]].num_groups),
                        spec.conditioned,
                    )
                    if spec.conditioned is not None
                    else xp.exp(q)
                    if spec.positive
                    else q
                )
                if density or initialize:
                    parameters = {
                        name: expression_value(expr, key)
                        for name, expr in spec.parameters.items()
                    }
                    if initialize and spec.conditioned is None:
                        p = parameters
                        family = spec.distribution
                        if family in {"normal", "truncnormal"}:
                            center = p["mean"]
                        elif family == "student_t":
                            center = p["loc"]
                        elif family == "folded_student_t":
                            center = xp.maximum(xp.abs(p["loc"]), p["scale"] * 0.5)
                        elif family == "trunclognormal":
                            from kinedym._truncated_lognormal import initial

                            center = initial(p, xp)
                        elif family == "lognormal":
                            center = xp.exp(p["meanlog"])
                        elif family in {"loguniform", "mcsim_loguniform"}:
                            center = xp.exp(
                                (xp.log(p["lower"]) + xp.log(p["upper"])) / 2
                            )
                        elif family == "gamma":
                            center = p["shape"] / p["rate"]
                        elif family == "invgamma":
                            center = p["scale"] / (p["shape"] + 1)
                        elif family == "beta":
                            center = p["alpha"] / (p["alpha"] + p["beta"])
                        elif family == "exponential":
                            center = 1 / p["rate"]
                        elif family == "halfnormal":
                            center = p["sd"]
                        elif family == "halfcauchy":
                            center = p["scale"]
                        else:
                            center = (p["lower"] + p["upper"]) / 2
                        if family == "truncnormal":
                            if "upper" in p:
                                center = xp.clip(
                                    center,
                                    p["lower"] + 0.25 * (p["upper"] - p["lower"]),
                                    p["upper"] - 0.25 * (p["upper"] - p["lower"]),
                                )
                            else:
                                center = xp.maximum(center, p["lower"] + 0.25 * p["sd"])
                        if spec.initial is not None:
                            center = spec.initial
                        value = xp.broadcast_to(center, q.shape)
                        q = xp.log(value) if spec.positive else value
                    logp = conditional_logpdf(spec, value, parameters, xp)
                    total = total + xp.sum(
                        logp
                        + (q if spec.positive and spec.conditioned is None else 0.0),
                        axis=-1,
                    )
            else:
                assert effect.mu_prior is not None
                parent = (
                    resolve(
                        key,
                        (
                            "parent"
                            if level.parent_parameter in {None, effect.parameter}
                            else "population",
                            level.parent_parameter or effect.parameter,
                            None,
                        ),
                    )
                    if level.parent_parameter is not None or level.conditional_on_parent
                    else xp.asarray(populations[effect.parameter])[..., None]
                )
                spread = (
                    xp.sqrt(
                        resolve(key, ("population", level.variability_parameter, None))
                    )
                    if level.variability_parameter is not None
                    else xp.asarray(omega[key])[..., None]
                )
                value = (
                    xp.exp(xp.log(parent) + spread * q)
                    if effect.mu_prior.support == "positive"
                    else parent + spread * q
                )
                if density:
                    valid = (spread > 0) & xp.isfinite(spread)
                    if effect.mu_prior.support == "positive":
                        valid = valid & (parent > 0)
                    total = xp.where(xp.all(valid, axis=-1), total, -xp.inf)
            if density:
                total = xp.where(xp.all(xp.isfinite(value), axis=-1), total, -xp.inf)
            values[key] = value
        parameters_by_effect = {}
        for effect in self.effects:
            node = next(
                (
                    (effect.parameter, f)
                    for f in (finest, *self.ancestors[finest])
                    if (effect.parameter, f) in values
                ),
                None,
            )
            if node is None:
                parameters_by_effect[effect.parameter] = xp.broadcast_to(
                    xp.asarray(populations[effect.parameter])[..., None],
                    (
                        *xp.shape(populations[effect.parameter]),
                        self.factors[finest].num_groups,
                    ),
                )
            else:
                parameters_by_effect[effect.parameter] = values[node][
                    ..., self.indices[finest, node[1]]
                ]
        total = xp.where(expression_domains_valid, total, -xp.inf)
        return parameters_by_effect, total, values
