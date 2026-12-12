"""Versioned, machine-readable solver and sampler capability contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

SCIPY_METHODS = frozenset({"LSODA", "RK45", "RK23", "DOP853", "Radau", "BDF"})
VECTORIZED_METHODS = frozenset({"BDF", "Radau"})

CAPABILITY_SCHEMA = "kinedym.capabilities/v3"


class ExecutionSurface(StrEnum):
    SCIPY_DIRECT = "scipy-direct"
    SCIPY_GENERATED = "scipy-generated"
    SCIPY_TRACKED = "scipy-tracked"
    NATIVE_VALUE = "native-value"
    NATIVE_GRADIENT = "native-gradient"
    SAMPLER = "sampler"


@dataclass(frozen=True, slots=True)
class FeatureSupport:
    supported: bool
    reason: str | None = None
    conditions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.supported and not self.reason:
            raise ValueError("unsupported capability requires a reason")

    def to_json(self) -> dict[str, object]:
        return {
            "supported": self.supported,
            "reason": self.reason,
            "conditions": list(self.conditions),
        }


@dataclass(frozen=True, slots=True)
class BackendContract:
    name: str
    family: str
    methods: tuple[str, ...]
    features: dict[str, FeatureSupport] = field(default_factory=dict)

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "family": self.family,
            "methods": list(self.methods),
            "features": {
                name: support.to_json() for name, support in self.features.items()
            },
        }


@dataclass(frozen=True, slots=True)
class ExecutionContract:
    """Method availability on one surface; model conditions still require validation."""

    surface: ExecutionSurface
    backend: str
    method: str
    family: Literal["solver", "sampler"]
    features: tuple[tuple[str, FeatureSupport], ...]

    def support(self, feature: str) -> FeatureSupport:
        for name, support in self.features:
            if name == feature:
                return support
        raise ValueError(f"unknown {self.surface.value} capability {feature!r}")

    def require(self, feature: str) -> None:
        support = self.support(feature)
        if not support.supported:
            raise ValueError(
                f"{self.surface.value} ({self.method}) does not support "
                f"{feature}: {support.reason}"
            )

    def feature_guidance(self, feature: str) -> str:
        support = self.support(feature)
        return support.reason or ". ".join(support.conditions)

    def to_json(self) -> dict[str, object]:
        return {
            "surface": self.surface.value,
            "backend": self.backend,
            "method": self.method,
            "family": self.family,
            "features": {name: support.to_json() for name, support in self.features},
        }


def execution_contracts() -> tuple[ExecutionContract, ...]:
    """Describe route restrictions; model conditions still require validation."""
    from kinedym.backends.scipy_controls import (
        MIN_STEP_UNAVAILABLE,
        scipy_lsoda_min_step_available,
    )

    yes = FeatureSupport(True)
    absent = FeatureSupport(False, "not exposed by this execution surface")
    minimum = (
        FeatureSupport(
            True, conditions=("continuous adaptive LSODA with a verified runtime",)
        )
        if scipy_lsoda_min_step_available()
        else FeatureSupport(False, MIN_STEP_UNAVAILABLE)
    )
    dense_support = {
        ExecutionSurface.SCIPY_DIRECT: FeatureSupport(
            True,
            conditions=(
                "explicit bounded DenseOutputOptions capture",
                "adaptive deterministic states",
                "solve_model supports scheduled events and forcing",
                "solve_model supports root events with finite max_step",
                "prepared RHS capture requires a smooth model",
                "no stochastic outputs; in-memory only",
            ),
        ),
        ExecutionSurface.SCIPY_GENERATED: FeatureSupport(
            True,
            conditions=(
                "generated solve requires a positive dense_max_steps budget",
                "adaptive deterministic states, scheduled events and forcing",
                "root events require finite max_step",
                "no stochastic outputs; in-memory only",
            ),
        ),
        ExecutionSurface.NATIVE_VALUE: FeatureSupport(
            True,
            conditions=(
                "NativeOdeModel.solve with explicit bounded DenseOutputOptions",
                "supported compiled deterministic states and value-only LSODA",
                "scheduled events and forcing; root events require finite max_step",
                "tracked scenarios can publish portable state coefficients",
            ),
        ),
        ExecutionSurface.SCIPY_TRACKED: FeatureSupport(
            True,
            conditions=(
                "tracked scenario with an explicit positive dense step budget",
                "adaptive deterministic states, scheduled events and forcing",
                "root events require finite max_step",
                "verified Run publishes portable state coefficients",
            ),
        ),
    }
    contracts: list[ExecutionContract] = []
    for surface in (
        ExecutionSurface.SCIPY_DIRECT,
        ExecutionSurface.SCIPY_GENERATED,
        ExecutionSurface.SCIPY_TRACKED,
    ):
        for method in sorted(SCIPY_METHODS):
            tracked = surface is ExecutionSurface.SCIPY_TRACKED
            features = {
                "vector_atol": yes,
                "named_atol": yes,
                "jacobian_callback": yes
                if not tracked and method in {"LSODA", "Radau", "BDF"}
                else FeatureSupport(
                    False,
                    "callbacks require a direct/generated LSODA, Radau or BDF solve; "
                    "tracked Runs require portable settings",
                ),
                "jac_sparsity": yes
                if not tracked and method in {"Radau", "BDF"}
                else FeatureSupport(
                    False,
                    "use a direct/generated Radau or BDF solve; "
                    "tracked sparsity settings are not implemented",
                ),
                "lsoda_bands": yes
                if method == "LSODA"
                else FeatureSupport(False, "band hints require LSODA"),
                "min_step": minimum
                if method == "LSODA"
                else FeatureSupport(False, "positive min_step requires LSODA"),
                "vectorized_rhs": FeatureSupport(
                    True,
                    conditions=(
                        "smooth deterministic ODE with elementwise RHS",
                        "explicit opt-in",
                    ),
                )
                if method in VECTORIZED_METHODS
                else FeatureSupport(False, "vectorized RHS requires Radau or BDF"),
                "reusable_dense_output": dense_support.get(surface, absent),
                "root_events": FeatureSupport(
                    True, conditions=("adaptive integration and finite max_step",)
                ),
            }
            contracts.append(
                ExecutionContract(
                    surface,
                    "scipy-generated"
                    if surface is ExecutionSurface.SCIPY_GENERATED
                    else "scipy",
                    method,
                    "solver",
                    tuple(features.items()),
                )
            )
    for surface in (ExecutionSurface.NATIVE_VALUE, ExecutionSurface.NATIVE_GRADIENT):
        state_atol = FeatureSupport(
            True,
            conditions=(
                "NativeOdeModel API; values in native state units",
                "native value/gradient Python inference APIs accept maps",
                "tracked DSL/Workbench accepts native numbers or quantity literals",
            ),
        )
        tangent_atol = (
            FeatureSupport(
                True,
                conditions=(
                    "NativeOdeModel, gradient targets or NativeNutsSolverOptions",
                    "tracked DSL/Workbench accepts native numbers or quantity literals",
                    "partial dy/dp in native physical parameter coordinates",
                    "flat parameter-major vector or complete (state, parameter) map",
                ),
            )
            if surface is ExecutionSurface.NATIVE_GRADIENT
            else FeatureSupport(
                False, "sensitivity tolerance arrays require forward sensitivities"
            )
        )
        features = {
            "vector_atol": state_atol,
            "named_atol": state_atol,
            "quantity_atol": FeatureSupport(
                True,
                conditions=(
                    "Python ToleranceQuantity or tracked DSL quantity literal",
                    "compatible recorded native units; affine error differences",
                ),
            ),
            "sensitivity_vector_atol": tangent_atol,
            "sensitivity_named_atol": tangent_atol,
            "sensitivity_quantity_atol": FeatureSupport(
                tangent_atol.supported,
                reason=tangent_atol.reason,
                conditions=(
                    "compatible recorded state and physical parameter units",
                    "difference state unit / difference parameter unit",
                )
                if tangent_atol.supported
                else (),
            ),
            "jacobian_callback": FeatureSupport(
                False,
                "native Jacobians are generated; Python callbacks are unsupported",
            ),
            "jac_sparsity": FeatureSupport(
                False, "native LSODA has no sparse factorization; use SciPy Radau/BDF"
            ),
            "lsoda_bands": FeatureSupport(
                False, "the vendored native banded iteration is not implemented"
            ),
            "min_step": absent,
            "vectorized_rhs": absent,
            "reusable_dense_output": dense_support.get(surface, absent),
            "output_interpolation": yes
            if surface is ExecutionSurface.NATIVE_VALUE
            else FeatureSupport(False, "native sensitivities require hard stops"),
            "root_events": FeatureSupport(
                True,
                conditions=(
                    "supported compiled model and finite max_step",
                    "gradient targets exclude unsupported coincident/grazing events",
                ),
            ),
        }
        contracts.append(
            ExecutionContract(
                surface, "native-lsoda", "LSODA", "solver", tuple(features.items())
            )
        )
    for method in ("nuts", "hmc", "random_hmc", "random_walk", "demetropolisz"):
        contracts.append(
            ExecutionContract(
                ExecutionSurface.SAMPLER,
                "kinedym",
                method,
                "sampler",
                (
                    (
                        "parallel_chains",
                        FeatureSupport(
                            True,
                            conditions=(
                                "independent adaptation; workers <= chains",
                                "workers=1 remains the default",
                                "initial Linux functional qualification",
                            ),
                        )
                        if method in {"hmc", "random_hmc"}
                        else yes,
                    ),
                    (
                        "joint_adaptation",
                        yes
                        if method == "nuts"
                        else FeatureSupport(
                            False, "joint adaptation is implemented only for NUTS"
                        ),
                    ),
                ),
            )
        )
    return tuple(contracts)


def execution_contract(surface: ExecutionSurface, method: str) -> ExecutionContract:
    """Resolve a route without treating spelling errors as unsupported features."""
    for contract in execution_contracts():
        if contract.surface is surface and contract.method == method:
            return contract
    raise ValueError(f"unknown execution route: {surface.value} ({method})")


def capability_contracts(*, inspect_runtime: bool = False) -> dict[str, object]:
    """Describe supported surfaces separately from optional-package presence."""
    yes = FeatureSupport(True)

    def no(reason: str) -> FeatureSupport:
        return FeatureSupport(False, reason)

    solvers = (
        BackendContract(
            "native-lsoda",
            "solver",
            ("LSODA",),
            {
                "scheduled_events": FeatureSupport(
                    True, conditions=("supported compiled model slice",)
                ),
                "root_events": FeatureSupport(
                    True,
                    conditions=(
                        "supported compiled model slice",
                        "finite max_step selected for guard variation",
                    ),
                ),
                "mixed_timed_root_events": FeatureSupport(
                    True,
                    conditions=(
                        "supported compiled model slice and finite max_step",
                        "coincident events have no native sensitivity",
                    ),
                ),
                "sensitivities": FeatureSupport(
                    True, conditions=("forward mode and selected parameters",)
                ),
                "cli_executable": FeatureSupport(
                    True,
                    conditions=(
                        "supported continuous model and available native compiler",
                        "named forward task or supported estimation task",
                        "finite max_step for root-event models",
                    ),
                ),
                "vector_atol": FeatureSupport(
                    True,
                    conditions=(
                        "native value/gradient Python APIs and inference options",
                        "tracked DSL/Workbench uses model-source integration settings",
                    ),
                ),
                "jacobian": FeatureSupport(
                    True,
                    conditions=("analytic or finite-difference state Jacobian",),
                ),
                "jac_sparsity": no("native solver has no sparsity option"),
                "lsoda_bands": no("native solver has no banded Jacobian option"),
                "step_control": FeatureSupport(
                    True,
                    conditions=(
                        "tolerances, maximum step size, and internal step count",
                    ),
                ),
                "structured_failure": yes,
            },
        ),
        BackendContract(
            "scipy",
            "solver",
            ("LSODA", "RK23", "RK45", "DOP853", "Radau", "BDF"),
            {
                "scheduled_events": yes,
                "root_events": yes,
                "mixed_timed_root_events": FeatureSupport(
                    True,
                    conditions=("finite max_step selected for guard variation",),
                ),
                "vector_atol": yes,
                "jacobian": FeatureSupport(
                    True, conditions=("LSODA, Radau, and BDF methods only",)
                ),
                "jac_sparsity": FeatureSupport(
                    True, conditions=("Radau and BDF methods only",)
                ),
                "lsoda_bands": FeatureSupport(True, conditions=("LSODA only",)),
                "step_control": yes,
                "structured_failure": yes,
            },
        ),
        BackendContract(
            "scipy-generated",
            "solver",
            ("LSODA", "RK23", "RK45", "DOP853", "Radau", "BDF"),
            {
                "scheduled_events": yes,
                "root_events": FeatureSupport(
                    True,
                    conditions=("finite max_step selected for guard variation",),
                ),
                "mixed_timed_root_events": FeatureSupport(
                    True,
                    conditions=(
                        "finite max_step selected for guard variation",
                        "adaptive SciPy integration",
                    ),
                ),
                "vector_atol": yes,
                "jacobian": FeatureSupport(
                    True, conditions=("LSODA, Radau, and BDF methods only",)
                ),
                "jac_sparsity": FeatureSupport(
                    True, conditions=("Radau and BDF methods only",)
                ),
                "lsoda_bands": FeatureSupport(True, conditions=("LSODA only",)),
                "step_control": yes,
                "structured_failure": FeatureSupport(
                    True, conditions=("adaptive solves",)
                ),
            },
        ),
    )
    samplers = (
        BackendContract(
            "kinedym-demetropolisz",
            "sampler",
            ("demetropolisz",),
            {
                "dsl_executable": yes,
                "custom_initialization": yes,
                "resume": FeatureSupport(
                    True,
                    conditions=(
                        "DSL task with one or more workers, trusted checkpoint",
                        "adaptive interval equals draw round size",
                        "pointwise log likelihood available by opt-in replay",
                    ),
                ),
                "low_level_checkpoint": FeatureSupport(
                    True, conditions=("trusted file and matching target identity",)
                ),
                "per_draw_diagnostics": yes,
                "convergence_diagnostics": yes,
            },
        ),
        BackendContract(
            "kinedym-random-walk",
            "sampler",
            ("random_walk",),
            {
                "dsl_executable": yes,
                "custom_initialization": yes,
                "resume": FeatureSupport(
                    True,
                    conditions=(
                        "DSL task with one or more workers, trusted checkpoint",
                        "adaptive interval equals draw round size",
                        "pointwise log likelihood available by opt-in replay",
                    ),
                ),
                "low_level_checkpoint": FeatureSupport(
                    True, conditions=("trusted file and matching target identity",)
                ),
                "per_draw_diagnostics": no("block and proposal aggregates only"),
                "convergence_diagnostics": yes,
            },
        ),
        BackendContract(
            "kinedym-mici",
            "sampler",
            ("nuts", "hmc", "random_hmc"),
            {
                "dsl_executable": FeatureSupport(
                    True,
                    conditions=("bounded native gradient target and optional Mici",),
                ),
                "custom_initialization": FeatureSupport(
                    True,
                    conditions=(
                        "PreparedEstimationTask.run(initial_positions=...) Python API",
                        "one finite native-coordinate vector per chain",
                    ),
                ),
                "resume": FeatureSupport(
                    True,
                    conditions=(
                        "independent or joint-adaptation NUTS, HMC, or random HMC",
                        "NUTS auto_mass pilot selection is saved",
                        "NUTS, HMC and random HMC with one or more workers",
                        "HMC worker count may change on resume; "
                        "kernel/chain identity is fixed",
                        "trusted DSL task checkpoint",
                        "adaptive interval equals draw round size",
                        "pointwise log likelihood available by opt-in replay",
                    ),
                ),
                "low_level_checkpoint": FeatureSupport(
                    True,
                    conditions=(
                        "independent or joint-adaptation NUTS, HMC, "
                        "or random HMC chains",
                        "trusted file and matching target identity",
                    ),
                ),
                "per_draw_diagnostics": yes,
                "convergence_diagnostics": yes,
            },
        ),
    )
    return {
        "schema": CAPABILITY_SCHEMA,
        "solvers": [contract.to_json() for contract in solvers],
        "samplers": [contract.to_json() for contract in samplers],
        "execution": [contract.to_json() for contract in execution_contracts()],
        **({"runtime": _runtime_capabilities()} if inspect_runtime else {}),
    }


def _runtime_capabilities() -> dict[str, object]:
    from importlib.util import find_spec

    from kinedym.backends.native_compiler import (
        NativeCompilerError,
        resolve_native_compiler,
    )

    native: dict[str, object]
    try:
        compiler = resolve_native_compiler()
    except NativeCompilerError as error:
        native = {"available": False, "reason": str(error)}
    else:
        native = {
            "available": True,
            "compiler": compiler.choice,
            "version": compiler.version,
            "target": compiler.target,
        }
    return {
        "native_compiler": native,
        "packages": {
            "mici": find_spec("mici") is not None,
            "SALib": find_spec("SALib") is not None,
        },
    }
