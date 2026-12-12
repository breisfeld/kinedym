"""Bind immutable inference options to the actual physical and tangent layout."""

from dataclasses import dataclass

from kinedym.backends.native_ode import NativeValueSolverOptions
from kinedym.backends.numeric_plan import build_numeric_plan
from kinedym.ir import ModelIR
from kinedym.native_nuts import NativeNutsSolverOptions
from kinedym.presentation import format_number, quantity_label
from kinedym.solver_tolerances import (
    ResolvedAbsoluteTolerance,
    ResolvedSensitivityTolerance,
    ToleranceQuantity,
    resolve_absolute_tolerance,
    resolve_sensitivity_tolerance,
)
from kinedym.units import display_unit_text


@dataclass(frozen=True, slots=True)
class NativeInferenceNumerics:
    options: NativeValueSolverOptions | NativeNutsSolverOptions
    state: ResolvedAbsoluteTolerance
    sensitivity: ResolvedSensitivityTolerance | None

    def effective_options(self) -> dict[str, object]:
        result: dict[str, object] = {
            "rtol": self.options.rtol,
            "atol": list(self.state.values),
            "max_step": self.options.max_step,
            "absolute_tolerance": self.state.effective_json(),
        }
        if isinstance(self.options, NativeNutsSolverOptions):
            if self.sensitivity is None:
                raise ValueError("native gradient tolerance coordinates are unresolved")
            result.update(
                sensitivity_rtol=self.options.sensitivity_rtol,
                sensitivity_atol=list(self.sensitivity.values),
                sensitivity_linear_solver=self.options.sensitivity_linear_solver,
                sensitivity_absolute_tolerance=self.sensitivity.effective_json(),
            )
        return result

    def to_json(self) -> dict[str, object]:
        return {
            "schema": (
                "kinedym.native-inference-numerics/v2"
                if self.state.has_quantities
                or (self.sensitivity is not None and self.sensitivity.has_quantities)
                else "kinedym.native-inference-numerics/v1"
            ),
            "state": self.state.to_json(),
            "sensitivity": (
                self.sensitivity.to_json() if self.sensitivity is not None else None
            ),
            "effective_solver_options": self.effective_options(),
        }

    def summary_lines(self) -> tuple[str, ...]:
        """Human-readable effective values for the Workbench's source-owned settings."""
        lines = [
            f"Relative tolerance: {format_number(self.options.rtol)}",
            "Absolute state tolerances:",
        ]
        for name, unit, value, requested in zip(
            self.state.state_names,
            self.state.state_units,
            self.state.values,
            self.state.requested_values or self.state.values,
            strict=True,
        ):
            label = quantity_label(format_number(value), unit or "unit not recorded")
            lines.append(f"  {name}: {label}")
            if isinstance(requested, ToleranceQuantity):
                authored = quantity_label(
                    format_number(requested.value), requested.unit
                )
                lines.append(f"    Authored: {authored}")
        if self.sensitivity is not None:
            lines.append("Forward sensitivity tolerances (state / parameter units):")
            state_units = dict(
                zip(self.state.state_names, self.state.state_units, strict=True)
            )
            parameter_units = dict(
                zip(
                    self.sensitivity.parameter_ids,
                    self.sensitivity.parameter_units,
                    strict=True,
                )
            )
            for (state, parameter), value, requested in zip(
                self.sensitivity.coordinates,
                self.sensitivity.values,
                self.sensitivity.requested_values or self.sensitivity.values,
                strict=True,
            ):
                numerator = display_unit_text(state_units[state] or "unit not recorded")
                denominator = display_unit_text(
                    parameter_units[parameter] or "unit not recorded"
                )
                lines.append(
                    f"  {state} / {parameter}: {format_number(value)} "
                    f"[({numerator}) / ({denominator})]"
                )
                if isinstance(requested, ToleranceQuantity):
                    authored = quantity_label(
                        format_number(requested.value), requested.unit
                    )
                    lines.append(f"    Authored: {authored}")
        return tuple(lines)


def resolve_native_inference_numerics(
    model: ModelIR,
    fitted_parameters: tuple[str, ...],
    options: NativeValueSolverOptions | NativeNutsSolverOptions,
) -> NativeInferenceNumerics:
    """Resolve before a task can start workers, compile native code or checkpoint."""
    plan = build_numeric_plan(model, allow_scheduled_jumps=True, allow_root_events=True)
    state_units = {state.name: state.unit for state in model.states}
    state = resolve_absolute_tolerance(
        options.atol,
        plan.state_names,
        state_units=tuple(state_units[name] for name in plan.state_names),
    )
    sensitivity: ResolvedSensitivityTolerance | None = None
    if isinstance(options, NativeNutsSolverOptions):
        # Use the same column discovery as the target, including algebraic
        # parameters through which fitted physical parameters reach the RHS.
        from kinedym.backends.native_gradient_target import _algebraic_parameter_columns

        parameter_ids, _ = _algebraic_parameter_columns(model, plan, fitted_parameters)
        if not parameter_ids:
            raise ValueError("native gradient sensitivity selection must not be empty")
        unknown = set(parameter_ids) - set(plan.parameter_names)
        if unknown:
            raise ValueError(f"unknown sensitivity parameters: {sorted(unknown)!r}")
        if options.sensitivity_atol is None:
            raise ValueError("native gradient sensitivity tolerances are unresolved")
        parameter_units = {
            parameter.name: parameter.unit for parameter in model.parameters
        }
        sensitivity = resolve_sensitivity_tolerance(
            options.sensitivity_atol,
            plan.state_names,
            parameter_ids,
            state_units=state.state_units,
            parameter_units=tuple(parameter_units[name] for name in parameter_ids),
        )
    return NativeInferenceNumerics(options, state, sensitivity)
