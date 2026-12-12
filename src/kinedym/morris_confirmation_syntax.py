"""Shared checked syntax for paired independent Morris confirmation budgets."""

from decimal import Decimal
from math import isfinite

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.dsl_syntax import MORRIS_CONFIRMATION_KEYWORDS
from kinedym.ir import NumberIR, SensitivityMethod
from kinedym.parser import BlockNode, StatementNode
from kinedym.parser.expressions import parse_expression
from kinedym.sensitivity_options import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    MorrisPopulationConfirmationRequest,
)


def read_morris_confirmation(
    task: BlockNode,
    diagnostics: list[Diagnostic],
    *,
    method: SensitivityMethod | None = None,
) -> MorrisPopulationConfirmationRequest | None:
    statements = tuple(
        item
        for item in task.body
        if isinstance(item, StatementNode)
        and len(item.tokens) >= 3
        and item.tokens[1].text == "="
    )
    properties = {item.tokens[0].text: item for item in statements}
    selected = MORRIS_CONFIRMATION_KEYWORDS & properties.keys()
    if not selected:
        return None
    statement = next(item for item in statements if item.tokens[0].text in selected)
    try:
        if task.kind != "sensitivity":
            raise ValueError("Morris confirmation settings require a sensitivity task")
        if selected != MORRIS_CONFIRMATION_KEYWORDS:
            raise ValueError(
                "Morris confirmation requires both confirmation_trajectories "
                "and confirmation_batches"
            )
        if any(
            sum(item.tokens[0].text == name for item in statements) != 1
            for name in selected
        ):
            raise ValueError("duplicate Morris confirmation setting")
        if method is not SensitivityMethod.MORRIS:
            raise ValueError("confirmation budgets require design morris")
        if "workers" in properties:
            raise ValueError("Morris confirmation cannot use Sobol controls")
        budgets = []
        for name in ("confirmation_trajectories", "confirmation_batches"):
            parsed = parse_expression(properties[name].tokens[2:])
            value = parsed.value
            if (
                not parsed.ok
                or not isinstance(value, NumberIR)
                or value.unit is not None
                or not isfinite(value.value)
                or not value.value.is_integer()
                or len(properties[name].tokens[2:]) != 1
                or Decimal(properties[name].tokens[2].text) != int(value.value)
            ):
                raise ValueError(
                    f"Morris {name} must be an exact unitless integer literal"
                )
            budgets.append(int(value.value))
        bootstrap = properties.get("bootstrap_resamples")
        if bootstrap is not None:
            value = parse_expression(bootstrap.tokens[2:]).value
            if (
                not isinstance(value, NumberIR)
                or value.unit is not None
                or value.value != DEFAULT_BOOTSTRAP_RESAMPLES
            ):
                raise ValueError(
                    "bootstrap_resamples applies only to legacy uncertainty; "
                    "leave it at its default for Morris confirmation"
                )
        return MorrisPopulationConfirmationRequest(budgets[0], budgets[1])
    except ValueError as error:
        diagnostics.append(
            Diagnostic(
                "CHECK017", DiagnosticSeverity.ERROR, str(error), span=statement.span
            )
        )
        return None
