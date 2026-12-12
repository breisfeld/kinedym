"""Shared checked syntax for explicit independent Sobol scramble budgets."""

from math import isfinite

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.ir import NumberIR
from kinedym.parser import BlockNode, StatementNode
from kinedym.parser.analysis_declarations import SensitivityDesignSyntax
from kinedym.parser.expressions import parse_expression
from kinedym.sensitivity_options import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    validate_sobol_replication_budgets,
)


def read_sobol_replication(
    task: BlockNode, design: SensitivityDesignSyntax, diagnostics: list[Diagnostic]
) -> int | None:
    properties = {
        item.tokens[0].text: item
        for item in task.body
        if isinstance(item, StatementNode)
        and len(item.tokens) >= 3
        and item.tokens[1].text == "="
    }
    statement = design.settings.get("scrambles")
    if statement is None:
        return None
    try:
        budgets: dict[str, int] = {}
        for name, setting in (
            ("base_samples", design.settings.get("base_samples")),
            ("scrambles", statement),
        ):
            if setting is None:
                raise ValueError(
                    "replicated Sobol requires explicit base_samples and scrambles"
                )
            parsed = parse_expression(setting.tokens[2:])
            expression = parsed.value
            if (
                not parsed.ok
                or not isinstance(expression, NumberIR)
                or expression.unit is not None
                or not isfinite(expression.value)
                or not expression.value.is_integer()
            ):
                raise ValueError(
                    f"replicated Sobol {name} must be a unitless integer literal"
                )
            budgets[name] = int(expression.value)
        validate_sobol_replication_budgets(
            budgets["base_samples"], budgets["scrambles"]
        )
        bootstrap = properties.get("bootstrap_resamples")
        if bootstrap is not None:
            expression = parse_expression(bootstrap.tokens[2:]).value
            if (
                not isinstance(expression, NumberIR)
                or expression.unit is not None
                or expression.value != DEFAULT_BOOTSTRAP_RESAMPLES
            ):
                raise ValueError(
                    "bootstrap_resamples applies only to legacy bootstrap; "
                    "leave it at its default for replicated Sobol"
                )
        return budgets["scrambles"]
    except ValueError as error:
        diagnostics.append(
            Diagnostic(
                "CHECK017", DiagnosticSeverity.ERROR, str(error), span=statement.span
            )
        )
        return None
