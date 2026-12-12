"""Read sensitivity designs and normalize estimation declarations."""

from __future__ import annotations

from dataclasses import dataclass, replace

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.dsl_syntax import SENSITIVITY_DESIGN_OPTIONS
from kinedym.ir import SensitivityMethod
from kinedym.parser.data_mapping import parse_data_source
from kinedym.parser.likelihood import lower_output_likelihoods
from kinedym.parser.nodes import BlockNode, DocumentNode, StatementNode
from kinedym.parser.statement_patterns import parse_named_assignment
from kinedym.source import SourceSpan


def lower_estimation_declarations(
    document: DocumentNode, diagnostics: list[Diagnostic]
) -> DocumentNode:
    return replace(
        document,
        body=tuple(
            _lower_estimation(item, diagnostics)
            if isinstance(item, BlockNode) and item.kind == "estimation"
            else item
            for item in document.body
        ),
    )


def _lower_estimation(task: BlockNode, diagnostics: list[Diagnostic]) -> BlockNode:
    controls: set[str] = set()
    retained: list[BlockNode | StatementNode] = []
    for item in task.body:
        if isinstance(item, BlockNode) and item.kind == "data":
            _check_data_sources(item, diagnostics)
            retained.append(item)
        elif (
            isinstance(item, StatementNode)
            and item.tokens
            and item.tokens[0].text in {"error", "noise", "noise_proportional"}
        ):
            _error(
                diagnostics,
                "CHECK060",
                "declare estimation error and noise in the likelihood block",
                item.span,
            )
        elif isinstance(item, BlockNode) and item.kind == "observations":
            _error(
                diagnostics,
                "CHECK045",
                "declare observations with observe inside a data source",
                item.span,
            )
        elif isinstance(item, BlockNode) and item.kind in {"execution", "integration"}:
            _error(
                diagnostics,
                "CHECK086",
                "declare sampler and integration as task-level assignments",
                item.span,
            )
        elif (
            isinstance(item, StatementNode)
            and item.tokens
            and item.tokens[0].text in {"sampler", "integration"}
        ):
            name = item.tokens[0].text
            if name in controls:
                _error(
                    diagnostics,
                    "CHECK086",
                    f"estimation must declare {name} only once",
                    item.span,
                )
            elif (assignment := parse_named_assignment(item)) is None or assignment[
                0
            ] != name:
                _error(
                    diagnostics,
                    "CHECK086",
                    f"expected {name} = backend(...)",
                    item.span,
                )
            else:
                retained.append(item)
            controls.add(name)
        else:
            retained.append(item)
    return lower_output_likelihoods(replace(task, body=tuple(retained)), diagnostics)


@dataclass(frozen=True, slots=True)
class SensitivityDesignSyntax:
    method: SensitivityMethod
    settings: dict[str, StatementNode]

    @property
    def sample_count_key(self) -> str:
        return (
            "base_samples" if self.method is SensitivityMethod.SOBOL else "trajectories"
        )


def read_sensitivity_design(
    task: BlockNode, diagnostics: list[Diagnostic]
) -> SensitivityDesignSyntax | None:
    blocks = [
        item
        for item in task.body
        if isinstance(item, BlockNode) and item.kind == "design"
    ]
    if not blocks:
        _error(
            diagnostics,
            "CHECK056",
            "sensitivity requires a design sobol or design morris block",
            task.span,
        )
        return None
    design = blocks[0]
    for duplicate in blocks[1:]:
        _error(
            diagnostics, "CHECK056", "declare one sensitivity design", duplicate.span
        )
    method = design.name
    if (
        len(design.header) != 2
        or method is None
        or method not in SENSITIVITY_DESIGN_OPTIONS
    ):
        _error(
            diagnostics,
            "CHECK056",
            "expected design sobol or design morris",
            design.span,
        )
        return None

    settings: dict[str, StatementNode] = {}
    for child in design.body:
        if (
            not isinstance(child, StatementNode)
            or (assignment := parse_named_assignment(child)) is None
        ):
            _error(
                diagnostics,
                "CHECK056",
                "expected a design option assignment",
                child.span,
            )
            continue
        key = assignment[0]
        if key not in SENSITIVITY_DESIGN_OPTIONS[method]:
            _error(
                diagnostics,
                "CHECK056",
                f"invalid option {key!r} for the {method} design",
                child.span,
            )
        elif key in settings:
            _error(
                diagnostics, "CHECK056", f"duplicate design option {key!r}", child.span
            )
        else:
            settings[key] = child

    result = SensitivityDesignSyntax(SensitivityMethod(method), settings)
    if result.sample_count_key not in settings:
        _error(
            diagnostics,
            "CHECK056",
            f"{method} design requires {result.sample_count_key}",
            design.span,
        )
    return result


def _check_data_sources(block: BlockNode, diagnostics: list[Diagnostic]) -> None:
    if len(block.header) != 1 or not block.body:
        _error(
            diagnostics,
            "CHECK045",
            'data requires at least one source "path" { ... }',
            block.span,
        )
    for item in block.body:
        if isinstance(item, BlockNode):
            parse_data_source(item, diagnostics=diagnostics)
        else:
            _error(
                diagnostics,
                "CHECK045",
                'expected source "path" { ... } in data',
                item.span,
            )


def _error(
    diagnostics: list[Diagnostic], code: str, message: str, span: SourceSpan
) -> None:
    diagnostics.append(Diagnostic(code, DiagnosticSeverity.ERROR, message, span))
