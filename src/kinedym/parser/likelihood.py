"""Shared normalization for estimation likelihood declarations."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import replace

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.ir import (
    ErrorModelIR,
    ErrorModelKind,
    LikelihoodOverrideIR,
    NoiseModelIR,
    StringIR,
)
from kinedym.lexer import Token
from kinedym.parser.data_mapping import (
    BoundObservation,
    parse_data_source,
    parse_mapping_statement,
)
from kinedym.parser.error_model import parse_error_declaration
from kinedym.parser.expressions import parse_expression
from kinedym.parser.nodes import BlockNode, StatementNode
from kinedym.parser.noise import parse_noise_declaration
from kinedym.parser.statement_patterns import is_qualified_name, qualified_name
from kinedym.source import SourceSpan

type OutputSelector = tuple[str, str | None]
type UnboundObservation = tuple[str, str, SourceSpan]


def lower_output_likelihoods(
    task: BlockNode, diagnostics: list[Diagnostic]
) -> BlockNode:
    """Attach task-level output settings to the observation bindings that use them."""
    sections = [
        item
        for item in task.body
        if isinstance(item, BlockNode) and item.kind == "likelihood"
    ]
    if not sections:
        return task
    for duplicate in sections[1:]:
        _invalid_output_likelihood(
            diagnostics, "declare one task likelihood block", duplicate.span
        )
    section = sections[0]
    if len(section.header) != 1:
        _invalid_output_likelihood(
            diagnostics, "expected likelihood { ... }", section.span
        )
    overrides: dict[OutputSelector, BlockNode] = {}
    settings: set[str] = set()
    for item in section.body:
        if isinstance(item, StatementNode):
            name = item.tokens[0].text if item.tokens else ""
            if name not in {"error", "noise", "noise_proportional"}:
                _invalid_output_likelihood(
                    diagnostics,
                    "expected error, noise, or an output likelihood",
                    item.span,
                )
            elif name in settings:
                _invalid_output_likelihood(
                    diagnostics, f"likelihood may declare {name!r} only once", item.span
                )
            settings.add(name)
            continue
        selector = _output_selector(item.header) if item.kind == "output" else None
        if selector is None:
            _invalid_output_likelihood(
                diagnostics,
                "expected `output name { ... }` or "
                '`output name from "source.csv" { ... }`',
                item.span,
            )
        elif selector in overrides:
            _invalid_output_likelihood(
                diagnostics,
                f"duplicate likelihood for output {selector[0]!r}",
                item.span,
            )
        elif not item.body:
            _invalid_output_likelihood(
                diagnostics, "an output likelihood requires settings", item.span
            )
        elif selector[1] is not None and not _binds_binomial_trials(item):
            _invalid_output_likelihood(
                diagnostics,
                "a source-specific clause must declare binomial trial counts",
                item.span,
            )
        else:
            overrides[selector] = item
    if not overrides:
        return task

    data = next(
        (
            item
            for item in task.body
            if isinstance(item, BlockNode) and item.kind == "data"
        ),
        None,
    )
    used: set[OutputSelector] = set()
    unbound: list[UnboundObservation] = []
    bound_data = None
    if data is not None:
        bound_data = replace(
            data,
            body=tuple(
                _bind_source_likelihoods(source, overrides, used, unbound, diagnostics)
                if isinstance(source, BlockNode)
                else source
                for source in data.body
            ),
        )
    for selector, override in overrides.items():
        if selector in used:
            continue
        output, path = selector
        location = "" if path is None else f" in source {path!r}"
        _invalid_output_likelihood(
            diagnostics,
            f"likelihood output {output!r} is not observed{location}",
            override.span,
        )
    default_error = next(
        (
            error
            for statement in likelihood_statements(task)
            if (error := parse_error_declaration(statement)) is not None
        ),
        None,
    )
    inherited_binomial = (
        default_error is not None
        and default_error.name is not None
        and default_error.name.lower() == ErrorModelKind.BINOMIAL
        and default_error.trials_column is not None
    )
    if not inherited_binomial:
        scoped_outputs = {output for output, path in used if path is not None}
        for output, path, span in unbound:
            if output in scoped_outputs:
                _invalid_output_likelihood(
                    diagnostics,
                    f"missing binomial trial binding for output {output!r} in {path!r}",
                    span,
                )
    defaults = replace(
        section,
        body=tuple(item for item in section.body if isinstance(item, StatementNode)),
    )
    return replace(
        task,
        body=tuple(
            defaults
            if item is section
            else bound_data
            if item is data and bound_data is not None
            else item
            for item in task.body
        ),
    )


def _output_selector(header: tuple[Token, ...]) -> OutputSelector | None:
    name = header[1:]
    path = None
    if len(name) >= 3 and name[-2].text == "from":
        source = parse_expression(name[-1:]).value
        if not isinstance(source, StringIR) or not source.value:
            return None
        path = source.value
        name = name[:-2]
    if not is_qualified_name(name):
        return None
    return qualified_name(name), path


def _binds_binomial_trials(block: BlockNode) -> bool:
    if len(block.body) != 1 or not isinstance(block.body[0], StatementNode):
        return False
    error = parse_error_declaration(block.body[0])
    return (
        error is not None
        and error.name is not None
        and error.name.lower() == ErrorModelKind.BINOMIAL
        and error.trials_column is not None
    )


def _bind_source_likelihoods(
    source: BlockNode,
    overrides: dict[OutputSelector, BlockNode],
    used: set[OutputSelector],
    unbound: list[UnboundObservation],
    diagnostics: list[Diagnostic],
) -> BlockNode:
    declaration = parse_data_source(source)
    if declaration is None:
        return source
    return replace(
        source,
        body=tuple(
            _bind_observation_likelihood(
                item, declaration.path, overrides, used, unbound, diagnostics
            )
            if isinstance(item, StatementNode)
            and item.tokens
            and item.tokens[0].text == "observe"
            else item
            for item in source.body
        ),
    )


def _bind_observation_likelihood(
    mapping: StatementNode,
    path: str,
    overrides: dict[OutputSelector, BlockNode],
    used: set[OutputSelector],
    unbound: list[UnboundObservation],
    diagnostics: list[Diagnostic],
) -> BlockNode | StatementNode:
    observation = parse_mapping_statement(replace(mapping, tokens=mapping.tokens[1:]))
    if observation is None:
        return mapping
    generic = (observation.name, None)
    specific = (observation.name, path)
    selected = specific if specific in overrides else generic
    override = overrides.get(selected)
    if override is None:
        unbound.append((observation.name, path, mapping.span))
        return mapping
    used.add(selected)
    if specific in overrides and generic in overrides:
        used.add(generic)
        _invalid_output_likelihood(
            diagnostics,
            f"likelihood for output {observation.name!r} overlaps in source {path!r}",
            override.span,
        )
        return mapping
    likelihood = replace(
        override, header=(replace(override.header[0], text="likelihood"),)
    )
    return BoundObservation(mapping.tokens, (likelihood,), mapping.span)


def _invalid_output_likelihood(
    diagnostics: list[Diagnostic], message: str, span: SourceSpan
) -> None:
    diagnostics.append(Diagnostic("CHECK060", DiagnosticSeverity.ERROR, message, span))


def likelihood_statements(block: BlockNode) -> tuple[StatementNode, ...]:
    """Read the default settings from the task's likelihood block."""
    for item in block.body:
        if isinstance(item, BlockNode) and item.kind == "likelihood":
            return tuple(row for row in item.body if isinstance(row, StatementNode))
    return ()


def parse_likelihood_override(block: BlockNode) -> LikelihoodOverrideIR:
    """Parse a nested ``likelihood`` block into a partial override."""
    error_model = None
    noise = None
    noise_proportional = None
    for statement in block.body:
        if not isinstance(statement, StatementNode):
            continue
        error = parse_error_declaration(statement)
        if error is not None and error.name is not None:
            with suppress(ValueError):
                error_model = ErrorModelIR(
                    ErrorModelKind(error.name.lower()),
                    error.trials_column,
                    error.span,
                )
            continue
        declaration = parse_noise_declaration(statement)
        if declaration is not None:
            noise = NoiseModelIR(
                distribution=(
                    declaration.distribution.name
                    if declaration.distribution is not None
                    else None
                ),
                arguments=(
                    declaration.distribution.arguments
                    if declaration.distribution is not None
                    else ()
                ),
                named_arguments=(
                    declaration.distribution.named_arguments
                    if declaration.distribution is not None
                    else {}
                ),
                value=declaration.value,
                span=declaration.span,
            )
            continue
        proportional = parse_noise_declaration(statement, keyword="noise_proportional")
        if proportional is not None:
            noise_proportional = NoiseModelIR(
                distribution=(
                    proportional.distribution.name
                    if proportional.distribution is not None
                    else None
                ),
                arguments=(
                    proportional.distribution.arguments
                    if proportional.distribution is not None
                    else ()
                ),
                named_arguments=(
                    proportional.distribution.named_arguments
                    if proportional.distribution is not None
                    else {}
                ),
                value=proportional.value,
                span=proportional.span,
            )
    return LikelihoodOverrideIR(
        error_model=error_model,
        noise=noise,
        noise_proportional=noise_proportional,
    )
