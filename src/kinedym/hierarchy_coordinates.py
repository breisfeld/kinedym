"""Resolve ``coordinates { }`` entries to per-level sampling coordinates.

Non-centered coordinates sample a standardized offset ``z`` and set the
group's coordinate to ``location + scale * z``. This is an exact affine
reparameterization only for location-scale families: ``normal`` and
``student_t`` on the value scale and ``lognormal`` on the log scale. It never
changes the statistical model, only the geometry the sampler sees.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from kinedym.ir import FunctionCallIR, HierarchicalSpecIR, HierarchyCoordinateIR
from kinedym.parser.nodes import BlockNode, StatementNode

NONCENTERED_FAMILIES = frozenset({"normal", "lognormal", "student_t"})

Node = tuple[str, str]


@dataclass(frozen=True, slots=True)
class CoordinateProblem:
    """One invalid entry, reported at that entry's source span."""

    entry: HierarchyCoordinateIR
    message: str


def noncentered_unsupported_reason(
    distribution: str, *, explicit: bool, conditioned: bool
) -> str | None:
    """Why a hierarchy level cannot use non-centered coordinates, if it cannot."""
    family = distribution.lower()
    if not explicit:
        return "it is not an explicit `level ~ distribution(...)` row"
    if conditioned:
        return "a conditioned level has no sampling coordinate"
    if family not in NONCENTERED_FAMILIES:
        return (
            f"`{family}` has no affine standardization; "
            "use normal, lognormal or student_t"
        )
    return None


def hierarchy_levels(spec: HierarchicalSpecIR) -> dict[Node, str | None]:
    """Each declared (parameter, level) and why it cannot be non-centered."""
    return {
        (parameter.parameter, level.level): noncentered_unsupported_reason(
            level.distribution,
            explicit=level.conditional,
            conditioned="conditioned" in level.named_arguments,
        )
        for parameter in spec.parameters
        for level in parameter.levels
    }


def hierarchy_block_levels(block: BlockNode) -> dict[Node, str | None]:
    """Source-level form of `hierarchy_levels` for the checker.

    Every ``level ~ family(...)`` row in a parameter block is an explicit
    conditional; rows that do not parse are left to their own diagnostics.
    """
    from kinedym.lexer import TokenKind
    from kinedym.parser.expressions import parse_expression

    levels: dict[Node, str | None] = {}
    for item in block.body:
        if not isinstance(item, BlockNode):
            continue
        header = tuple(token for token in item.header if token.text.strip())
        if not header:
            continue
        for row in item.body:
            if not isinstance(row, StatementNode):
                continue
            tokens = tuple(token for token in row.tokens if token.text.strip())
            if len(tokens) < 3 or tokens[1].kind is not TokenKind.TILDE:
                continue
            call = parse_expression(tokens[2:]).value
            if isinstance(call, FunctionCallIR):
                levels[header[0].text, tokens[0].text] = noncentered_unsupported_reason(
                    call.name,
                    explicit=True,
                    conditioned="conditioned" in call.named_arguments,
                )
    return levels


def _specificity(entry: HierarchyCoordinateIR) -> int:
    return (entry.parameter is not None) + (entry.level is not None)


def _matches(entry: HierarchyCoordinateIR, node: Node) -> bool:
    return entry.parameter in {None, node[0]} and entry.level in {None, node[1]}


def resolve_hierarchy_coordinates(
    entries: Sequence[HierarchyCoordinateIR],
    levels: Mapping[Node, str | None],
) -> tuple[dict[Node, str], tuple[CoordinateProblem, ...]]:
    """Return the non-centered levels and every invalid entry.

    The most specific matching entry decides a level: ``parameter.level``
    over ``parameter`` or ``*.level``, over ``*``. Equally specific entries
    that disagree are an error. An entry naming one exact level must be
    supported there; broader entries apply ``noncentered`` only to supported
    levels but must match at least one.
    """
    problems: list[CoordinateProblem] = []
    parameters = {parameter for parameter, _ in levels}
    level_names = {level for _, level in levels}
    seen: dict[tuple[str | None, str | None], HierarchyCoordinateIR] = {}
    valid: list[HierarchyCoordinateIR] = []
    for entry in entries:
        selector = (entry.parameter, entry.level)
        if selector in seen:
            problems.append(
                CoordinateProblem(entry, f"duplicate coordinates entry {_label(entry)}")
            )
            continue
        seen[selector] = entry
        if entry.parameter is not None and entry.parameter not in parameters:
            problems.append(
                CoordinateProblem(
                    entry,
                    f"`{entry.parameter}` has no hierarchy levels; declared: "
                    + (", ".join(sorted(parameters)) or "none"),
                )
            )
            continue
        matched = [node for node in levels if _matches(entry, node)]
        if not matched:
            declared = sorted(
                level
                for parameter, level in levels
                if entry.parameter in {None, parameter}
            )
            owner = "any parameter" if entry.parameter is None else entry.parameter
            problems.append(
                CoordinateProblem(
                    entry,
                    f"{owner} has no level `{entry.level}`; declared: "
                    + (", ".join(declared) or ", ".join(sorted(level_names))),
                )
            )
            continue
        if entry.coordinate == "noncentered":
            if _specificity(entry) == 2:
                reason = levels[matched[0]]
                if reason is not None:
                    problems.append(
                        CoordinateProblem(
                            entry, f"{_label(entry)} cannot be noncentered: {reason}"
                        )
                    )
                    continue
            elif all(levels[node] is not None for node in matched):
                problems.append(
                    CoordinateProblem(
                        entry,
                        f"{_label(entry)} matches no level that supports "
                        "noncentered coordinates (normal, lognormal or student_t)",
                    )
                )
                continue
        valid.append(entry)
    chosen: dict[Node, str] = {}
    for node, reason in levels.items():
        candidates = [entry for entry in valid if _matches(entry, node)]
        if not candidates:
            continue
        best = max(_specificity(entry) for entry in candidates)
        top = [entry for entry in candidates if _specificity(entry) == best]
        if len({entry.coordinate for entry in top}) > 1:
            problems.append(
                CoordinateProblem(
                    top[-1],
                    f"{node[0]}.{node[1]} is selected by equally specific "
                    f"entries {' and '.join(_label(entry) for entry in top)} "
                    "with different coordinates; add an exact "
                    f"`{node[0]}.{node[1]}` entry",
                )
            )
            continue
        if top[0].coordinate == "noncentered" and reason is None:
            chosen[node] = "noncentered"
    return chosen, tuple(problems)


def _label(entry: HierarchyCoordinateIR) -> str:
    parameter = entry.parameter or "*"
    return (
        f"`{parameter}`"
        if entry.level is None and entry.parameter
        else (f"`{parameter}.{entry.level or '*'}`")
    )
