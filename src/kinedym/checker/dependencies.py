from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Final

from kinedym.ir import (
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    NameIR,
    UnaryOpIR,
    UnitAnnotatedIR,
)

_STACK_EXHAUSTED: Final[object] = object()


@dataclass(frozen=True, slots=True)
class DependencyCycle:
    nodes: tuple[str, ...]


def topological_sort(
    dependencies: Mapping[str, set[str] | frozenset[str]],
) -> tuple[tuple[str, ...], tuple[DependencyCycle, ...]]:
    graph = {
        node: set(node_dependencies) for node, node_dependencies in dependencies.items()
    }
    for node_dependencies in dependencies.values():
        for dependency in node_dependencies:
            graph.setdefault(dependency, set())

    permanent: set[str] = set()
    temporary: list[str] = []
    ordered: list[str] = []
    cycles: list[DependencyCycle] = []
    cycle_sets: set[frozenset[str]] = set()

    # Iterative (explicit-stack) DFS: a recursive `visit` here would blow
    # Python's recursion limit on a long dependency chain (e.g. many
    # chained derived values in a large multi-tissue model), crashing the
    # checker with a RecursionError instead of reporting a cycle diagnostic.
    # This mirrors the recursive algorithm's semantics exactly -- `temporary`
    # still tracks the current DFS path for cycle detection, `stack` just
    # externalizes the call frames as (node, remaining-dependencies) pairs.
    def visit(start: str) -> None:
        if start in permanent:
            return

        stack: list[tuple[str, Iterator[str]]] = [(start, iter(sorted(graph[start])))]
        temporary.append(start)

        while stack:
            node, dependency_iter = stack[-1]
            dependency = next(dependency_iter, _STACK_EXHAUSTED)

            if dependency is _STACK_EXHAUSTED:
                stack.pop()
                temporary.pop()
                permanent.add(node)
                ordered.append(node)
                continue

            assert isinstance(dependency, str)
            if dependency in permanent:
                continue
            if dependency in temporary:
                cycle_start = temporary.index(dependency)
                cycle_nodes = (*temporary[cycle_start:], dependency)
                cycle_key = frozenset(cycle_nodes)
                if cycle_key not in cycle_sets:
                    cycle_sets.add(cycle_key)
                    cycles.append(DependencyCycle(cycle_nodes))
                continue

            temporary.append(dependency)
            stack.append((dependency, iter(sorted(graph[dependency]))))

    for node in sorted(graph):
        visit(node)

    if cycles:
        cycle_members = set().union(*(cycle.nodes for cycle in cycles))
        ordered = [node for node in ordered if node not in cycle_members]

    return tuple(ordered), tuple(cycles)


def expression_dependencies(expression: ExpressionIR) -> frozenset[str]:
    if isinstance(expression, NameIR):
        return frozenset([".".join(expression.parts)])
    if isinstance(expression, UnaryOpIR):
        return expression_dependencies(expression.operand)
    if isinstance(expression, UnitAnnotatedIR):
        return expression_dependencies(expression.expression)
    if isinstance(expression, BinaryOpIR):
        return expression_dependencies(expression.left) | expression_dependencies(
            expression.right
        )
    if isinstance(expression, FunctionCallIR):
        if expression.name == "previous_output":
            # An explicit reference to the preceding output evaluation,
            # not a dependency on this evaluation's derived value.
            return frozenset()
        dependencies: set[str] = set()
        for argument in expression.arguments:
            dependencies.update(expression_dependencies(argument))
        for argument in expression.named_arguments.values():
            dependencies.update(expression_dependencies(argument))
        return frozenset(dependencies)
    return frozenset()
