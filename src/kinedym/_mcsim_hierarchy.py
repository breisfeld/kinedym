"""Source hierarchy and clone expansion for GNU MCSim 6.2.0.

This module resolves source sampling sites before choosing a Kinedym grouping.
In particular, source reference lookup is not Kinedym's nearest-parent lookup.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kinedym.source import SourceSpan

MCSIM_VERSION = "6.2.0"


class _ImportError(Exception):
    def __init__(self, code: str, message: str, span: SourceSpan | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.span = span


@dataclass(frozen=True, slots=True)
class _Token:
    text: str
    span: SourceSpan


@dataclass(slots=True)
class _Simulation:
    assignments: dict[str, list[_Token]] = field(default_factory=dict)
    local_assignments: dict[str, list[_Token]] = field(default_factory=dict)
    reports: list[tuple[str, list[list[_Token]]]] = field(default_factory=list)
    integrator: list[_Token] | None = None
    start_time: list[_Token] | None = None
    data: dict[str, list[list[_Token]]] = field(default_factory=dict)
    span: SourceSpan | None = None


@dataclass(frozen=True, slots=True)
class _Distribution:
    target: str
    family: str
    arguments: tuple[list[_Token], ...]
    span: SourceSpan | None = None


@dataclass(slots=True)
class _Level:
    distributions: list[_Distribution] = field(default_factory=list)
    likelihoods: list[list[list[_Token]]] = field(default_factory=list)
    children: list[_Level | _Simulation] = field(default_factory=list)
    assignments: dict[str, list[_Token]] = field(default_factory=dict)
    span: SourceSpan | None = None

    @property
    def levels(self) -> list[_Level]:
        return [child for child in self.children if isinstance(child, _Level)]


@dataclass(frozen=True, slots=True)
class _Site:
    path: tuple[int, ...]
    parameter: str

    @property
    def column(self) -> str:
        return f"{self.parameter}({'.'.join(map(str, self.path))})"


@dataclass(frozen=True, slots=True)
class _Node:
    site: _Site
    declaration: _Distribution
    parents: tuple[_Site | None, ...]
    fixed: tuple[_Token, ...] | None = None


@dataclass(slots=True)
class _Leaf:
    path: tuple[int, ...]
    simulation: _Simulation
    bindings: dict[str, _Site | tuple[_Token, ...]]
    likelihoods: list[list[list[_Token]]]
    likelihood_parents: dict[str, tuple[_Site | None, ...]]


@dataclass(frozen=True, slots=True)
class _Hierarchy:
    nodes: tuple[_Node, ...]
    leaves: tuple[_Leaf, ...]


def _resolve_argument(
    argument: list[_Token], current: list[_Node], ancestors: tuple[list[_Node], ...]
) -> _Site | None:
    text = "".join(token.text for token in argument)
    try:
        float(text)
    except ValueError:
        pass
    else:
        return None
    if len(argument) != 1 or not text.isidentifier():
        raise _ImportError(
            "MCSIM003",
            "MCMC distribution arguments must be numbers or sampled parameters",
            argument[0].span if argument else None,
        )
    # FindMCParents in 6.2.0 prefers earlier declarations at this instance.
    # Its ancestor loop does NOT stop at the nearest match: the outermost
    # match wins. Search outermost first here to express that result directly.
    for nodes in (current, *ancestors):
        for node in reversed(nodes):
            if node.site.parameter == text:
                return node.site
    raise _ImportError(
        "MCSIM003",
        f"MCSim {MCSIM_VERSION} cannot resolve sampled parameter {text!r}; "
        "declare it earlier at this level or in an ancestor",
        argument[0].span,
    )


def _likelihood_output(arguments: list[list[_Token]]) -> str:
    if arguments:
        target = arguments[0]
        if len(target) == 1 and target[0].text.isidentifier():
            return target[0].text
        if (
            len(target) == 4
            and target[0].text == "Data"
            and target[1].text == "("
            and target[2].text.isidentifier()
            and target[3].text == ")"
        ):
            return target[2].text
    raise _ImportError("MCSIM003", "expected an output or Data(output) in Likelihood")


def _resolve_likelihood(
    arguments: list[list[_Token]],
    nodes: list[_Node],
    ancestors: tuple[list[_Node], ...],
) -> tuple[_Site | None, ...]:
    parents: list[_Site | None] = []
    for argument in arguments[2:]:
        if (
            len(argument) == 4
            and argument[0].text in {"Data", "Prediction"}
            and argument[1].text == "("
            and argument[2].text.isidentifier()
            and argument[3].text == ")"
        ):
            parents.append(None)
        else:
            # FindLikeParents considers ALL sampled nodes at the simulation,
            # not just declarations preceding the inherited likelihood.
            parents.append(_resolve_argument(argument, nodes, ancestors))
    return tuple(parents)


def _expand_hierarchy(root: _Level) -> _Hierarchy:
    """Instantiate each template on immediate children, including simulations."""
    all_nodes: list[_Node] = []
    leaves: list[_Leaf] = []

    def visit(
        level: _Level,
        path: tuple[int, ...],
        ancestors: tuple[list[_Node], ...],
        inherited_bindings: dict[str, _Site | tuple[_Token, ...]],
        inherited_likes: dict[str, list[list[_Token]]],
    ) -> None:
        likes = dict(inherited_likes)
        for likelihood in level.likelihoods:
            output = _likelihood_output(likelihood)
            if output in likes:
                raise _ImportError(
                    "MCSIM003",
                    f"repeated or overridden Likelihood for {output!r} is unsupported "
                    f"by the MCSim {MCSIM_VERSION} compatibility profile",
                    likelihood[0][0].span,
                )
            likes[output] = likelihood
        for index, child in enumerate(level.children, 1):
            child_path = (*path, index)
            nodes: list[_Node] = []
            bindings = dict(inherited_bindings)
            for distribution in level.distributions:
                if any(n.site.parameter == distribution.target for n in nodes):
                    raise _ImportError(
                        "MCSIM003",
                        f"duplicate distribution for {distribution.target!r}",
                        distribution.span,
                    )
                parents = tuple(
                    _resolve_argument(argument, nodes, ancestors)
                    for argument in distribution.arguments
                )
                fixed = child.assignments.get(distribution.target)
                node = _Node(
                    _Site(child_path, distribution.target),
                    distribution,
                    parents,
                    tuple(fixed) if fixed is not None else None,
                )
                nodes.append(node)
                bindings[distribution.target] = node.site
            # MCSim applies sampled values then fixed assignments at each
            # instance. A deeper sample can override an ancestor's fixed value.
            bindings.update(
                (name, tuple(value)) for name, value in child.assignments.items()
            )
            all_nodes.extend(nodes)
            if isinstance(child, _Simulation):
                leaves.append(
                    _Leaf(
                        child_path,
                        child,
                        bindings,
                        list(likes.values()),
                        {
                            output: _resolve_likelihood(likelihood, nodes, ancestors)
                            for output, likelihood in likes.items()
                        },
                    )
                )
            else:
                visit(child, child_path, (*ancestors, nodes), bindings, likes)

    visit(
        root,
        (),
        (),
        {name: tuple(value) for name, value in root.assignments.items()},
        {},
    )
    return _Hierarchy(tuple(all_nodes), tuple(leaves))
