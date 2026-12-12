"""Map resolved MCSim instances to the current nested-group DSL."""

from __future__ import annotations

from dataclasses import dataclass, field

from kinedym._mcsim_hierarchy import _Hierarchy, _ImportError, _Leaf, _Node, _Site


@dataclass(frozen=True, slots=True)
class _Branch:
    index: int
    nodes: tuple[_Node, ...]
    leaves: tuple[_Leaf, ...]
    populations: frozenset[_Site]
    factors: dict[int, str]
    site_names: dict[_Site, str] = field(default_factory=dict)

    @property
    def scalar_nodes(self) -> bool:
        return bool(self.site_names)

    def parameter_name(self, site: _Site) -> str:
        return self.site_names.get(site, site.parameter)

    def reference(self, parent: _Site, current: _Site) -> str:
        if self.scalar_nodes:
            return f"at({self.site_names[parent]}, {self.factors[0]})"
        if parent in self.populations:
            return f"population({parent.parameter})"
        sites = {node.site for node in self.nodes}
        nearest = next(
            (
                _Site(current.path[:depth], parent.parameter)
                for depth in range(len(current.path) - 1, 0, -1)
                if _Site(current.path[:depth], parent.parameter) in sites
            ),
            None,
        )
        if parent == nearest:
            return f"parent({parent.parameter})"
        return f"at({parent.parameter}, {self.factors[len(parent.path)]})"


def _group_branches(
    graph: _Hierarchy,
    occupied_names: frozenset[str] = frozenset(),
    *,
    force_scalar: bool = False,
) -> tuple[_Branch, ...]:
    """Partition independent root clones, without splitting shared ancestors."""
    branches: list[_Branch] = []
    for index in sorted(
        {node.site.path[0] for node in graph.nodes}
        | {leaf.path[0] for leaf in graph.leaves}
    ):
        nodes = tuple(node for node in graph.nodes if node.site.path[0] == index)
        leaves = tuple(leaf for leaf in graph.leaves if leaf.path[0] == index)
        if not leaves or not nodes:
            raise _ImportError(
                "MCSIM003", "each MCMC branch needs sampling sites and simulations"
            )
        signatures = {
            tuple(
                tuple(
                    tuple(token.text for token in argument) for argument in likelihood
                )
                for likelihood in leaf.likelihoods
            )
            for leaf in leaves
        }
        scalar_nodes = force_scalar or len(signatures) > 1
        for leaf in leaves:
            for parents in leaf.likelihood_parents.values():
                if (
                    len(parents) > 1
                    and (parent := parents[1]) is not None
                    and leaf.bindings.get(parent.parameter) != parent
                ):
                    scalar_nodes = True
        for node in nodes:
            if node.fixed is not None or any(
                isinstance(leaf.bindings.get(node.site.parameter), tuple)
                for leaf in leaves
                if leaf.path[: len(node.site.path)] == node.site.path
            ):
                scalar_nodes = True
            if not any(
                leaf.path[: len(node.site.path)] == node.site.path for leaf in leaves
            ):
                raise _ImportError(
                    "MCSIM003",
                    "sampled instance has no simulation descendants",
                    node.declaration.span,
                )
        depths = {len(leaf.path) for leaf in leaves}
        if len(depths) != 1:
            scalar_nodes = True
        finest = max(depths)
        top_nodes = tuple(node for node in nodes if len(node.site.path) == 1)
        # Static independent roots can be task populations. Dependent roots
        # instead become one singleton factor, preserving every sampling site.
        populations = frozenset(
            node.site
            for node in top_nodes
            if not any(any(root.parents) for root in top_nodes)
        )
        group_nodes = tuple(node for node in nodes if node.site not in populations)
        group_depths = sorted(
            {len(node.site.path) for node in group_nodes}
            | ({finest} if group_nodes or len(leaves) > 1 else set())
        )
        factors = {
            depth: "individual" if depth == finest else f"level_{depth - 1}"
            for depth in group_depths
        }
        for parameter, depth in {
            (node.site.parameter, len(node.site.path)) for node in group_nodes
        }:
            actual = {
                node.site.path
                for node in group_nodes
                if node.site.parameter == parameter and len(node.site.path) == depth
            }
            expected = {leaf.path[:depth] for leaf in leaves}
            if actual != expected:
                scalar_nodes = True
        # Distinct source nodes can use different conditional families or
        # constants, even when their model parameter and source depth coincide.
        templates: dict[tuple[str, int], tuple[str, tuple[tuple[str, ...], ...]]] = {}
        for node in group_nodes:
            key = (node.site.parameter, len(node.site.path))
            signature = (
                node.declaration.family,
                tuple(
                    tuple(token.text for token in tokens)
                    for tokens in node.declaration.arguments
                ),
            )
            if key in templates and templates[key] != signature:
                scalar_nodes = True
            templates[key] = signature
        if scalar_nodes:
            occupied = set(occupied_names) | {node.site.parameter for node in nodes}
            site_names: dict[_Site, str] = {}
            for node in nodes:
                path = "_".join(map(str, node.site.path))
                name = f"mcsim_site_{node.site.parameter}_{path}"
                while name in occupied:
                    name += "_"
                occupied.add(name)
                site_names[node.site] = name
            branches.append(
                _Branch(
                    index,
                    nodes,
                    leaves,
                    frozenset(),
                    {0: "mcsim_joint", finest: "individual"},
                    site_names,
                )
            )
            continue
        branches.append(_Branch(index, nodes, leaves, populations, factors))
    return tuple(branches)
