"""Lower a supported prepared statistical target into the native LSODA C unit.

Unsupported semantics are rejected during preparation, never during a proposal.
Data and schedules are immutable constants; all mutable storage belongs to the
worker created by the generated target API.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from kinedym.backends.density_kernels import _normal_interval
from kinedym.backends.native_codegen import _expression_c
from kinedym.backends.native_ode import _resolve_event_schedule, has_open_ended_forcing
from kinedym.forcing import forcing_calls
from kinedym.ir import BinaryOpIR, FunctionCallIR, NameIR, NumberIR, UnaryOpIR


class UnsupportedTargetError(ValueError):
    """A checked target outside the deliberately bounded compiled slice."""


def number(value: float) -> str:
    value = float(value)
    if math.isnan(value):
        return "NAN"
    if math.isinf(value):
        return "INFINITY" if value > 0 else "(-INFINITY)"
    return f"({value!r})"


def array(name: str, values: Any, kind: str = "double") -> str:
    flattened = np.asarray(values).reshape(-1)
    items = [number(v) if kind == "double" else str(int(v)) for v in flattened]
    return f"static const {kind} {name}[] = {{{','.join(items) or '0'}}};"


def _invert_group_index(
    group_to_position: np.ndarray, position_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """CSR inverse of a group->position map: for each position, its groups.

    ``group_to_position[g]`` gives group ``g``'s position at some factor
    (e.g. ``plan.indices[finest, node_key[1]]``). Returns ``(offsets,
    indices)`` such that ``indices[offsets[h]:offsets[h+1]]`` is exactly the
    (sorted) set of groups ``g`` with ``group_to_position[g] == h`` -- used to
    discover a touched position's affected groups in time proportional to
    that position's own fan-out, instead of an O(TG) scan per position.
    """
    group_to_position = np.asarray(group_to_position, dtype=np.int64)
    order = np.argsort(group_to_position, kind="stable")
    offsets = np.searchsorted(group_to_position[order], np.arange(position_count + 1))
    return offsets, order


def prior_expression(spec: Any, value: str) -> str:
    """Fixed normalizers are prepared with the same stable P2 oracle."""
    p, family = spec.parameters, spec.distribution
    inside = f"isfinite({value})"
    if spec.support == "positive":
        inside += f" && {value}>0"
    if family in {"normal", "halfnormal", "truncnormal", "lognormal", "trunclognormal"}:
        logarithmic = family in {"lognormal", "trunclognormal"}
        mean = p["meanlog"] if logarithmic else p.get("mean", 0.0)
        sd = p["sdlog"] if logarithmic else p["sd"]
        constant = -math.log(sd) - 0.5 * math.log(2 * math.pi)
        if family == "lognormal" and not (-745 < mean < 709):
            raise UnsupportedTargetError("unrepresentable lognormal prior scale")
        if family == "halfnormal":
            inside += f" && {value}>=0"
            constant += math.log(2)
        if family in {"truncnormal", "trunclognormal"}:
            low, high = p.get("lower", 0.0), p.get("upper", math.inf)
            a = (
                ((math.log(low) - mean) / sd if low > 0 else -math.inf)
                if logarithmic
                else (low - mean) / sd
            )
            b = (math.log(high) - mean) / sd if logarithmic else (high - mean) / sd
            mass = _normal_interval(a, b)
            if not math.isfinite(mass):
                raise UnsupportedTargetError("unresolvable prior truncation mass")
            constant -= mass
            if logarithmic:
                inside += f" && {value}>={number(low)} && {value}<={number(high)}"
            else:
                z = f"(({value}-{number(mean)})/{number(sd)})"
                inside += f" && {z}>={number(a)} && {z}<={number(b)}"
        x = f"log({value})" if logarithmic else value
        z = f"(({x}-{number(mean)})/{number(sd)})"
        density = f"(-0.5*{z}*{z}+{number(constant)}" + (
            f"-{x})" if logarithmic else ")"
        )
    elif family == "uniform":
        low, width = p["lower"], p["upper"] - p["lower"]
        z = f"(({value}-{number(low)})/{number(width)})"
        inside += f" && {z}>=0 && {z}<=1"
        density = number(-math.log(width))
    elif family in {"loguniform", "mcsim_loguniform"}:
        from kinedym._loguniform import log_ratio

        low, high = p["lower"], p["upper"]
        inside += f" && {value}>={number(low)} && {value}<={number(high)}"
        normalizer = (
            high - low if family == "mcsim_loguniform" else log_ratio(low, high)
        )
        density = f"({number(-math.log(normalizer))}-log({value}))"
    else:
        raise UnsupportedTargetError(f"prior family {family}")
    return f"(({inside}) ? {density} : -INFINITY)"


def build_target_extension(prepared: Any) -> str:
    layout, model, dataset = prepared.layout, prepared.model, prepared.dataset
    if any(
        level.conditional is not None and level.conditional.conditioned is not None
        for effect in prepared.effects
        for level in effect.levels
    ):
        raise UnsupportedTargetError("conditioned distributions")
    if any(
        level.conditional is not None and level.conditional.coordinate == "noncentered"
        for effect in prepared.effects
        for level in effect.levels
    ):
        raise UnsupportedTargetError("noncentered hierarchy coordinates")
    if dataset.sampled_noise_by_output:
        raise UnsupportedTargetError("parameter-bound observation noise")
    has_schedule = bool(model.events or forcing_calls(model))
    native = prepared.native_model
    if native is None:
        raise UnsupportedTargetError("compiled target requires a native LSODA model")
    if native.forward_sensitivities:
        raise UnsupportedTargetError("sensitivity-enabled context")
    if layout.conditional_plan is None and any(e.levels for e in prepared.effects):
        raise UnsupportedTargetError("legacy hierarchy coordinates")
    for output in prepared.outputs:
        if output.error_model.value not in {
            "normal",
            "proportional",
            "combined",
            "lognormal",
        }:
            raise UnsupportedTargetError(f"likelihood {output.error_model.value}")
    constants: list[str] = []
    body: list[str] = []
    extra_struct: list[str] = []
    commit_extra: list[str] = []
    discard_extra: list[str] = []
    positive = {name for name, _ in layout.positive_sites}
    sites = {
        name: f"v_{i}"
        for i, (name, _) in enumerate((*layout.positive_sites, *layout.real_sites))
    }
    for name, spec in (*layout.positive_sites, *layout.real_sites):
        q = f"q[{layout.slices[name].start}]"
        v = sites[name]
        body.append(f"double {v} = {'exp(' + q + ')' if name in positive else q};")
        body.append(f"parts[0] += {prior_expression(spec, v)};")
        if name in positive:
            body.append(f"parts[1] += {q};")
    body.append("if (!isfinite(parts[0]+parts[1])) return 1;")
    populations = {
        e.parameter: sites[f"{e.parameter}_mu"]
        for e in prepared.effects
        if e.mu_prior is not None
    }
    plan = layout.conditional_plan
    nodes: dict[Any, str] = {}
    conditional_helpers: set[str] = set()
    if plan is not None:
        from kinedym.conditional import references

        def resolve(key: Any, ref: Any) -> str:
            target = plan.bindings[key, ref]
            if target is None:
                return populations[ref[1]]
            indices = plan.indices[key[1], target[1]]
            label = f"target_map_{len(constants)}"
            constants.append(array(label, indices, "int"))
            return f"{nodes[target]}[{label}[h]]"

        def expression(expr: Any, key: Any) -> str:
            if isinstance(expr, NumberIR):
                return number(expr.value)
            if isinstance(expr, NameIR):
                return resolve(key, ("population", expr.parts[0], None))
            if isinstance(expr, UnaryOpIR):
                return f"({expr.operator}{expression(expr.operand, key)})"
            if isinstance(expr, BinaryOpIR):
                a, b = expression(expr.left, key), expression(expr.right, key)
                return (
                    f"pow({a},{b})"
                    if expr.operator == "^"
                    else f"({a}{expr.operator}{b})"
                )
            if isinstance(expr, FunctionCallIR):
                if expr.name in {"at", "parent", "population"}:
                    return resolve(key, references(expr)[0])
                arg = expression(expr.arguments[0], key)
                if expr.name in {"log", "sqrt"}:
                    helper = f"target_{expr.name}"
                    conditional_helpers.add(helper)
                    return f"{helper}({arg}, &valid)"
                function = "fabs" if expr.name == "abs" else expr.name
                return f"{function}({arg})"
            raise UnsupportedTargetError("conditional expression")

        body.append("int valid = 1;")
        body.append("parts[2] = s->accepted_parts2;")
        node_reset_at = len(body)
        node_resets: list[str] = []
        node_touched_var: dict[Any, str] = {}
        node_index_by_key: dict[Any, int] = {}
        for key in plan.order:
            effect, level = plan.nodes[key]
            spec = level.conditional
            if spec is None or spec.distribution not in {"normal", "lognormal"}:
                raise UnsupportedTargetError("conditional family or legacy hierarchy")
            index = len(nodes)
            node = nodes[key] = f"s->node_{index}"
            node_index_by_key[key] = index
            count = plan.factors[key[1]].num_groups
            start = layout.slices[f"{key[0]}_eta_{key[1]}"].start
            node_resets.append(f"s->node_touched_count_{index}=0;")
            extra_struct.append(
                f"double node_{index}[{count}], accepted_node_{index}[{count}];"
            )
            extra_struct.append(
                f"double node_term_{index}[{count}], "
                f"accepted_node_term_{index}[{count}];"
            )
            extra_struct.append(
                f"int node_touched_count_{index}, "
                f"node_touched_indices_{index}[{count}];"
            )
            commit_extra.append(
                f"for (int k=0;k<s->node_touched_count_{index};k++) {{ "
                f"int h=s->node_touched_indices_{index}[k]; "
                f"s->accepted_node_{index}[h]=s->node_{index}[h]; "
                f"s->accepted_node_term_{index}[h]=s->node_term_{index}[h]; }}"
            )
            discard_extra.append(
                f"for (int k=0;k<s->node_touched_count_{index};k++) {{ "
                f"int h=s->node_touched_indices_{index}[k]; "
                f"s->node_{index}[h]=s->accepted_node_{index}[h]; "
                f"s->node_term_{index}[h]=s->accepted_node_term_{index}[h]; }}"
            )
            # N4 stage F: a position is touched if its own coordinate changed,
            # or if it depends (via this node's mean/sd expressions) on a
            # population value or an ancestor node position that changed --
            # walked the same way ConditionalPlan.__init__ itself collects a
            # node's dependencies, since spec is always non-None here.
            refs: list[Any] = []
            for parameter_expr in spec.parameters.values():
                refs.extend(references(parameter_expr))
            touched_var = f"node_touched_{index}"
            node_touched_var[key] = touched_var
            conditions = [f"q[{start}+h]!=s->accepted_q[{start}+h]"]
            seen_targets: set[Any] = set()
            for ref in refs:
                target = plan.bindings[key, ref]
                if target is None:
                    if ref[1] in seen_targets:
                        continue
                    seen_targets.add(ref[1])
                    pop_index = layout.slices[f"{ref[1]}_mu"].start
                    conditions.append(f"q[{pop_index}]!=s->accepted_q[{pop_index}]")
                    continue
                if target in seen_targets:
                    continue
                seen_targets.add(target)
                label = f"target_map_{len(constants)}"
                constants.append(array(label, plan.indices[key[1], target[1]], "int"))
                conditions.append(f"{node_touched_var[target]}[{label}[h]]")
            touched_condition = " || ".join(["!s->accepted", *conditions])
            body += [
                f"int {touched_var}[{count}];",
                f"for (int h=0; h<{count}; h++) {{",
                f"{touched_var}[h] = ({touched_condition});",
                f"if (!{touched_var}[h]) continue;",
                f"s->node_touched_indices_{index}[s->node_touched_count_{index}++]=h;",
                f"double coordinate=q[{start}+h];",
            ]
            body.append(
                f"{node}[h] = {'exp(coordinate)' if spec.positive else 'coordinate'};"
            )
            params = {k: expression(v, key) for k, v in spec.parameters.items()}
            conditional_helpers.add("target_conditional")
            mean, sd = (
                (params["meanlog"], params["sdlog"])
                if spec.positive
                else (params["mean"], params["sd"])
            )
            body += [
                f"double node_value_{index} = "
                f"target_conditional({node}[h], {mean}, {sd}, {int(spec.positive)})"
                + (" + coordinate;" if spec.positive else ";"),
                f"parts[2] += node_value_{index} - s->node_term_{index}[h];",
                f"s->node_term_{index}[h] = node_value_{index};",
                "}",
            ]
        body[node_reset_at:node_reset_at] = node_resets
        body.append("if (!valid || !isfinite(parts[2])) return 1;")
        body.append("s->candidate_parts2 = parts[2];")
    finest = dataset.finest_factor.name
    node_key_by_effect: dict[str, tuple[str, str] | None] = {}
    for effect in prepared.effects:
        if effect.inference_only:
            continue
        node_key_by_effect[effect.parameter] = (
            next(
                (
                    key
                    for factor in (finest, *plan.ancestors[finest])
                    if (key := (effect.parameter, factor)) in nodes
                ),
                None,
            )
            if plan
            else None
        )

    # N4 stage A: which finest-level groups a proposal actually touches,
    # computed independently of (and only compared against, not yet used to
    # skip) the existing full per-group changed[] detection below. A
    # hierarchy-node value is a pure function of its own coordinate plus
    # whatever it binds to (parent/population), so diffing the *result* of
    # each effect's own controlling node against its last-accepted value
    # exactly captures every way a coordinate change could reach a finest
    # group -- direct, or through an ancestor's mean/sd -- without needing
    # to separately walk the binding graph. See
    # docs/developer/native_solver_acceleration_n4_plan.md, Stage A.
    #
    # N4 continuation (sparse touched-index discovery): the group set a
    # touched node position h affects is discovered here via a precomputed
    # inverse of the same group->h map (target_map_N) Stage A already emits,
    # instead of an O(TG) scan of every group per touched h. This is a pure
    # discovery-mechanism replacement -- s->touched[g]'s final content is
    # identical to before -- plus a new touched_list/touched_count byproduct
    # (a dense, duplicate-free list of touched groups) that later stages use
    # to avoid an O(TG) loop header downstream. Clearing touched[] between
    # calls now walks the *previous* call's touched_list (O(previous
    # |touched|)) instead of writing all TG entries every time; the one
    # genuine O(TG) case (population-level touch-everyone, and the pre-first-
    # commit bootstrap) still appends all TG entries, since that is real,
    # unavoidable work, not overhead. See
    # docs/developer/native_solver_acceleration_n4_sparse_touched_list_plan.md.
    touched_map_label: dict[str, str] = {}
    touch_group = (
        "if (!s->touched[{g}]) {{ s->touched[{g}]=1; "
        "s->touched_list[s->touched_count++]={g}; }}"
    )
    touched_setup = [
        "if (!s->accepted) {",
        "    for (int g=0; g<TG; g++) { s->touched[g]=1; s->touched_list[g]=g; }",
        "    s->touched_count=TG;",
        "} else {",
        # N4 continuation Stage 2: also clear changed[]/dirty[] for exactly
        # the previous call's touched groups here, before touched_count is
        # reset. kinedym_target_evaluate's per-group loop now only *visits*
        # (and freshly recomputes) touched_list entries, so a group outside
        # this call's touched_list relies on changed[]/dirty[] already being
        # 0 from here rather than being reset inline. touched_list is always
        # a superset of every group that could have been marked
        # changed/dirty last call (extended to all TG whenever a noise site
        # changed), so this is exact, not an approximation.
        "    for (int k=0; k<s->touched_count; k++) {",
        "        int g=s->touched_list[k];",
        "        s->touched[g]=0;",
        "        s->changed[g]=0;",
        "        for (int o=0; o<TL; o++) s->dirty[g][o]=0;",
        "    }",
        "    s->touched_count=0;",
        "}",
    ]
    for index, (parameter, node_key) in enumerate(node_key_by_effect.items()):
        if node_key is None:
            site = f"{parameter}_mu"
            pop_index = layout.slices[site].start
            field = f"pop_candidate_{index}"
            extra_struct.append(f"double {field}, accepted_{field};")
            touched_setup += [
                f"s->{field}=q[{pop_index}];",
                f"if (s->{field}!=s->accepted_{field}) {{",
                "    for (int g=0; g<TG; g++) " + touch_group.format(g="g"),
                "}",
            ]
            commit_extra.append(f"s->accepted_{field}=s->{field};")
            continue
        count = plan.factors[node_key[1]].num_groups
        field = f"hierarchy_{index}"
        label = f"target_map_{len(constants)}"
        group_index = np.asarray(plan.indices[finest, node_key[1]])
        constants.append(array(label, group_index, "int"))
        touched_map_label[parameter] = label
        inv_offsets, inv_indices = _invert_group_index(group_index, count)
        offsets_label = f"target_group_of_node_offsets_{len(constants)}"
        constants.append(array(offsets_label, inv_offsets, "int"))
        indices_label = f"target_group_of_node_indices_{len(constants)}"
        constants.append(array(indices_label, inv_indices, "int"))
        extra_struct.append(f"double {field}[{count}], accepted_{field}[{count}];")
        touched_setup += [
            f"for (int h=0; h<{count}; h++) {{",
            f"    s->{field}[h]={nodes[node_key]}[h];",
            f"    if (s->{field}[h]!=s->accepted_{field}[h]) {{",
            f"        for (int k={offsets_label}[h]; k<{offsets_label}[h+1]; k++) {{",
            f"            int g={indices_label}[k];",
            "            " + touch_group.format(g="g"),
            "        }",
            "    }",
            "}",
        ]
        node_index = node_index_by_key[node_key]
        commit_extra.append(
            f"for (int k=0;k<s->node_touched_count_{node_index};k++) {{ "
            f"int h=s->node_touched_indices_{node_index}[k]; "
            f"s->accepted_{field}[h]=s->{field}[h]; }}"
        )
    body.extend(touched_setup)
    physical: dict[str, str] = {}
    for effect in prepared.effects:
        if effect.inference_only:
            continue
        node_key = node_key_by_effect[effect.parameter]
        if node_key is None:
            physical[effect.parameter] = populations[effect.parameter]
        else:
            label = touched_map_label[effect.parameter]
            physical[effect.parameter] = f"{nodes[node_key]}[{label}[g]]"
    for name, values in dataset.covariates.items():
        label = f"target_covariate_{len(constants)}"
        constants.append(array(label, values))
        physical[name] = f"{label}[g]"
    unknown = physical.keys() - set(native.parameter_names)
    if unknown:
        raise UnsupportedTargetError(f"unknown model overrides: {sorted(unknown)}")
    # Close dependencies through default expressions before accepting fixed schedules.
    input_plan = prepared.native_workspaces[0].plan
    dynamic = set(prepared.physical_parameters) - dataset.covariates.keys()
    for parameter in model.parameters:
        if (
            parameter.name not in dataset.covariates
            and input_plan.parameter_dependencies[parameter.name] & dynamic
        ):
            dynamic.add(parameter.name)
    if dynamic.intersection(input_plan.schedule_dependencies) and has_schedule:
        raise UnsupportedTargetError("parameter-dependent event schedule")
    # N4 continuation Stage 2: iterate only touched groups -- touched_list is
    # exact (Stage 1) and every entry is by definition touched, so no guard
    # is needed inside the loop body.
    body.append("for (int touched_k=0; touched_k<s->touched_count; touched_k++) {")
    body.append("int g=s->touched_list[touched_k];")
    parameter_index = {name: i for i, name in enumerate(native.parameter_names)}
    for parameter in model.parameters:
        value = physical.get(parameter.name)
        if value is None:
            try:
                value = _expression_c(
                    parameter.expression,
                    lambda n: f"s->parameters[g][{parameter_index[n]}]",
                )
            except (ValueError, KeyError) as error:
                raise UnsupportedTargetError("parameter expression") from error
        body.append(f"s->parameters[g][{parameter_index[parameter.name]}] = {value};")
    for i, state in enumerate(model.states):
        try:
            value = _expression_c(
                state.initial, lambda n: f"s->parameters[g][{parameter_index[n]}]"
            )
        except (ValueError, KeyError) as error:
            raise UnsupportedTargetError("initial-state expression") from error
        body.append(f"s->initial[g][{i}] = {value};")
    body += [
        "for (int p=0;p<TP;p++) if (!isfinite(s->parameters[g][p])) return 1;",
        "for (int p=0;p<TS;p++) if (!isfinite(s->initial[g][p])) return 1;",
        "}",
    ]
    base = (
        number(layout.fixed_sigma)
        if layout.fixed_sigma is not None
        else sites.get("sigma", "1.0")
    )
    prop = (
        number(layout.fixed_sigma_prop)
        if layout.fixed_sigma_prop is not None
        else sites.get("sigma_proportional", "0.0")
    )
    for i, output in enumerate(prepared.outputs):
        sigma = (
            sites[output.sigma_site]
            if output.sigma_site
            else number(layout.fixed_noise_by_output[i])
            if np.isfinite(layout.fixed_noise_by_output[i])
            else f"({base}*{number(layout.output_noise_scales[i])})"
        )
        proportional = (
            sites[output.proportional_site]
            if output.proportional_site
            else number(layout.fixed_noise_proportional_by_output[i])
            if np.isfinite(layout.fixed_noise_proportional_by_output[i])
            else f"({prop}*{number(layout.output_proportional_noise_scales[i])})"
        )
        body += [f"s->noise[{i}][0]={sigma};", f"s->noise[{i}][1]={proportional};"]
    times, offsets = [], [0]
    event_times: list[float] = []
    event_indices: list[int] = []
    event_ops: list[int] = []
    event_values: list[float] = []
    event_offsets = [0]
    for g, workspace in enumerate(prepared.native_workspaces):
        times.extend(workspace.times)
        offsets.append(len(times))
        if has_schedule:
            # All schedule dependencies were proven fixed; defaults/covariates suffice.
            env = input_plan.evaluate(
                prepared.covariates[g], workspace.parameters, workspace.initial
            )
            schedule = _resolve_event_schedule(
                model,
                native.plan,
                env,
                dose_events=prepared.dose_events[g],
                horizon=(
                    float(workspace.times[-1])
                    if has_open_ended_forcing(model)
                    else math.inf
                ),
            )[1:]
            event_times.extend(schedule[0])
            event_indices.extend(schedule[1])
            event_ops.extend(schedule[2])
            event_values.extend(schedule[3])
        event_offsets.append(len(event_times))
    obs_times = [
        int(np.searchsorted(prepared.group_indices[g], t))
        for g, t in zip(
            dataset.individual_of_observation,
            dataset.time_index_of_observation,
            strict=True,
        )
    ]
    # N4: a stable (group, then original index) partition of observation
    # indices, so the per-group compensated subtotal in kinedym_target_evaluate
    # can iterate only one group's own observations without assuming they are
    # contiguous in the original observation order.
    group_of_observation = np.asarray(dataset.individual_of_observation)
    group_obs_indices: list[int] = []
    group_obs_offsets = [0]
    for g in range(layout.finest_groups):
        group_obs_indices.extend(np.flatnonzero(group_of_observation == g).tolist())
        group_obs_offsets.append(len(group_obs_indices))
    constants += [
        array("target_group_obs_indices", group_obs_indices, "int"),
        array("target_group_obs_offsets", group_obs_offsets, "int"),
        array("target_times", times),
        array("target_atol", native.resolved_atol.values),
        array("target_offsets", offsets, "int"),
        array("target_event_times", event_times),
        array("target_event_indices", event_indices, "int"),
        array("target_event_ops", event_ops, "unsigned char"),
        array("target_event_values", event_values),
        array("target_event_offsets", event_offsets, "int"),
        array("target_observed", dataset.observations),
        array("target_obs_group", dataset.individual_of_observation, "int"),
        array("target_obs_time", obs_times, "int"),
        array("target_obs_output", layout.observation_output_index, "int"),
        array("target_output_column", prepared.output_columns, "int"),
        array(
            "target_kind",
            [
                {"normal": 0, "proportional": 1, "combined": 2, "lognormal": 3}[
                    o.error_model.value
                ]
                for o in prepared.outputs
            ],
            "int",
        ),
    ]
    definitions = {
        "TG": layout.finest_groups,
        "TP": len(native.parameter_names),
        "TS": len(native.state_names),
        "TO": len(native.output_names),
        "TN": len(dataset.observations),
        "TL": len(prepared.outputs),
        "TQ": len(layout.initial),
        "TT": max(len(w.times) for w in prepared.native_workspaces),
    }
    return "\n".join(
        [
            *(f"#define {k} {v}" for k, v in definitions.items()),
            *constants,
            *(
                code
                for name, code in _CONDITIONAL_HELPERS.items()
                if name in conditional_helpers
            ),
            _TEMPLATE.replace("/* TARGET_BODY */", "\n".join(body))
            .replace("/* TARGET_STRUCT_EXTRA */", "\n    ".join(extra_struct))
            .replace("/* TARGET_COMMIT_EXTRA */", "\n    ".join(commit_extra))
            .replace("/* TARGET_DISCARD_EXTRA */", "\n    ".join(discard_extra))
            .replace("TARGET_RTOL", number(native.rtol))
            .replace("TARGET_STEPS", str(native.max_num_steps))
            .replace(
                "TARGET_HMAX",
                number(0.0 if native.max_step is None else native.max_step),
            ),
        ]
    )


_CONDITIONAL_HELPERS = {
    "target_log": """\
static inline double target_log(double x, int *valid) {
    if (!(x>0) || !isfinite(x)) { *valid=0; return 0; }
    return log(x);
}""",
    "target_sqrt": """\
static inline double target_sqrt(double x, int *valid) {
    if (!(x>=0) || !isfinite(x)) { *valid=0; return 0; }
    return sqrt(x);
}""",
    "target_conditional": """\
static inline double target_conditional(double x, double mean,
    double sd, int logarithmic) {
    if (!isfinite(x) || !isfinite(mean) || !isfinite(sd) || !(sd>0)) return -INFINITY;
    double z, extra=0;
    if (logarithmic) {
        double scale=exp(mean), ratio=x/scale;
        if (!(x>0) || !(scale>0) || !isfinite(scale)) return -INFINITY;
        z=log(ratio)/sd;
        extra=log(sd*ratio)+log(scale);
    } else { z=(x-mean)/sd; extra=log(sd); }
    return -0.5*z*z-0.9189385332046727-extra;
}""",
}


_TEMPLATE = r"""
/* Statistical target ABI 1. Contexts and caches are worker-owned. */
typedef struct {
    void *contexts[TG];
    double parameters[TG][TP], initial[TG][TS], accepted_parameters[TG][TP];
    double accepted_initial[TG][TS], noise[TL][2], accepted_noise[TL][2];
    double storage[2][TG][TT*TO];
    double *accepted_predictions[TG], *candidate_predictions[TG];
    double accepted_pointwise[TN], candidate_pointwise[TN];
    double accepted_group_sum[TG], candidate_group_sum[TG];
    double accepted_group_correction[TG], candidate_group_correction[TG];
    int changed[TG], dirty[TG][TL], accepted, pending;
    unsigned long version, token;
    /* N4 stages A-C: which finest groups a proposal touches, used to skip
       target_prepare's per-group computation and the change-detection
       comparison for the rest. touched_over_approx is a live diagnostic
       (a touched group that turned out not to actually change); a false
       negative is no longer detectable at runtime once untouched groups
       skip the real comparison -- see
       docs/developer/native_solver_acceleration_n4_plan.md, Stage A's
       validation for why that is trusted rather than re-checked here. */
    int touched[TG];
    long touched_over_approx;
    /* Dense, duplicate-free list of this call's touched groups, used by
       evaluation, commit, and discard. */
    int touched_list[TG];
    int touched_count;
    /* N4 stage F: general accepted/candidate coordinate copy (separate from
       stage A's own effect-specific accepted_q uses) and the accepted
       hierarchy-factor total, so target_prepare can seed parts[2] from the
       last-accepted value and add only touched positions' deltas instead of
       summing every node position from scratch every call. */
    double accepted_q[TQ], candidate_q[TQ];
    double accepted_parts2, candidate_parts2;
    /* N4 continuation Stage 3: the final two-term Kahan-compensated
       observation-likelihood grand total (parts[3]), persisted so touched
       groups can contribute an incremental delta instead of every group
       being re-summed from scratch each call. */
    double accepted_sum, candidate_sum;
    double accepted_correction, candidate_correction;
    /* TARGET_STRUCT_EXTRA */
} KinedymTarget;

static inline void kahan_add(double *sum, double *correction, double value) {
    double next = *sum + value;
    *correction +=
        fabs(*sum) >= fabs(value) ? (*sum - next) + value : (value - next) + *sum;
    *sum = next;
}
void *kinedym_target_create(void) {
    KinedymTarget *s=calloc(1,sizeof(KinedymTarget));
    if (s) for (int g=0;g<TG;g++) {
        s->accepted_predictions[g]=s->storage[0][g];
        s->candidate_predictions[g]=s->storage[1][g];
    }
    return s;
}
void kinedym_target_destroy(void *pointer) {
    KinedymTarget *s=pointer;
    if (!s) return;
    for (int g=0;g<TG;g++) kinedym_context_destroy(s->contexts[g]);
    free(s);
}
void kinedym_target_discard(void *pointer);
void kinedym_target_reset(void *pointer) {
    KinedymTarget *s=pointer;
    kinedym_target_discard(s);
    s->accepted=0; s->pending=0; s->version++;
}
void kinedym_target_discard(void *pointer) {
    KinedymTarget *s=pointer;
    /* N4 stage C: a rejected proposal must not leave parameters[g]/initial[g]
       stuck at a stale, never-accepted value for a group Stage B's touched[]
       skip will later treat as "already correct" without recomputing. Revert
       exactly the groups this pending proposal touched; untouched groups
       were never written and already equal accepted. */
    /* N4 continuation Stage 2: touched_list is exact and still holds this
       (about-to-be-discarded) call's touched set -- it is only reset at the
       top of the *next* target_prepare, after this runs. */
    for (int k=0;k<s->touched_count;k++) {
        int g=s->touched_list[k];
        memcpy(s->parameters[g],s->accepted_parameters[g],sizeof(s->parameters[g]));
        memcpy(s->initial[g],s->accepted_initial[g],sizeof(s->initial[g]));
        /* Revert a rejected group's candidate totals before later proposals
           can use them. Wide commits may copy the full candidate array. */
        s->candidate_group_sum[g]=s->accepted_group_sum[g];
        s->candidate_group_correction[g]=s->accepted_group_correction[g];
    }
    /* Revert only the hierarchy node positions changed by this proposal. */
    /* TARGET_DISCARD_EXTRA */
    s->pending=0;
}
static int target_prepare(KinedymTarget *s, const double *q, double *parts) {
    (void)s;
    /* TARGET_BODY */
    return 0;
}
static int target_evaluate_candidate(void *pointer, const double *q,
    unsigned long version,
    double *parts, long *work, unsigned long *token, char *error, int error_length) {
    KinedymTarget *s=pointer;
    /* N4 stages A-F: unlike the original always-recompute-everything design,
       skipping untouched groups/positions requires every touched candidate
       to be explicitly resolved (committed or discarded) before the
       invariant it depends on ("untouched already equals accepted") holds
       again. CompiledTarget.replay() (used throughout the numerical
       validation tooling, e.g. audit_route/compare_external) calls evaluate()
       repeatedly without ever calling commit or discard, relying only on
       this reset -- implicitly abandon any unresolved pending candidate the
       same way an explicit discard would, rather than silently trusting
       stale touched-but-unresolved state. */
    if (s->pending) kinedym_target_discard(s);
    memset(work,0,12*sizeof(long));
    for (int i=0;i<4;i++) parts[i]=0;
    if (version!=s->version) return -1;
    for (int i=0;i<TQ;i++) if (!isfinite(q[i])) { parts[0]=-INFINITY; return 1; }
    /* N4 stage F: stash q so kinedym_target_commit (which does not receive q)
       can later update accepted_q; target_prepare's touched checks compare
       the incoming q directly against accepted_q, not this candidate copy. */
    memcpy(s->candidate_q,q,sizeof(s->candidate_q));
    int status=target_prepare(s,q,parts);
    if (status) return status;
    /* N4 continuation Stage 2: a noise-site change affects every group's
       likelihood term (dirty[g][*]) even though it never touches any
       hierarchy node or physical parameter -- target_prepare's own
       touched_list (built above, unaffected by noise) correctly excludes
       these groups from re-solving, but the changed/dirty bookkeeping below
       and the reduction loop both need every group in scope when this
       happens. Extending touched_list here (after target_prepare already
       used its un-extended form) makes both loops below -- and the *next*
       call's touched[]/changed[]/dirty[] clearing, which walks this same
       list -- correctly cover every group, at the same O(TG) cost this rare
       case already had before this change. */
    int any_noise_changed=0;
    for (int o=0;o<TL;o++) any_noise_changed |=
        s->noise[o][0]!=s->accepted_noise[o][0]
        || s->noise[o][1]!=s->accepted_noise[o][1];
    if (any_noise_changed) for (int g=0;g<TG;g++)
        if (!s->touched[g]) { s->touched[g]=1; s->touched_list[s->touched_count++]=g; }
    for (int touched_k=0; touched_k<s->touched_count; touched_k++) {
        int g=s->touched_list[touched_k];
        /* N4 stages B/C: an untouched group's parameters[g]/initial[g] are
           guaranteed to already equal accepted_parameters[g]/accepted_initial[g]
           (target_prepare skipped recomputing them, and kinedym_target_discard
           reverts any group a rejected proposal touched), so a group outside
           touched_list has changed=false without the TP+TS comparison. Every
           entry here is by definition touched (or noise-extended above);
           touched_over_approx stays a live diagnostic for the ones that turn
           out unchanged anyway. See
           docs/developer/native_solver_acceleration_n4_plan.md, Stage A's
           validation for why this is trusted rather than re-verified here. */
        int changed=!s->accepted;
        for (int p=0;p<TP;p++)
            changed |= s->parameters[g][p]!=s->accepted_parameters[g][p];
        for (int p=0;p<TS;p++)
            changed |= s->initial[g][p]!=s->accepted_initial[g][p];
        if (!changed) s->touched_over_approx++;
        s->changed[g]=changed;
        for (int o=0;o<TL;o++) s->dirty[g][o]=changed || !s->accepted ||
            s->noise[o][0]!=s->accepted_noise[o][0] ||
            s->noise[o][1]!=s->accepted_noise[o][1];
        if (!changed) continue;
        if (!s->contexts[g]) status=kinedym_context_create_vector_atol(
            s->initial[g],s->parameters[g],
            TARGET_RTOL,target_atol,TS,TARGET_STEPS,TARGET_HMAX,
            &s->contexts[g],error,error_length);
        else status=kinedym_context_reinit(s->contexts[g],s->initial[g],
            s->parameters[g],error,error_length);
        if (status) return status;
        work[8]++;
        int e=target_event_offsets[g], n=target_event_offsets[g+1]-e;
        if (n) {
            status=kinedym_context_set_events(s->contexts[g],target_event_times+e,
                target_event_indices+e,target_event_ops+e,target_event_values+e,n,error,error_length);
            if (status) return status;
        }
        work[6]++;
        status=kinedym_context_solve(s->contexts[g],target_times+target_offsets[g],
            target_offsets[g+1]-target_offsets[g],s->candidate_predictions[g],error,error_length);
        if (status && status!=-4) return status;
        long count[6]={0};
        int counter_status=kinedym_context_counters(s->contexts[g],&count[0],&count[1],
            &count[2],&count[3],&count[4],&count[5]);
        for (int i=0;i<6;i++) work[i]+=count[i];
        if (counter_status) return counter_status;
        if (status) { if (status==-4) work[7]++; return status; }
    }
    /* N4 continuation Stage 3: parts[3]'s grand total is now an incremental
       delta on the persisted accepted_sum/accepted_correction, mirroring
       Stage F's parts[2] pattern (parts[2] += new - old, seeded from
       accepted_parts2) -- except parts[3] uses full two-term Kahan
       compensation, not a plain running sum, so removing a group's old
       contribution and adding its new one are each done as their own
       kahan_add call (subtracting via Kahan is adding the negation; the
       compensation formula does not care about sign). Only touched_list
       groups are visited -- untouched groups' contributions are already
       exactly reflected in accepted_sum/accepted_correction, so they need
       no delta at all, not even a zero one. any_noise_changed's touched_list
       extension (above) makes every group visited when noise changed,
       matching the previous full O(TG) behavior for that case exactly. See
       docs/developer/native_solver_acceleration_n4_sparse_touched_list_plan.md,
       Stage 3, for the numerical validation this needed. */
    double sum=s->accepted_sum, correction=s->accepted_correction;
    for (int touched_k=0; touched_k<s->touched_count; touched_k++) {
        int g=s->touched_list[touched_k];
        if (!(s->changed[g] || any_noise_changed)) continue;
        kahan_add(&sum, &correction, -s->accepted_group_sum[g]);
        kahan_add(&sum, &correction, -s->accepted_group_correction[g]);
        double gsum=0, gcorrection=0;
        int begin=target_group_obs_offsets[g], end=target_group_obs_offsets[g+1];
        for (int k=begin; k<end; k++) {
            int i=target_group_obs_indices[k], o=target_obs_output[i];
            double value=s->accepted_pointwise[i];
            if (s->dirty[g][o]) {
                double *prediction=s->changed[g] ?
                    s->candidate_predictions[g] : s->accepted_predictions[g];
                double expected=
                    prediction[target_obs_time[i]*TO+target_output_column[o]];
                double sigma=s->noise[o][0], observed=target_observed[i];
                double scale=sigma;
                if (!isfinite(expected)) return 2;
                if (target_kind[o]==1) scale=sigma*fabs(expected);
                if (target_kind[o]==2) scale=sigma+s->noise[o][1]*fabs(expected);
                if (!(scale>0) || !isfinite(scale)) return 2;
                if (target_kind[o]==3) {
                    if (!(expected>0) || !(observed>0)) return 2;
                    double ratio=observed/expected, scaled_ratio=sigma*ratio;
                    double z=log(ratio)/sigma;
                    value=-0.5*z*z-log(scaled_ratio)-0.9189385332046727-log(expected);
                    /* Recover the density when the ratio loses precision or range. */
                    if (!isnormal(ratio) || !isnormal(scaled_ratio)
                            || !isfinite(value)) {
                        z=(log(observed)-log(expected))/sigma;
                        value=-0.5*z*z-log(sigma)-0.9189385332046727-log(observed);
                    }
                } else {
                    double z=(observed-expected)/scale;
                    value=-0.5*z*z-0.9189385332046727-log(scale);
                }
                work[9]++;
                if (!isfinite(value)) return 2;
                s->candidate_pointwise[i]=value;
            }
            double next=gsum+value;
            gcorrection +=
                fabs(gsum)>=fabs(value) ? (gsum-next)+value : (value-next)+gsum;
            gsum=next;
        }
        s->candidate_group_sum[g]=gsum;
        s->candidate_group_correction[g]=gcorrection;
        kahan_add(&sum, &correction, gsum);
        kahan_add(&sum, &correction, gcorrection);
    }
    for (int touched_k=0; touched_k<s->touched_count; touched_k++)
        for (int o=0;o<TL;o++) if (s->dirty[s->touched_list[touched_k]][o]) work[10]++;
    work[11]=1;
    parts[3]=sum+correction;
    if (!isfinite(parts[3])) return 2;
    /* N4 continuation Stage 3: stash the incremental grand total so
       kinedym_target_commit can persist it into accepted_sum/
       accepted_correction; a discarded proposal simply never commits these,
       matching accepted_parts2/accepted_q's existing pattern. */
    s->candidate_sum=sum;
    s->candidate_correction=correction;
    s->pending=1; *token=++s->token;
    return 0;
}
int kinedym_target_evaluate(void *pointer, const double *q, unsigned long version,
    double *parts, long *work, unsigned long *token, char *error, int error_length) {
    int status=target_evaluate_candidate(pointer,q,version,parts,work,token,
        error,error_length);
    /* A failed candidate may already have modified hierarchy terms or some
       group buffers, even though it never became a committable pending
       candidate. Roll it back before any subsequent evaluate/replay call. */
    if (status) kinedym_target_discard(pointer);
    return status;
}
int kinedym_target_commit(void *pointer, unsigned long token, unsigned long version) {
    KinedymTarget *s=pointer;
    if (!s->pending || token!=s->token || version!=s->version) return -1;
    int any_noise_changed=0;
    for (int o=0;o<TL;o++) any_noise_changed |=
        s->noise[o][0]!=s->accepted_noise[o][0]
        || s->noise[o][1]!=s->accepted_noise[o][1];
    /* N4 continuation Stage 2: touched_list is exact (evaluate() extends it
       to all TG whenever any_noise_changed, so it already covers everything
       the old 0..TG-1 range did); a touched-but-unchanged (over-approximated)
       entry's changed[g] check below still correctly skips it. */
    for (int touched_k=0; touched_k<s->touched_count; touched_k++) {
        int g=s->touched_list[touched_k];
        if (!s->changed[g]) continue;
        double *swap=s->accepted_predictions[g];
        s->accepted_predictions[g]=s->candidate_predictions[g];
        s->candidate_predictions[g]=swap;
        memcpy(s->accepted_parameters[g],s->parameters[g],TP*sizeof(double));
        memcpy(s->accepted_initial[g],s->initial[g],TS*sizeof(double));
    }
    /* N4: only the groups kinedym_target_evaluate actually recomputed (same
       condition) can have a dirty observation; restrict the pointwise copy
       to their own observation indices instead of scanning all TN. */
    for (int touched_k=0; touched_k<s->touched_count; touched_k++) {
        int g=s->touched_list[touched_k];
        if (!(s->changed[g] || any_noise_changed)) continue;
        for (int k=target_group_obs_offsets[g]; k<target_group_obs_offsets[g+1]; k++) {
            int i=target_group_obs_indices[k];
            if (s->dirty[g][target_obs_output[i]])
                s->accepted_pointwise[i]=s->candidate_pointwise[i];
        }
    }
    if (s->touched_count < TG/4) {
        for (int k=0;k<s->touched_count;k++) {
            int g=s->touched_list[k];
            s->accepted_group_sum[g]=s->candidate_group_sum[g];
            s->accepted_group_correction[g]=s->candidate_group_correction[g];
        }
    } else {
        memcpy(s->accepted_group_sum,s->candidate_group_sum,
            sizeof(s->accepted_group_sum));
        memcpy(s->accepted_group_correction,s->candidate_group_correction,
            sizeof(s->accepted_group_correction));
    }
    memcpy(s->accepted_noise,s->noise,sizeof(s->noise));
    memcpy(s->accepted_q,s->candidate_q,sizeof(s->accepted_q));
    s->accepted_parts2=s->candidate_parts2;
    s->accepted_sum=s->candidate_sum;
    s->accepted_correction=s->candidate_correction;
    /* TARGET_COMMIT_EXTRA */
    s->accepted=1; s->pending=0; s->version++;
    return 0;
}
int kinedym_target_touched_diagnostics(void *pointer, long *over_approx) {
    KinedymTarget *s=pointer;
    if (!s || !over_approx) return -1;
    *over_approx=s->touched_over_approx;
    return 0;
}
int kinedym_target_values(void *pointer, int pending,
    double *pointwise, double *predictions) {
    KinedymTarget *s=pointer;
    if (pending ? !s->pending : !s->accepted) return -1;
    if (pointwise) for (int i=0;i<TN;i++) pointwise[i]=
        pending && s->dirty[target_obs_group[i]][target_obs_output[i]] ?
        s->candidate_pointwise[i] : s->accepted_pointwise[i];
    if (predictions) for (int g=0;g<TG;g++) {
        double *source=pending && s->changed[g] ?
            s->candidate_predictions[g] : s->accepted_predictions[g];
        memcpy(predictions+target_offsets[g]*TO,source,
            (target_offsets[g+1]-target_offsets[g])*TO*sizeof(double));
    }
    return 0;
}
"""
