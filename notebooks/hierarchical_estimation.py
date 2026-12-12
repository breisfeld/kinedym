import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")

with app.setup:
    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        import pathlib as _pathlib
        from types import ModuleType as _ModuleType

        from kinedym import (
            Diagnostic as _Diagnostic,
        )
        from kinedym import (
            HierarchicalEstimateResult as _HierarchicalEstimateResult,
        )
        from kinedym.ir import (
            EstimationTaskIR as _EstimationTaskIR,
        )
        from kinedym.ir import (
            ModelIR as _ModelIR,
        )
        from kinedym.ir import (
            ScenarioTaskIR as _ScenarioTaskIR,
        )


@app.cell
def _() -> "tuple[_ModuleType, _ModuleType, _ModuleType]":
    import pathlib

    import marimo as mo
    import numpy as np

    return mo, np, pathlib


@app.cell
def _(
    mo: "_ModuleType",
) -> tuple[marimo.ui.slider, marimo.ui.run_button, marimo.ui.slider]:
    draws = mo.ui.slider(100, 1000, value=300, step=100, label="Posterior draws")
    tune = mo.ui.slider(100, 1000, value=300, step=100, label="Warmup draws")
    run = mo.ui.run_button(label="Run hierarchical NUTS")
    mo.vstack(
        [
            mo.md("# Hierarchical (Multi-Level) Bayesian Estimation"),
            mo.md(
                "Estimate a per-individual elimination rate `k` shared through "
                "a `population -> study -> individual` hierarchy declared with "
                "the DSL's `hierarchical { }` block, on synthetic data "
                "generated from known population/study/individual values so "
                "the posterior's partial pooling (shrinkage) can be checked "
                "against ground truth and separate individual fits. The "
                "short default chains are for exploration; inspect sampler "
                "diagnostics before interpreting the estimates."
            ),
            mo.hstack([draws, tune, run]),
        ]
    )
    return draws, run, tune


@app.cell
def _(
    np: "_ModuleType", pathlib: "_ModuleType"
) -> tuple[
    "_pathlib.Path",
    dict[str, list[tuple[float, float]]],
    float,
    float,
    float,
    dict[str, float],
    dict[str, float],
]:
    import tempfile

    _rng = np.random.default_rng(20260930)
    population_k = 0.2
    omega_study_true = 0.25
    omega_individual_true = 0.15
    observation_times = (1.0, 2.0, 4.0, 8.0, 12.0, 24.0)
    noise_sd = 3.0
    initial_amount = 100.0

    lines = ["time,y,study,individual"]
    observations_by_individual: dict[str, list[tuple[float, float]]] = {}
    true_study_k = {}
    true_individual_k = {}
    for study_index in range(3):
        study_label = f"study{study_index}"
        study_k = population_k * float(np.exp(_rng.normal(0.0, omega_study_true)))
        true_study_k[study_label] = study_k
        for subject_index in range(3):
            individual_label = f"{study_label}-subj{subject_index}"
            subject_k = study_k * float(np.exp(_rng.normal(0.0, omega_individual_true)))
            true_individual_k[individual_label] = subject_k
            observations_by_individual[individual_label] = []
            for time in observation_times:
                amount = initial_amount * np.exp(-subject_k * time)
                observed = float(amount + _rng.normal(0.0, noise_sd))
                observations_by_individual[individual_label].append((time, observed))
                lines.append(f"{time},{observed},{study_label},{individual_label}")

    data_root = pathlib.Path(tempfile.mkdtemp(prefix="kinedym_hierarchical_demo_"))
    (data_root / "hierarchy.csv").write_text("\n".join(lines) + "\n")
    return (
        data_root,
        observations_by_individual,
        omega_individual_true,
        omega_study_true,
        population_k,
        true_study_k,
        true_individual_k,
    )


@app.cell
def _(
    np: "_ModuleType",
    observations_by_individual: dict[str, list[tuple[float, float]]],
) -> tuple[dict[str, float]]:
    # Separate least-squares fits provide a no-pooling comparison.
    candidates = np.linspace(0.01, 0.8, 4000)
    independent_k = {}
    for _label, observations in observations_by_individual.items():
        _times, amounts = np.asarray(observations).T
        _predictions = 100.0 * np.exp(-candidates[:, None] * _times[None, :])
        squared_error = np.sum((_predictions - amounts[None, :]) ** 2, axis=1)
        independent_k[_label] = float(candidates[np.argmin(squared_error)])
    return (independent_k,)


@app.cell
def _(
    data_root: "_pathlib.Path",
    draws: marimo.ui.slider,
    tune: marimo.ui.slider,
) -> tuple[
    list["_Diagnostic"],
    "_EstimationTaskIR | None",
    "_ModelIR | None",
    "_ScenarioTaskIR | None",
    str,
]:
    from kinedym.checker import check_document as _check_document
    from kinedym.compiler import build_program_ir as _build_program_ir
    from kinedym.lexer.scanner import lex as _lex
    from kinedym.parser import parse_tokens as _parse_tokens
    from kinedym.source import SourceFile as _SourceFile

    source_text = f"""
model HierarchicalDecay {{
  time_unit = [h]
  param k [1/h] = 0.2
  state amount [mg] = 100

  d(amount)/dt = -k * amount
  output amount
}}

scenario DecayAnalysis for HierarchicalDecay {{
  times = every 1 [h] until 24 [h]
  report amount
  metrics {{
    exposure = auc(amount)
    terminal_rate = elimination_rate_constant(amount)
    terminal_half_life = half_life(amount)
  }}
}}

estimation PopFit for HierarchicalDecay {{
  data {{
    source "hierarchy.csv" {{
      time = "time" [h]
      observe amount = "y" [mg]
      id study = "study"
      id individual = "individual"
    }}
  }}
  latent {{
    omega_k_study [unitless]
    omega_k_individual [unitless]
  }}
  priors {{
    k ~ lognormal(gm = 0.2, sdlog = 0.5)
    omega_k_study ~ halfnormal(sd = 0.4)
    omega_k_individual ~ halfnormal(sd = 0.4)
  }}
  likelihood {{ noise = 3.0 }}
  hierarchical {{
    nested study -> individual
    k {{
      study ~ lognormal(gm = parent(k), sdlog = population(omega_k_study))
      individual ~ lognormal(gm = parent(k), sdlog = population(omega_k_individual))
    }}
  }}
  sampler = nuts(chains = 2, draws = {int(draws.value)},
                 tune = {int(tune.value)}, target_accept_prob = 0.97,
                 dense_mass = true, seed = 20260930)
}}
"""
    source = _SourceFile(filename="hierarchical_decay.kdym", text=source_text)
    lex_result = _lex(source)
    parse_result = _parse_tokens(lex_result.value) if lex_result.value else None
    check_result = (
        _check_document(parse_result.value)
        if parse_result is not None and parse_result.value is not None
        else None
    )
    build_result = (
        _build_program_ir(parse_result.value)
        if parse_result is not None and parse_result.value is not None
        else None
    )
    program = build_result.value if build_result is not None else None
    diagnostics = list(lex_result.diagnostics)
    if parse_result is not None:
        diagnostics.extend(parse_result.diagnostics)
    if check_result is not None:
        diagnostics.extend(check_result.diagnostics)
    if build_result is not None:
        diagnostics.extend(build_result.diagnostics)
    model = program.models[0] if program is not None and program.models else None
    task = (
        program.estimation_tasks[0]
        if program is not None and program.estimation_tasks
        else None
    )
    scenario = (
        program.scenario_tasks[0]
        if program is not None and program.scenario_tasks
        else None
    )
    return diagnostics, task, model, scenario, source_text


@app.cell
def _(diagnostics: "list[_Diagnostic]", mo: "_ModuleType", source_text: str) -> None:
    if diagnostics:
        rendered = "\n".join(diagnostic.render() for diagnostic in diagnostics)
        _status = mo.callout(mo.md(f"```text\n{rendered}\n```"), kind="danger")
    else:
        _status = mo.callout("Model and estimation task check clean.", kind="success")
    mo.vstack(
        [
            mo.md("## DSL Source"),
            mo.md(
                "The latent `omega_k_*` values are standard deviations on "
                "the log scale. Their `population(...)` values control the "
                "study and individual log-normal effects."
            ),
            mo.md(f"```text\n{source_text}\n```"),
            _status,
        ]
    )
    return


@app.cell
def _(
    data_root: "_pathlib.Path",
    diagnostics: "list[_Diagnostic]",
    mo: "_ModuleType",
    model: "_ModelIR | None",
    task: "_EstimationTaskIR | None",
) -> None:
    from kinedym.hierarchical import (
        load_hierarchical_dataset as _load_hierarchical_dataset,
    )
    from kinedym.visualization import hierarchy_diagram as _hierarchy_diagram

    if diagnostics or model is None or task is None:
        _diagram = mo.md("No checked hierarchy is available.")
    else:
        _dataset = _load_hierarchical_dataset(task, model, data_root=data_root)
        _diagram = mo.mermaid(_hierarchy_diagram(task, dataset=_dataset))
    mo.vstack([mo.md("## Hierarchy Graph"), _diagram])
    return


@app.cell
def _(
    independent_k: dict[str, float],
    mo: "_ModuleType",
    omega_individual_true: float,
    omega_study_true: float,
    true_individual_k: dict[str, float],
    true_study_k: dict[str, float],
    population_k: float,
) -> None:
    _rows = [{"level": "population", "group": "-", "true_k": round(population_k, 4)}]
    _rows.extend(
        {"level": "study", "group": _label, "true_k": round(value, 4)}
        for _label, value in true_study_k.items()
    )
    _rows.extend(
        {"level": "individual", "group": _label, "true_k": round(value, 4)}
        for _label, value in true_individual_k.items()
    )
    _rows.extend(
        {"level": "variability", "group": name, "true_k": value}
        for name, value in (
            ("omega_k_study", omega_study_true),
            ("omega_k_individual", omega_individual_true),
        )
    )
    raw_rows = [
        {
            "individual": _label,
            "true_k": round(true_individual_k[_label], 4),
            "independent_fit_k": round(value, 4),
        }
        for _label, value in independent_k.items()
    ]
    mo.vstack(
        [
            mo.md("## Ground Truth"),
            mo.md(
                "Synthetic data generated from these true `k` values -- 3 "
                "studies of 3 individuals each, each level's spread drawn "
                "from the same log-normal random-effect structure the DSL's "
                "`hierarchical { }` block above declares. The independent "
                "fits use only each individual's six observations."
            ),
            mo.ui.table(_rows),
            mo.ui.table(raw_rows),
        ]
    )
    return


@app.cell
def _(
    data_root: "_pathlib.Path",
    diagnostics: "list[_Diagnostic]",
    model: "_ModelIR | None",
    mo: "_ModuleType",
    run: marimo.ui.run_button,
    task: "_EstimationTaskIR | None",
) -> "tuple[_HierarchicalEstimateResult | None]":
    from kinedym.analysis import (
        optional_package_available as _optional_package_available,
    )
    from kinedym.hierarchical import (
        estimate_task_parameters as _estimate_task_parameters,
    )

    result = None
    if diagnostics:
        _status = mo.callout(
            "Fix the DSL diagnostics above before running.", kind="danger"
        )
    elif not run.value:
        _status = mo.md("Press **Run hierarchical NUTS** to fit the model.")
    elif not _optional_package_available("mici"):
        _status = mo.callout(
            "Mici is not installed; reinstall Kinedym's core dependencies.",
            kind="warn",
        )
    else:
        assert model is not None
        assert task is not None
        result = _estimate_task_parameters(task, model, data_root=data_root)
        pooled_draws = result.population[0].samples.shape[0]
        _status = mo.callout(
            f"Completed · {result.inference_qualification.label.lower()}. "
            f"{result.divergences or 0} divergence(s) across "
            f"{pooled_draws} pooled draws.",
            kind="success" if result.inference_qualified is True else "warn",
        )
    _status  # noqa: B018
    return (result,)


@app.cell
def _(
    mo: "_ModuleType",
    omega_individual_true: float,
    omega_study_true: float,
    population_k: float,
    result: "_HierarchicalEstimateResult | None",
) -> None:
    if result is None:
        _summary = mo.md("")
    else:
        truths = {
            "k": population_k,
            "omega_k_study": omega_study_true,
            "omega_k_individual": omega_individual_true,
        }
        _rows = [
            {
                "quantity": f"{posterior.parameter} (population)",
                "true_value": round(truths[posterior.parameter], 4),
                "posterior_mean": round(posterior.posterior_mean, 4),
                "ci_95_low": round(posterior.credible_interval[0], 4),
                "ci_95_high": round(posterior.credible_interval[1], 4),
            }
            for posterior in result.population
        ]
        _rows.extend(
            {
                "quantity": f"omega_{posterior.parameter}_{posterior.level}",
                "true_value": round(
                    truths[f"omega_{posterior.parameter}_{posterior.level}"], 4
                ),
                "posterior_mean": round(posterior.posterior_mean, 4),
                "ci_95_low": round(posterior.credible_interval[0], 4),
                "ci_95_high": round(posterior.credible_interval[1], 4),
            }
            for posterior in result.omega
        )
        max_r_hat = max(result.r_hat.values()) if result.r_hat else float("nan")
        min_ess = min(result.ess.values()) if result.ess else float("nan")
        _reasons = (
            "\n\n" + "\n".join(f"- {reason}" for reason in result.health.reasons)
            if result.health is not None and result.health.reasons
            else ""
        )
        _summary = mo.vstack(
            [
                mo.md(
                    f"## Posterior Summary\n"
                    f"True population `k` = {population_k:.4f}. Worst-case "
                    f"R-hat across sampled coordinates was {max_r_hat:.4f}. "
                    f"The smallest bulk ESS was {min_ess:.0f}.{_reasons}"
                ),
                mo.ui.table(_rows),
            ]
        )
    _summary  # noqa: B018
    return


@app.cell
def _(
    independent_k: dict[str, float],
    mo: "_ModuleType",
    result: "_HierarchicalEstimateResult | None",
    true_individual_k: dict[str, float],
    true_study_k: dict[str, float],
) -> None:
    if result is None:
        _display = mo.md("")
    else:
        _rows: list[dict[str, str | int | float | None]] = []
        for _node in result.nodes:
            truth_source = (
                true_study_k if _node.factor == "study" else true_individual_k
            )
            truth = truth_source.get(_node.label or "")
            _rows.append(
                {
                    "factor": _node.factor,
                    "group": _node.label if _node.label is not None else _node.group,
                    "true_k": round(truth, 4) if truth is not None else None,
                    "independent_fit_k": (
                        round(independent_k[_node.label], 4)
                        if _node.factor == "individual" and _node.label in independent_k
                        else None
                    ),
                    "posterior_mean_k": round(float(_node.samples.mean()), 4),
                }
            )
        _display = mo.vstack(
            [
                mo.md(
                    "## Per-Group Shrinkage\n"
                    "Compare each individual posterior mean with its separate "
                    "least-squares fit. Partial pooling shares information "
                    "through the study and population; estimates need not "
                    "fall strictly between a separate fit and the population mean."
                ),
                mo.ui.table(_rows),
            ]
        )
    _display  # noqa: B018
    return


@app.cell
def _(
    mo: "_ModuleType",
    model: "_ModelIR | None",
    np: "_ModuleType",
    result: "_HierarchicalEstimateResult | None",
    scenario: "_ScenarioTaskIR | None",
) -> None:
    from kinedym.analysis_metrics import metric_results_table as _metric_results_table
    from kinedym.analysis_metrics import run_scenario_task as _run_scenario_task
    from kinedym.backends import solve_model as _solve_model

    if result is None or model is None or scenario is None:
        _analysis = mo.md("")
    else:
        population = next(item for item in result.population if item.parameter == "k")
        subjects = [_node for _node in result.nodes if _node.factor == "individual"]
        selected = [
            ("population", float(population.samples.mean())),
            *[(str(node.label), float(node.samples.mean())) for node in subjects[::3]],
        ]
        _rows: list[dict[str, str | float | None]] = []
        for group, k_value in selected:
            solution = _solve_model(
                model, np.linspace(0.0, 24.0, 241), parameters={"k": k_value}
            )
            analysis = _run_scenario_task(
                model, scenario, solution, parameters={"k": k_value}
            )
            _rows.extend(
                {"group": group, **metric} for metric in _metric_results_table(analysis)
            )
        _analysis = mo.vstack(
            [
                mo.md(
                    "## Pharmacokinetic Analysis\n"
                    "Kinedym's `run_scenario_task` evaluates exposure, terminal "
                    "elimination rate, and half-life at the fitted population "
                    "rate and one individual from each study."
                ),
                mo.ui.table(_rows),
            ]
        )
    _analysis  # noqa: B018
    return


@app.cell
def _(
    mo: "_ModuleType",
    np: "_ModuleType",
    observations_by_individual: dict[str, list[tuple[float, float]]],
    result: "_HierarchicalEstimateResult | None",
) -> None:
    from kinedym.analysis import (
        optional_package_available as _optional_package_available,
    )
    from kinedym.visualization import (
        plot_estimation_diagnostics as _plot_estimation_diagnostics,
    )
    from kinedym.visualization import (
        plot_posterior_predictive as _plot_posterior_predictive,
    )

    if result is None:
        _visuals = mo.md("")
    elif not _optional_package_available("matplotlib"):
        _visuals = mo.callout(
            "Install matplotlib to display posterior diagnostics.", kind="warn"
        )
    else:
        _node = next(_node for _node in result.nodes if _node.factor == "individual")
        _label = str(_node.label)
        _times = np.linspace(0.0, 24.0, 121)
        samples = np.asarray(_node.samples)
        chosen = samples[:: max(1, len(samples) // 200)]
        expected = 100.0 * np.exp(-chosen[:, None] * _times[None, :])
        _rng = np.random.default_rng(20260930)
        _predictions = expected + _rng.normal(0.0, 3.0, expected.shape)
        observed_times, observed_values = np.asarray(
            observations_by_individual[_label]
        ).T
        predictive_axis = _plot_posterior_predictive(
            _times,
            _predictions,
            observed=(observed_times, observed_values),
            time_unit="h",
            value_label="amount [mg]",
        )
        diagnostic_figure, _axes = _plot_estimation_diagnostics(
            result, parameters=["k"]
        )
        _visuals = mo.vstack(
            [
                mo.md(
                    f"## Model Checks for {_label}\n"
                    "The predictive band includes both parameter uncertainty "
                    "and the declared observation noise. The chain traces "
                    "show whether the population rate mixed adequately."
                ),
                predictive_axis.figure,
                diagnostic_figure,
            ]
        )
    _visuals  # noqa: B018
    return


@app.cell
def _(
    independent_k: dict[str, float],
    mo: "_ModuleType",
    result: "_HierarchicalEstimateResult | None",
    true_individual_k: dict[str, float],
    true_study_k: dict[str, float],
) -> None:
    from kinedym.analysis import (
        optional_package_available as _optional_package_available,
    )
    from kinedym.visualization import (
        plot_hierarchical_shrinkage as _plot_hierarchical_shrinkage,
    )

    if result is None:
        _plot = mo.md("")
    elif not _optional_package_available("matplotlib"):
        _plot = mo.callout(
            "Install the optional matplotlib package to display the shrinkage plot.",
            kind="warn",
        )
    else:
        reference = {
            **{("study", _label): value for _label, value in true_study_k.items()},
            **{
                ("individual", _label): value
                for _label, value in true_individual_k.items()
            },
        }
        separate = {
            ("individual", _label): value for _label, value in independent_k.items()
        }
        axis = _plot_hierarchical_shrinkage(
            result, parameter="k", reference=reference, independent=separate
        )
        axis.set_xlabel("k [1/h]")
        _plot = mo.vstack([mo.md("## Shrinkage Plot"), axis.figure])
    _plot  # noqa: B018
    return


if __name__ == "__main__":
    app.run()
