import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")

with app.setup:
    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        import pathlib as _pathlib
        from types import ModuleType as _ModuleType

        import numpy as _np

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
            ProgramIR as _ProgramIR,
        )


@app.cell
def _() -> "tuple[_ModuleType, _ModuleType, _ModuleType, _ModuleType]":
    import json
    import pathlib

    import marimo as mo
    import numpy as np

    return json, mo, np, pathlib


@app.cell
def _(
    pathlib: "_ModuleType",
) -> tuple[
    list["_Diagnostic"],
    "_EstimationTaskIR | None",
    "_ModelIR | None",
    "_pathlib.Path",
    "_ProgramIR | None",
    str,
]:
    from kinedym.compiler import compile_source as _compile_source
    from kinedym.source import SourceFile as _SourceFile

    _repository_root = pathlib.Path(__file__).resolve().parents[1]
    model_path = (
        _repository_root / "examples" / "dsl" / "21_estimable_complex_pbpk.kdym"
    )
    source_text = model_path.read_text(encoding="utf-8")
    source = _SourceFile(filename=str(model_path), text=source_text)
    build_result = _compile_source(source)
    program = build_result.value
    model = program.models[0] if program is not None else None
    estimation_task = (
        program.estimation_tasks[0]
        if program is not None and program.estimation_tasks
        else None
    )
    diagnostics = list(build_result.diagnostics)
    return diagnostics, estimation_task, model, model_path, program, source_text


@app.cell
def _(
    diagnostics: "list[_Diagnostic]",
    estimation_task: "_EstimationTaskIR | None",
    json: "_ModuleType",
    mo: "_ModuleType",
    model: "_ModelIR | None",
    program: "_ProgramIR | None",
    source_text: str,
) -> None:
    if diagnostics:
        diagnostic_text = "\n".join(diagnostic.render() for diagnostic in diagnostics)
        _display = mo.callout(mo.md(f"```text\n{diagnostic_text}\n```"), kind="danger")
    elif model is None or program is None or estimation_task is None:
        _display = mo.callout("The model could not be built.", kind="danger")
    else:
        _display = mo.vstack(
            [
                mo.md(f"# Complex PBPK Parameter Estimation: `{model.name}`"),
                mo.md(
                    "Jointly estimate the hepatic elimination rate `k` and oral "
                    "absorption rate `ka` from noisy blood-concentration data. "
                    "The model declares flow-limited liver exchange, separate "
                    "vascular and tissue pools for fat, and a saturable "
                    "transporter between them. Repeated doses enter the oral depot."
                ),
                mo.md("## Model DSL"),
                mo.md(f"```text\n{source_text}\n```"),
                mo.md("## Intermediate Representation"),
                mo.md(f"```json\n{json.dumps(program.to_json(), indent=2)}\n```"),
            ]
        )
    _display  # noqa: B018
    return


@app.cell
def _(
    mo: "_ModuleType",
) -> tuple[marimo.ui.slider, marimo.ui.run_button, marimo.ui.slider]:
    draws = mo.ui.slider(10, 500, value=25, step=25, label="Posterior draws")
    tune = mo.ui.slider(10, 500, value=25, step=25, label="Warmup draws")
    run = mo.ui.run_button(label="Run two-parameter estimation")
    mo.vstack(
        [
            mo.md("## Estimation Controls"),
            mo.md(
                "The priors and sampler configuration are read from the "
                "compiled estimation task declared in the model DSL."
            ),
            mo.hstack([draws, tune, run]),
        ]
    )
    return draws, run, tune


@app.cell
def _(
    model: "_ModelIR | None", np: "_ModuleType"
) -> (
    "tuple[int, float, _np.ndarray, float, _np.ndarray, _np.ndarray, dict[str, float]]"
):
    from kinedym.backends import solve_model as _solve_model
    from kinedym.backends import state_vector_order as _state_vector_order

    assert model is not None, "The complex PBPK model could not be compiled."
    true_parameters = {"k": 0.08, "ka": 0.8}
    # Keep the inference grid compact; posterior predictions below still use
    # the complete 72-hour study horizon.
    observation_times = np.linspace(0.0, 24.0, 13)
    blood_index = _state_vector_order(model).index("blood.amount")
    blood_volume = 0.07 * 70.0
    baseline = _solve_model(model, observation_times, parameters=true_parameters)
    exact_concentration = baseline.values[:, blood_index] / blood_volume
    observation_sigma = 0.03
    rng = np.random.default_rng(20260902)
    observations = exact_concentration + rng.normal(
        0.0, observation_sigma, size=exact_concentration.shape
    )
    return (
        blood_index,
        blood_volume,
        exact_concentration,
        observation_sigma,
        observation_times,
        observations,
        true_parameters,
    )


@app.cell
def _(
    mo: "_ModuleType",
    observation_times: "_np.ndarray",
    observations: "_np.ndarray",
    true_parameters: dict[str, float],
) -> None:
    from kinedym.analysis import (
        optional_package_available as _optional_package_available,
    )
    from kinedym.visualization import plot_time_series as _plot_time_series

    if not _optional_package_available("matplotlib"):
        _display = mo.callout(
            "Install matplotlib to display the diagnostic plots.", kind="warn"
        )
    else:
        _axis = _plot_time_series(
            [],
            comparison={"synthetic observations": (observation_times, observations)},
            time_unit="h",
            value_label="blood concentration [mg/L]",
            title="Synthetic blood-concentration observations",
        )
        _display = mo.vstack(
            [
                mo.md(
                    "## Data\n"
                    f"True parameters: `k = {true_parameters['k']} 1/h`, "
                    f"`ka = {true_parameters['ka']} 1/h`."
                ),
                _axis.figure,
            ]
        )
    _display  # noqa: B018
    return


@app.cell
def _(
    draws: marimo.ui.slider,
    estimation_task: "_EstimationTaskIR | None",
    model: "_ModelIR | None",
    mo: "_ModuleType",
    np: "_ModuleType",
    observation_times: "_np.ndarray",
    observations: "_np.ndarray",
    pathlib: "_ModuleType",
    run: marimo.ui.run_button,
    tune: marimo.ui.slider,
) -> "tuple[_np.ndarray, _HierarchicalEstimateResult | None]":
    from kinedym.analysis import (
        optional_package_available as _optional_package_available,
    )
    from kinedym.estimation_preflight import (
        prepare_estimation_preflight as _prepare_estimation_preflight,
    )
    from kinedym.ir import NumberIR as _NumberIR

    estimate = None
    chain_samples = np.empty((0, 0, 2))
    if not run.value:
        _status = mo.md("Press **Run two-parameter estimation** to start NUTS.")
    elif not _optional_package_available("mici"):
        _status = mo.callout(
            "Mici is not installed; reinstall Kinedym's core dependencies.",
            kind="warn",
        )
    else:
        import dataclasses
        import tempfile

        assert estimation_task is not None
        assert model is not None
        # The slider values replace the DSL draw counts; priors, noise and the
        # remaining native NUTS options come from the estimation task.
        _sampler = dataclasses.replace(
            estimation_task.sampler,
            options={
                **estimation_task.sampler.options,
                "draws": _NumberIR(float(draws.value)),
                "tune": _NumberIR(float(tune.value)),
            },
        )
        _task = dataclasses.replace(estimation_task, sampler=_sampler)
        with tempfile.TemporaryDirectory() as _data_root:
            _data_path = pathlib.Path(_data_root) / "data"
            _data_path.mkdir()
            (_data_path / "complex_pbpk_observations.csv").write_text(
                "time_h,blood_conc_mg_L\n"
                + "".join(
                    f"{time!r},{value!r}\n"
                    for time, value in zip(
                        observation_times.tolist(), observations.tolist(), strict=True
                    )
                ),
                encoding="utf-8",
            )
            _prepared, _plan = _prepare_estimation_preflight(
                _task, model, data_root=_data_root
            )
            estimate = _prepared.run()
        _by_name = {posterior.parameter: posterior for posterior in estimate.population}
        chain_samples = np.stack(
            [_by_name[name].chain_samples for name in ("k", "ka")], axis=-1
        )
        _status = mo.callout(
            f"Completed · {estimate.inference_qualification.label.lower()}. "
            f"{_plan.sampler.upper()} used {_plan.integrator} "
            f"to fit {_plan.observation_count} observations.",
            kind="success" if estimate.inference_qualified is True else "warn",
        )
    _status  # noqa: B018
    return chain_samples, estimate


@app.cell
def _(
    chain_samples: "_np.ndarray",
    estimate: "_HierarchicalEstimateResult | None",
    mo: "_ModuleType",
    true_parameters: dict[str, float],
) -> None:
    from kinedym.visualization import (
        summarize_chain_samples as _summarize_chain_samples,
    )

    if estimate is None:
        _summary = mo.md("")
    else:
        _rows = _summarize_chain_samples(
            {"k": chain_samples[:, :, 0], "ka": chain_samples[:, :, 1]},
            reference=true_parameters,
        )
        _summary = mo.vstack([mo.md("## Posterior Summary"), mo.ui.table(_rows)])
    _summary  # noqa: B018
    return


@app.cell
def _(
    blood_index: int,
    blood_volume: float,
    chain_samples: "_np.ndarray",
    model: "_ModelIR | None",
    mo: "_ModuleType",
    np: "_ModuleType",
    observation_sigma: float,
    observation_times: "_np.ndarray",
    observations: "_np.ndarray",
    true_parameters: dict[str, float],
) -> None:
    from kinedym.analysis import (
        optional_package_available as _optional_package_available,
    )
    from kinedym.backends import solve_model as _solve_model
    from kinedym.visualization import (
        inference_data_from_chains as _inference_data_from_chains,
    )
    from kinedym.visualization import plot_joint_posterior as _plot_joint_posterior
    from kinedym.visualization import plot_mcmc_trace as _plot_mcmc_trace
    from kinedym.visualization import (
        plot_posterior_predictive as _plot_posterior_predictive,
    )
    from kinedym.visualization import (
        plot_residual_diagnostics as _plot_residual_diagnostics,
    )

    if chain_samples.size == 0:
        _diagnostics = mo.md("")
    elif not _optional_package_available("matplotlib"):
        _diagnostics = mo.callout(
            "Install matplotlib to display the diagnostic plots.", kind="warn"
        )
    else:
        assert model is not None
        _flat_samples = chain_samples.reshape(-1, 2)
        _prediction_samples = []
        _prediction_times = np.linspace(0.0, 72.0, 145)
        for _k_value, _ka_value in _flat_samples[:: max(1, len(_flat_samples) // 150)]:
            _solution = _solve_model(
                model,
                _prediction_times,
                parameters={"k": float(_k_value), "ka": float(_ka_value)},
            )
            _prediction_samples.append(_solution.values[:, blood_index] / blood_volume)
        _expected = np.asarray(_prediction_samples)
        _rng = np.random.default_rng(20260902)
        _predictive = _expected + _rng.normal(0.0, observation_sigma, _expected.shape)
        _median = np.median(_expected, axis=0)
        _fitted = np.interp(observation_times, _prediction_times, _median)
        _chains = {"k": chain_samples[:, :, 0], "ka": chain_samples[:, :, 1]}
        _idata = _inference_data_from_chains(_chains)
        _fit_axis = _plot_posterior_predictive(
            _prediction_times,
            _predictive,
            observed=(observation_times, observations),
            time_unit="h",
            value_label="blood concentration [mg/L]",
        )
        _pair_axes = _plot_joint_posterior(
            _idata, variables=["k", "ka"], reference=true_parameters
        )
        _trace_axes = _plot_mcmc_trace(_idata)
        _residual_figure, _residual_axes = _plot_residual_diagnostics(
            observation_times,
            observations,
            _fitted,
            sigma=observation_sigma,
            time_unit="h",
            value_label="[mg/L]",
        )
        _diagnostics = mo.vstack(
            [
                mo.md("## Diagnostic Plots"),
                _fit_axis.figure,
                np.asarray(_pair_axes).flat[0].figure,
                np.asarray(_trace_axes).flat[0].figure,
                _residual_figure,
            ]
        )
    _diagnostics  # noqa: B018
    return


if __name__ == "__main__":
    app.run()
