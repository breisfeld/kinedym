"""Typed computations and figures shared by the PK and building tutorials.

Run the marimo notebooks for the narrative and controls. These functions use
the public sensitivity engines; no surrogate model replaces their ODE solves.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy.linalg import expm

from kinedym.backends.scipy import evaluate_outputs, solve_model
from kinedym.compiler import compile_source
from kinedym.instrumentation import Counters, count_execution
from kinedym.ir import ModelIR, NumberIR, SensitivityTaskIR
from kinedym.metric_resolution import MetricGridOptions
from kinedym.morris_confirmation import (
    MorrisPopulationConfirmationRequest,
    MorrisPopulationConfirmationResult,
    morris_population_confirmation_plan,
    run_morris_population_confirmation,
)
from kinedym.sensitivity_options import MorrisDesignSettings
from kinedym.sobol_replication import (
    ReplicatedSobolResult,
    SobolReplicateEstimate,
    run_replicated_sobol_analysis,
    sobol_replication_plan,
)
from kinedym.source import SourceFile

type TableRow = dict[str, str | int | float | bool | None]

ROOT = Path(__file__).resolve().parents[1]
TITLES = {
    "peak": "Peak concentration, 0-48 h [mg/L]",
    "auc48": "AUC, 0-48 h [mg*h/L]",
    "trough48": "Pre-dose concentration at 48 h [mg/L]",
}
PARAMETERS = {
    "CL_renal": "Renal clearance at reference renal function",
    "CL_hepatic": "Hepatic clearance",
    "Vc": "Central distribution volume",
    "Vp": "Peripheral distribution volume",
    "Q": "Intercompartmental clearance",
    "ka": "First-order absorption rate",
    "F": "Systemic bioavailability",
    "fast_capacity": "Effective fast thermal capacity (air and furnishings)",
    "wall_capacity": "Slow building-fabric thermal capacity",
    "envelope": "Direct envelope and ventilation conductance",
    "air_wall": "Conductance between occupied space and fabric",
    "wall_outside": "Fabric-to-outdoor conductance",
    "solar_peak": "Unshaded peak solar heat gain",
    "cooling_capacity": "Maximum delivered cooling power",
}
BUILDING_TITLES = {
    "peak_excess": "Peak excess over 26 C [K]",
    "energy72": "Delivered cooling energy, 72 h [kWh]",
    "discomfort72": "Comfort exceedance, 72 h [K*h]",
}
NOMINAL = {
    "CL_renal": 4.0,
    "CL_hepatic": 2.0,
    "renal_fraction": 1.0,
    "Vc": 20.0,
    "Vp": 40.0,
    "Q": 8.0,
    "ka": 1.2,
    "F": 0.8,
    "dose_amount": 250.0,
}
# Peak-grid convergence and solver accuracy are distinct from design uncertainty.
METRIC_OPTIONS = MetricGridOptions(rtol=2e-3, atol=1e-8)


@dataclass(frozen=True)
class Tutorial:
    model: ModelIR
    task: SensitivityTaskIR
    source: str


@dataclass(frozen=True)
class MeasuredRun[T]:
    label: str
    task: SensitivityTaskIR
    result: T
    counters: Counters
    seconds: float


type SobolRun = MeasuredRun[ReplicatedSobolResult]
type MorrisRun = MeasuredRun[MorrisPopulationConfirmationResult]


def load_tutorial(
    method: str,
    scenario_value: float = 1.0,
    *,
    domain: Literal["oral_pk", "building"] = "oral_pk",
) -> Tutorial:
    if method not in {"sobol", "morris"}:
        raise ValueError("choose sobol or morris")
    if not 0 < scenario_value <= 1:
        raise ValueError("scenario fraction must be in (0, 1]")
    path = ROOT / "examples" / "dsl" / "use" / f"{domain}_{method}.kdym"
    source = path.read_text(encoding="utf-8")
    compiled = compile_source(SourceFile(str(path), source))
    if not compiled.ok or compiled.value is None:
        raise ValueError("\n".join(d.render() for d in compiled.diagnostics))
    model = compiled.value.models[0]
    model = replace(
        model,
        parameters=tuple(
            replace(p, expression=NumberIR(scenario_value, unit="unitless"))
            if p.name == ("renal_fraction" if domain == "oral_pk" else "shading")
            else p
            for p in model.parameters
        ),
    )
    return Tutorial(model, compiled.value.sensitivity_tasks[0], source)


def parameter_rows(tutorial: Tutorial) -> list[TableRow]:
    nominal = {
        p.name: p.expression.value
        for p in tutorial.model.parameters
        if isinstance(p.expression, NumberIR)
    }
    rows: list[TableRow] = []
    for parameter in tutorial.task.parameters:
        lower, upper = parameter.lower, parameter.upper
        if not isinstance(lower, NumberIR) or not isinstance(upper, NumberIR):
            raise ValueError("tutorial bounds must be numeric literals")
        rows.append(
            {
                "parameter": parameter.name,
                "meaning": PARAMETERS[parameter.name],
                "nominal": nominal[parameter.name],
                "lower": lower.value,
                "upper": upper.value,
                "unit": lower.unit or "unitless",
                "input_distribution": "independent uniform",
            }
        )
    return rows


def sobol_tasks(
    tutorial: Tutorial, base: int, replicates: int, workers: int, seed: int
) -> tuple[SensitivityTaskIR, ...]:
    # Change N at fixed R, then R at fixed N: distinguish the two budgets.
    budgets = ((base, replicates), (base * 4, replicates), (base, replicates * 2))
    return tuple(
        replace(
            tutorial.task,
            samples=n,
            sobol_replicates=r,
            sobol_workers=workers,
            seed=seed,
        )
        for n, r in budgets
    )


def sobol_cost_rows(tasks: Sequence[SensitivityTaskIR]) -> list[TableRow]:
    rows: list[TableRow] = []
    for task in tasks:
        if task.sobol_replicates is None:
            raise ValueError("replicate count is required")
        plan = sobol_replication_plan(task, replicates=task.sobol_replicates)
        rows.append(
            {
                "base_per_scramble": task.samples,
                "scrambles": plan.replicates,
                "df": plan.replicates - 1,
                "model_rows": plan.evaluated_rows,
                "workers": task.sobol_workers,
                "seed": task.seed,
            }
        )
    return rows


def run_sobol(
    tutorial: Tutorial, tasks: Sequence[SensitivityTaskIR]
) -> tuple[SobolRun, ...]:
    runs: list[SobolRun] = []
    for task in tasks:
        if task.sobol_replicates is None:
            raise ValueError("replicate count is required")
        start = perf_counter()
        with count_execution() as counters:
            result = run_replicated_sobol_analysis(
                tutorial.model,
                task,
                replicates=task.sobol_replicates,
                metric_options=METRIC_OPTIONS,
                use_prepared_rhs=not bool(tutorial.model.events),
            )
        runs.append(
            MeasuredRun(
                f"N={task.samples}, R={task.sobol_replicates}",
                task,
                result,
                counters,
                perf_counter() - start,
            )
        )
    return tuple(runs)


def sobol_rows(runs: Sequence[SobolRun]) -> list[TableRow]:
    rows: list[TableRow] = []
    for run in runs:
        for metric, result in run.result.metrics.items():
            for order, indices in (
                ("first", result.first_order),
                ("total", result.total_order),
            ):
                for parameter, effect in indices.items():
                    point, width = effect.estimate, effect.confidence_half_width
                    rows.append(
                        {
                            "budget": run.label,
                            "metric": metric,
                            "parameter": parameter,
                            "order": order,
                            "estimate": point,
                            "SE": effect.standard_error,
                            "half_width": width,
                            "lower": None
                            if point is None or width is None
                            else point - width,
                            "upper": None
                            if point is None or width is None
                            else point + width,
                        }
                    )
    return rows


def scramble_rows(run: SobolRun) -> list[TableRow]:
    rows: list[TableRow] = []
    for metric, result in run.result.metrics.items():
        for order, indices in (
            ("first", result.first_order),
            ("total", result.total_order),
        ):
            for parameter, effect in indices.items():
                rows.extend(
                    {
                        "metric": metric,
                        "order": order,
                        "parameter": parameter,
                        "scramble": index,
                        "seed": run.result.streams[index].seed,
                        "estimate": value,
                    }
                    for index, value in enumerate(effect.replicate_estimates)
                )
    return rows


def morris_tasks(
    tutorial: Tutorial, batches: int, trajectories: int, levels: int, seed: int
) -> tuple[tuple[str, SensitivityTaskIR], ...]:
    cases: list[tuple[str, SensitivityTaskIR]] = []
    for count in (batches, batches * 2):
        request = MorrisPopulationConfirmationRequest(trajectories, count)
        for label, candidates, retained in (("Random", 8, None), ("Optimized", 16, 8)):
            cases.append(
                (
                    label,
                    replace(
                        tutorial.task,
                        samples=candidates,
                        seed=seed,
                        morris=MorrisDesignSettings(levels, retained, True),
                        morris_confirmation=request,
                    ),
                )
            )
    return tuple(cases)


def morris_cost_rows(cases: Sequence[tuple[str, SensitivityTaskIR]]) -> list[TableRow]:
    rows: list[TableRow] = []
    for label, task in cases:
        request = task.morris_confirmation
        if request is None:
            raise ValueError("confirmation request is required")
        plan = morris_population_confirmation_plan(task, request)
        rows.append(
            {
                "screen": label,
                "candidates_generated": task.samples,
                "screen_trajectories_solved": plan.screening.retained_trajectories,
                "screen_rows": plan.screening.evaluated_rows,
                "trajectories_per_batch": request.trajectories_per_batch,
                "batches": request.batches,
                "confirmation_rows": plan.confirmation_rows,
                "total_model_rows": plan.evaluated_rows,
                "seed": task.seed,
            }
        )
    return rows


def run_morris(
    tutorial: Tutorial, cases: Sequence[tuple[str, SensitivityTaskIR]]
) -> tuple[MorrisRun, ...]:
    runs: list[MorrisRun] = []
    for label, task in cases:
        request = task.morris_confirmation
        if request is None:
            raise ValueError("confirmation request is required")
        start = perf_counter()
        with count_execution() as counters:
            result = run_morris_population_confirmation(
                tutorial.model,
                task,
                request=request,
                metric_options=METRIC_OPTIONS,
                use_prepared_rhs=not bool(tutorial.model.events),
            )
        runs.append(MeasuredRun(label, task, result, counters, perf_counter() - start))
    return tuple(runs)


def morris_rows(runs: Sequence[MorrisRun]) -> list[TableRow]:
    rows: list[TableRow] = []
    for run in runs:
        for metric, effects in run.result.metrics.items():
            for parameter, effect in effects.items():
                population, error = effect.population, effect.observed_screen_error
                rows.append(
                    {
                        "screen": run.label,
                        "batches": run.result.plan.batches,
                        "metric": metric,
                        "parameter": parameter,
                        "screen_s": effect.screen_mean_absolute,
                        "population_z": population.estimate,
                        "population_lower": population.lower,
                        "population_upper": population.upper,
                        "population_SE": population.standard_error,
                        "observed_screen_error_s_minus_z": error.estimate,
                        "error_lower": error.lower,
                        "error_upper": error.upper,
                    }
                )
    return rows


def work_rows(runs: Sequence[SobolRun] | Sequence[MorrisRun]) -> list[TableRow]:
    return [
        {
            "case": run.label,
            "model_rows": run.result.plan.evaluated_rows,
            "ODE_solves": run.counters.solve_model_calls
            + run.counters.native_metric_solves,
            "integration_segments": run.counters.solve_ivp_segments,
            "seconds": round(run.seconds, 2),
        }
        for run in runs
    ]


def pk_reference(
    times: NDArray[np.float64], parameters: Mapping[str, float]
) -> NDArray[np.float64]:
    """Independent exact linear-system response, including each depot jump.

    Columns are gut amount, central amount, peripheral amount, cumulative AUC.
    At dosing times this returns the state immediately after the depot bolus;
    plasma concentration and cumulative AUC are continuous there.
    """
    p = {**NOMINAL, **parameters}
    cl = p["CL_renal"] * p["renal_fraction"] + p["CL_hepatic"]
    vc, vp, q, ka = p["Vc"], p["Vp"], p["Q"], p["ka"]
    matrix = np.array(
        [
            [-ka, 0, 0, 0],
            [p["F"] * ka, -(cl + q) / vc, q / vp, 0],
            [0, q / vc, -q / vp, 0],
            [0, 1 / vc, 0, 0],
        ],
        dtype=np.float64,
    )
    jump = np.array([p["dose_amount"], 0, 0, 0], dtype=np.float64)
    values = np.zeros((len(times), 4), dtype=np.float64)
    for index, time in enumerate(times):
        for dose_time in (0, 12, 24, 36):
            if time >= dose_time:
                values[index] += expm(matrix * (time - dose_time)) @ jump
    return values


def plot_pk_context(tutorial: Tutorial) -> Figure:
    times = np.linspace(0, 48, 193)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for fraction, label in (
        (1.0, "Reference renal function"),
        (0.3, "30% renal clearance"),
    ):
        outputs = evaluate_outputs(
            tutorial.model,
            solve_model(
                tutorial.model, times.tolist(), parameters={"renal_fraction": fraction}
            ),
        )
        line = axes[0].plot(times, outputs["central.conc"], label=label)[0]
        reference = pk_reference(times, {"renal_fraction": fraction})
        axes[0].plot(
            times[::8], reference[::8, 1] / NOMINAL["Vc"], ".", color=line.get_color()
        )
        axes[1].plot(times, outputs["exposure"], label=label)
    for axis in axes:
        for time in (0, 12, 24, 36):
            axis.axvline(time, color="0.8", linewidth=0.6)
        axis.set_xlabel("Time [h]")
        axis.legend(fontsize=8)
    axes[0].set(
        title="250 mg orally every 12 h, four doses",
        ylabel="Plasma concentration [mg/L]",
    )
    axes[1].set(title="Accumulating exposure", ylabel="AUC [mg·h/L]")
    return figure


def plot_sobol_intervals(run: SobolRun, titles: Mapping[str, str] = TITLES) -> Figure:
    figure, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    names = run.result.parameter_names
    positions = np.arange(len(names))
    for axis, metric in zip(axes, titles, strict=True):
        indices = run.result.metrics[metric]
        for offset, label, effects in (
            (-0.12, "First order", indices.first_order),
            (0.12, "Total order", indices.total_order),
        ):
            for position, name in zip(positions, names, strict=True):
                effect = effects[name]
                if (
                    effect.estimate is not None
                    and effect.confidence_half_width is not None
                ):
                    axis.errorbar(
                        effect.estimate,
                        position + offset,
                        xerr=effect.confidence_half_width,
                        fmt="o",
                        capsize=3,
                        color="C0" if offset < 0 else "C1",
                        label=label if position == 0 else None,
                    )
        axis.axvline(0, color="0.7", linewidth=0.8)
        axis.set(
            yticks=positions,
            yticklabels=names,
            title=titles[metric],
            xlabel="Sobol index",
        )
        axis.invert_yaxis()
        axis.legend(fontsize=8)
    figure.suptitle(
        f"{run.label}: {run.result.confidence_level:.0%} "
        "pointwise between-scramble intervals"
    )
    return figure


def plot_scrambles(run: SobolRun, titles: Mapping[str, str] = TITLES) -> Figure:
    figure, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    names = run.result.parameter_names
    for axis, metric in zip(axes, titles, strict=True):
        for position, name in enumerate(names):
            effect = run.result.metrics[metric].total_order[name]
            points = [
                (index, value)
                for index, value in enumerate(effect.replicate_estimates)
                if value is not None
            ]
            axis.scatter(
                [
                    position + (index - (len(points) - 1) / 2) * 0.04
                    for index, _ in points
                ],
                [value for _, value in points],
                s=15,
                alpha=0.6,
                color="C0",
            )
            if effect.estimate is not None and effect.confidence_half_width is not None:
                axis.errorbar(
                    position,
                    effect.estimate,
                    yerr=effect.confidence_half_width,
                    fmt="D",
                    color="black",
                    capsize=3,
                )
        axis.set(
            xticks=range(len(names)),
            xticklabels=names,
            title=titles[metric],
            ylabel="Total-order Sobol index",
        )
        axis.tick_params(axis="x", rotation=55)
    figure.suptitle(
        "Dots: individual scrambles; black diamonds/bars: "
        "mean and its pointwise interval"
    )
    return figure


def plot_sobol_precision(
    runs: Sequence[SobolRun], titles: Mapping[str, str] = TITLES
) -> Figure:
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for axis, metric in zip(axes, titles, strict=True):
        for name in runs[0].result.parameter_names:
            widths = [
                run.result.metrics[metric].total_order[name].confidence_half_width
                for run in runs
            ]
            costs = [run.result.plan.evaluated_rows for run in runs]
            color = f"C{runs[0].result.parameter_names.index(name)}"
            axis.plot(costs[:2], widths[:2], "o-", label=name, color=color)
            if widths[2] is not None:
                axis.scatter(costs[2], widths[2], marker="^", color=color)
        axis.set(
            xticks=costs,
            xticklabels=[
                f"{run.label}\n{cost} rows"
                for run, cost in zip(runs, costs, strict=True)
            ],
            xlabel="Model rows per run (triangles: doubled scramble count)",
            ylabel="Total-order interval half-width",
            title=titles[metric],
        )
        axis.tick_params(axis="x", rotation=30)
    axes[-1].legend(fontsize=8)
    figure.suptitle(
        "Change base size and scramble count separately; "
        "widths need not decrease monotonically"
    )
    return figure


def plot_building_context(tutorial: Tutorial) -> Figure:
    times = np.linspace(0, 72, 289)
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for shading in (1.0, 0.5):
        outputs = evaluate_outputs(
            tutorial.model,
            solve_model(
                tutorial.model, times.tolist(), parameters={"shading": shading}
            ),
        )
        label = f"Solar gain multiplier {shading}"
        axes[0].plot(times, outputs["temperature"] - 273.15, label=label)
        axes[1].plot(times, outputs["cooling_energy"], label=label)
        axes[2].plot(times, outputs["discomfort"], label=label)
    axes[0].plot(times, outputs["outdoor"] - 273.15, ":", color="0.5", label="Outdoor")
    axes[0].axhline(
        26, color="black", linestyle="--", linewidth=0.8, label="Comfort limit"
    )
    for axis in axes:
        axis.set_xlabel("Time [h]")
        axis.legend(fontsize=7)
    axes[0].set(
        title="Indoor temperature during three hot days", ylabel="Temperature [C]"
    )
    axes[1].set(title="Delivered cooling energy", ylabel="Thermal energy [kWh]")
    axes[2].set(
        title="Accumulated comfort exceedance", ylabel="Degree-hours above 26 C [K*h]"
    )
    return figure


def plot_parameter_checks(
    tutorial: Tutorial,
    names: Sequence[str],
    *,
    domain: Literal["oral_pk", "building"] = "oral_pk",
) -> Figure:
    """Follow up a global screen with directional concentration/temperature curves."""
    times = np.linspace(0, 48 if domain == "oral_pk" else 72, 193)
    output = "central.conc" if domain == "oral_pk" else "temperature"
    offset = 0 if domain == "oral_pk" else 273.15
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    baseline = evaluate_outputs(
        tutorial.model, solve_model(tutorial.model, times.tolist())
    )[output]
    for axis, name in zip(axes, names[:3], strict=True):
        parameter = next(p for p in tutorial.task.parameters if p.name == name)
        for bound, label in (
            (parameter.lower, "Lower bound"),
            (parameter.upper, "Upper bound"),
        ):
            if not isinstance(bound, NumberIR):
                raise ValueError("numeric bounds required")
            values = evaluate_outputs(
                tutorial.model,
                solve_model(
                    tutorial.model, times.tolist(), parameters={name: bound.value}
                ),
            )[output]
            axis.plot(times, values - offset, label=f"{label}: {bound.value:g}")
        axis.plot(times, baseline - offset, "--", color="black", label="Nominal")
        axis.set(
            title=name,
            xlabel="Time [h]",
            ylabel="Plasma concentration [mg/L]"
            if domain == "oral_pk"
            else "Temperature [C]",
        )
        axis.legend(fontsize=8)
    figure.suptitle(
        "Follow-up at the top three drivers' bounds, holding other inputs nominal"
    )
    return figure


def top_sobol_parameters(run: SobolRun, metric: str) -> tuple[str, ...]:
    effects = run.result.metrics[metric].total_order
    return tuple(
        sorted(effects, key=lambda name: _rank(effects[name]), reverse=True)[:3]
    )


def _rank(effect: SobolReplicateEstimate) -> float:
    return -np.inf if effect.estimate is None else effect.estimate


def top_morris_parameters(run: MorrisRun, metric: str) -> tuple[str, ...]:
    effects = run.result.metrics[metric]
    return tuple(
        sorted(
            effects, key=lambda name: effects[name].population.estimate, reverse=True
        )[:3]
    )


def csv_data(rows: Sequence[TableRow]) -> bytes:
    if not rows:
        return b""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def evidence_data(
    tutorial: Tutorial, runs: Sequence[SobolRun] | Sequence[MorrisRun]
) -> bytes:
    """Portable numeric evidence, effective model/task settings and measured cost."""
    return json.dumps(
        {
            "schema": "kinedym.sensitivity-tutorial/v1",
            "source": tutorial.source,
            "effective_model": tutorial.model.to_json(),
            "metric_grid": asdict(METRIC_OPTIONS),
            "use_prepared_rhs": not bool(tutorial.model.events),
            "runs": [
                {
                    "label": run.label,
                    "task": run.task.to_json(),
                    "counters": asdict(run.counters),
                    "seconds": run.seconds,
                    "result": run.result.to_json(),
                }
                for run in runs
            ],
        },
        allow_nan=False,
    ).encode("utf-8")


def plot_morris_intervals(
    runs: Sequence[MorrisRun], titles: Mapping[str, str] = TITLES
) -> Figure:
    selected = runs[-2:]
    names = selected[0].result.parameter_names
    positions = np.arange(len(names))
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    for column, metric in enumerate(titles):
        for index, run in enumerate(selected):
            offset = -0.14 if index == 0 else 0.14
            color = f"C{index}"
            for position, name in zip(positions, names, strict=True):
                effect = run.result.metrics[metric][name]
                population, error = effect.population, effect.observed_screen_error
                axes[0, column].errorbar(
                    population.estimate,
                    position + offset,
                    xerr=population.confidence_half_width,
                    fmt="o",
                    color=color,
                    capsize=3,
                    label=f"{run.label}: population z" if position == 0 else None,
                )
                axes[0, column].plot(
                    effect.screen_mean_absolute,
                    position + offset,
                    "x",
                    color=color,
                    label=f"{run.label}: screen s" if position == 0 else None,
                )
                axes[1, column].errorbar(
                    error.estimate,
                    position + offset,
                    xerr=population.confidence_half_width,
                    fmt="o",
                    color=color,
                    capsize=3,
                    label=run.label if position == 0 else None,
                )
        for row in range(2):
            axes[row, column].set(yticks=positions, yticklabels=names)
            axes[row, column].invert_yaxis()
        axes[0, column].set(
            title=titles[metric],
            xlabel="Absolute elementary effect per normalized input unit",
        )
        axes[1, column].axvline(0, color="black", linewidth=0.8)
        axes[1, column].set_xlabel(
            "Error of this screen: s - z, interval [s - U, s - L]"
        )
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8)
    figure.suptitle(
        f"{selected[0].result.confidence_level:.0%} pointwise population "
        "and conditional screen-error intervals"
    )
    return figure


def plot_morris_batches(run: MorrisRun, titles: Mapping[str, str] = TITLES) -> Figure:
    figure, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for axis, metric in zip(axes, titles, strict=True):
        for name, effect in run.result.metrics[metric].items():
            axis.plot(
                range(1, len(effect.population.batch_estimates) + 1),
                effect.population.batch_estimates,
                ".",
                label=name,
                alpha=0.7,
            )
        axis.set(
            title=titles[metric],
            xlabel="Independent confirmation batch",
            ylabel="Batch mean absolute effect",
        )
    axes[-1].legend(fontsize=8)
    return figure


def plot_morris_precision(
    runs: Sequence[MorrisRun], titles: Mapping[str, str] = TITLES
) -> Figure:
    # Both screen types deliberately share confirmation; plot each batch count once.
    unique = [run for run in runs if run.label == "Random"]
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for axis, metric in zip(axes, titles, strict=True):
        for name in unique[0].result.parameter_names:
            axis.plot(
                [run.result.plan.evaluated_rows for run in unique],
                [
                    run.result.metrics[metric][name].population.confidence_half_width
                    for run in unique
                ],
                "o-",
                label=name,
            )
        axis.set(
            title=titles[metric],
            xlabel="Model rows per screen + confirmation run",
            ylabel="Population interval half-width",
        )
    axes[-1].legend(fontsize=8)
    figure.suptitle(
        "Common confirmation streams isolate screening differences; "
        "no general coverage claim"
    )
    return figure
