"""Plotting helpers for Kinedym analysis results.

Two layers:

* generic building blocks -- ``plot_time_series``, ``plot_facet_time_series``,
  ``plot_monte_carlo_interval``, ``plot_mcmc_trace``, ``plot_posterior``;
* PK/PBPK analysis plots that consume Kinedym result objects directly --
  ``plot_pk_profile`` (linear + semi-log concentration-time),
  ``plot_monte_carlo_band`` (prediction band with optional sample trajectories
  and observations), ``plot_monte_carlo_metrics`` (metric histograms from a
  ``MonteCarloResult`` / ``EnsembleResult``), ``plot_posterior_predictive``
  (predictive band vs. observed data), ``plot_prior_posterior`` (a fitted
  posterior against the prior it updated), and ``plot_estimation_diagnostics``
  (per-chain trace and running mean with R-hat / ESS, no ArviZ needed);
* an ArviZ bridge -- ``to_inference_data`` turns a ``HierarchicalEstimateResult``
  into ``arviz.InferenceData``, and ``posterior_summary`` / ``plot_forest`` /
  ``plot_rank`` / ``plot_ess`` / ``plot_energy`` (and ``plot_mcmc_trace`` /
  ``plot_posterior``) accept a Kinedym fit directly.

These helpers use Kinedym's core ``matplotlib``, ``scipy``, and ``arviz``
dependencies. ArviZ is also used by the estimation engine for convergence
diagnostics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import NDArray

from kinedym.analysis import SensitivityMetricResult
from kinedym.analysis_metrics import TimeSeries
from kinedym.inference_data import build_inference_data, require_arviz
from kinedym.ir import FunctionCallIR, NameIR
from kinedym.presentation import quantity_label
from kinedym.sensitivity_groups import GroupedMorrisResult, GroupedSobolResult

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_PlotVector = Sequence[float] | NDArray[np.integer | np.floating]

#: A colourblind-safe qualitative palette, dark ink first. Shared by every
#: plot so a multi-figure report reads as one set.
PALETTE: tuple[str, ...] = (
    "#173c55",
    "#c1121f",
    "#2a9d8f",
    "#e09f3e",
    "#5a3e85",
    "#7d8597",
)
_BAND = "#173c55"
_ACCENT = "#17597c"


def hierarchy_diagram(task: Any, *, dataset: Any | None = None) -> str:
    """Return a Mermaid graph of a checked estimation task's hierarchy.

    The graph follows each parameter's population-to-group spine, annotates
    its prior and variability inputs, and links the finest group to observed
    model outputs. A loaded dataset adds group counts to each level.
    """
    specification = task.hierarchical_spec
    if specification is None or not specification.parameters:
        raise ValueError("estimation task has no hierarchical parameters")
    lines = ["flowchart TD"]
    priors = {prior.parameter: prior for prior in task.priors}
    outputs = sorted(
        {
            observation.output
            for source in task.data.sources
            for observation in source.observations
        }
    )
    error_family = task.likelihood.error_model.kind.value
    group_counts = (
        {factor.name: factor.num_groups for factor in dataset.factors}
        if dataset is not None
        else {}
    )
    for parameter_index, parameter in enumerate(specification.parameters):
        prefix = f"p{parameter_index}"
        prior = priors.get(parameter.parameter)
        prior_label = f"{prior.distribution} prior" if prior is not None else "fixed"
        lines.append(
            f'  {prefix}_population["{escape(parameter.parameter)} population'
            f'<br/>{escape(prior_label)}"]'
        )
        parent = f"{prefix}_population"
        levels = {level.level: level for level in parameter.levels}
        for level_index, factor in enumerate(parameter.spine):
            node = f"{prefix}_level{level_index}"
            level = levels.get(factor)
            distribution = level.distribution if level is not None else "group value"
            count = group_counts.get(factor)
            count_label = f"<br/>{count} groups" if count is not None else ""
            lines.append(
                f'  {node}["{escape(parameter.parameter)} by '
                f'{escape(factor)}<br/>{escape(distribution)}{count_label}"]'
            )
            lines.append(f"  {parent} --> {node}")
            if level is not None:
                variability_names = (
                    [level.variability_parameter]
                    if level.variability_parameter is not None
                    else [
                        ".".join(argument.parts)
                        for expression in level.named_arguments.values()
                        if isinstance(expression, FunctionCallIR)
                        and expression.name == "population"
                        for argument in expression.arguments
                        if isinstance(argument, NameIR)
                    ]
                )
                for variability_index, variability in enumerate(variability_names):
                    variability_prior = priors.get(variability)
                    label = (
                        f"{variability}: {variability_prior.distribution} prior"
                        if variability_prior is not None
                        else variability
                    )
                    input_node = f"{prefix}_input{level_index}_{variability_index}"
                    lines.append(f'  {input_node}["{escape(label)}"]')
                    lines.append(f"  {input_node} -.-> {node}")
            parent = node
        for output_index, output in enumerate(outputs):
            observed = f"{prefix}_observed{output_index}"
            lines.append(
                f'  {observed}(["observed {escape(output)}'
                f'<br/>{escape(error_family)} error"])'
            )
            lines.append(f"  {parent} --> {observed}")
    return "\n".join(lines)


def _time_label(time_unit: str | None) -> str:
    """`"time [h]"` when a model time unit is known, else `"time"`.

    The solution's ``times`` are already in the model's basis, so this only
    labels the axis -- pass ``model.time_unit`` to make h/min/s plots
    self-describing.
    """
    return quantity_label("time", time_unit)


def plot_time_series(
    series: Sequence[TimeSeries],
    *,
    comparison: Mapping[str, tuple[_PlotVector, _PlotVector]] | None = None,
    time_unit: str | None = None,
    value_label: str = "value",
    title: str | None = None,
    ax: Any | None = None,
) -> Any:
    axis = ax if ax is not None else _matplotlib_pyplot().subplots()[1]
    for item in series:
        axis.plot(item.times, item.values, label=item.name)
    for name, (times, values) in (comparison or {}).items():
        axis.scatter(times, values, label=name, s=18)
    axis.set_xlabel(_time_label(time_unit))
    axis.set_ylabel(value_label)
    if title is not None:
        axis.set_title(title)
    axis.legend()
    return axis


def plot_facet_time_series(
    series: Sequence[TimeSeries],
    *,
    columns: int = 3,
    time_unit: str | None = None,
    figure: Figure | None = None,
) -> Any:
    if not series:
        msg = "facet plot requires at least one time series"
        raise ValueError(msg)
    if columns < 1:
        msg = "columns must be at least 1"
        raise ValueError(msg)
    rows = int(np.ceil(len(series) / columns))
    if figure is None:
        figure, axes = _matplotlib_pyplot().subplots(rows, columns, squeeze=False)
    else:
        axes = figure.subplots(rows, columns, squeeze=False)
    flat_axes = axes.reshape(-1)
    for axis, item in zip(flat_axes, series, strict=False):
        axis.plot(item.times, item.values)
        axis.set_title(item.name)
        axis.set_xlabel(_time_label(time_unit))
        axis.set_ylabel("value")
    for axis in flat_axes[len(series) :]:
        axis.set_visible(False)
    figure.tight_layout()
    return figure, axes


def plot_monte_carlo_interval(
    times: Sequence[float],
    values: np.ndarray,
    *,
    label: str = "prediction",
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
    time_unit: str | None = None,
    ax: Any | None = None,
) -> Any:
    plt = _matplotlib_pyplot()
    axis = ax if ax is not None else plt.subplots()[1]
    samples = np.asarray(values, dtype=float)
    if samples.ndim != 2:
        msg = "Monte Carlo interval plot expects a 2D sample-by-time array"
        raise ValueError(msg)
    center = np.mean(samples, axis=0)
    lower = np.quantile(samples, lower_quantile, axis=0)
    upper = np.quantile(samples, upper_quantile, axis=0)
    x = np.asarray(times, dtype=float)
    axis.plot(x, center, label=label)
    axis.fill_between(x, lower, upper, alpha=0.25)
    axis.set_xlabel(_time_label(time_unit))
    axis.set_ylabel("value")
    axis.legend()
    return axis


def plot_mcmc_trace(samples: Any, *, variable: str | None = None) -> Any:
    """``arviz.plot_trace``. ``samples`` may be a Kinedym
    ``HierarchicalEstimateResult`` (converted with :func:`to_inference_data`),
    an ``arviz.InferenceData``, or any object ArviZ accepts."""
    az = _arviz()
    return az.plot_trace(
        _as_inference_data(samples),
        var_names=None if variable is None else [variable],
    )


def plot_posterior(samples: Any, *, variable: str | None = None) -> Any:
    """``arviz.plot_posterior``. Accepts the same inputs as
    :func:`plot_mcmc_trace`."""
    az = _arviz()
    return az.plot_posterior(
        _as_inference_data(samples),
        var_names=None if variable is None else [variable],
    )


def plot_joint_posterior(
    samples: Any,
    *,
    variables: Sequence[str],
    reference: Mapping[str, float] | None = None,
) -> Any:
    """Joint posterior and marginals for selected sampled parameters."""
    if len(variables) < 2:
        raise ValueError("joint posterior requires at least two variables")
    return _arviz().plot_pair(
        _as_inference_data(samples),
        var_names=list(variables),
        kind="kde",
        marginals=True,
        reference_values=reference,
    )


def plot_pk_profile(
    series: Sequence[TimeSeries],
    *,
    scale: str = "both",
    observed: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
    time_unit: str | None = None,
    value_label: str = "concentration",
    title: str | None = None,
) -> Any:
    """Concentration-time curves on linear and/or semi-log axes.

    ``series`` is one :class:`TimeSeries` per output (e.g. ``blood.conc``,
    ``liver.conc``). ``scale`` is ``"linear"``, ``"semilog"``, or ``"both"``
    (two panels sharing the x-axis -- the standard PK pair). ``observed`` maps
    a label to ``(times, values)`` scatter points, for data or a comparison
    model. Returns an axis for a single scale, or ``(figure, axes)`` for
    ``"both"``.
    """
    if not series:
        msg = "plot_pk_profile requires at least one time series"
        raise ValueError(msg)
    if scale not in {"linear", "semilog", "both"}:
        msg = "scale must be 'linear', 'semilog', or 'both'"
        raise ValueError(msg)
    plt = _matplotlib_pyplot()
    scales = ("linear", "semilog") if scale == "both" else (scale,)
    figure, axes = plt.subplots(
        1,
        len(scales),
        figsize=(4.0 * len(scales) + 1.0, 3.4),
        sharex=True,
        squeeze=False,
    )
    row = axes[0]
    for axis, axis_scale in zip(row, scales, strict=True):
        for index, item in enumerate(series):
            axis.plot(
                item.times,
                item.values,
                color=PALETTE[index % len(PALETTE)],
                lw=1.8,
                label=item.name,
            )
        for index, (label, (obs_t, obs_v)) in enumerate((observed or {}).items()):
            axis.scatter(
                obs_t,
                obs_v,
                s=24,
                zorder=5,
                color=PALETTE[index % len(PALETTE)],
                edgecolor="white",
                linewidth=0.5,
                label=label,
            )
        if axis_scale == "semilog":
            axis.set_yscale("log")
            axis.set_title("semi-log")
        elif len(scales) > 1:
            axis.set_title("linear")
        axis.set_xlabel(_time_label(time_unit))
    row[0].set_ylabel(value_label)
    row[0].legend()
    if title:
        figure.suptitle(title, y=1.02)
    if len(scales) == 1:
        return row[0]
    figure.tight_layout()
    return figure, row


def plot_monte_carlo_band(
    times: Sequence[float],
    curves: np.ndarray,
    *,
    center: str = "median",
    quantiles: tuple[float, float] = (0.05, 0.95),
    sample_lines: int = 0,
    observed: tuple[Sequence[float], Sequence[float]] | None = None,
    label: str = "prediction",
    time_unit: str | None = None,
    value_label: str = "amount",
    seed: int = 0,
    ax: Any | None = None,
) -> Any:
    """A forward-uncertainty prediction band from a ``(draw, time)`` array.

    Richer than :func:`plot_monte_carlo_interval`: ``center`` is ``"median"``
    or ``"mean"``, ``sample_lines`` thin individual trajectories are drawn
    behind the band, and ``observed`` overlays ``(times, values)`` points.
    """
    plt = _matplotlib_pyplot()
    axis = ax if ax is not None else plt.subplots(figsize=(6.4, 3.6))[1]
    samples = np.asarray(curves, dtype=float)
    if samples.ndim != 2:
        msg = "Monte Carlo band expects a 2D draw-by-time array"
        raise ValueError(msg)
    if center not in {"median", "mean"}:
        msg = "center must be 'median' or 'mean'"
        raise ValueError(msg)
    lo_q, hi_q = quantiles
    x = np.asarray(times, dtype=float)
    lower = np.quantile(samples, lo_q, axis=0)
    upper = np.quantile(samples, hi_q, axis=0)
    middle = (
        np.median(samples, axis=0) if center == "median" else np.mean(samples, axis=0)
    )
    if sample_lines > 0:
        rng = np.random.default_rng(seed)
        picks = rng.choice(
            samples.shape[0],
            size=min(sample_lines, samples.shape[0]),
            replace=False,
        )
        for row in samples[picks]:
            axis.plot(x, row, color=_ACCENT, lw=0.5, alpha=0.35)
    axis.fill_between(
        x,
        lower,
        upper,
        color=_BAND,
        alpha=0.18,
        label=f"{round((hi_q - lo_q) * 100)}% band",
    )
    axis.plot(x, middle, color=_BAND, lw=2.0, label=f"{center}")
    if observed is not None:
        obs_t, obs_v = observed
        axis.scatter(
            obs_t,
            obs_v,
            s=26,
            zorder=5,
            color=PALETTE[1],
            edgecolor="white",
            linewidth=0.5,
            label="observed",
        )
    axis.set_xlabel(_time_label(time_unit))
    axis.set_ylabel(value_label)
    axis.set_title(label)
    axis.legend()
    return axis


def plot_monte_carlo_metrics(
    result: Any,
    *,
    metrics: Sequence[str] | None = None,
    parameters: Sequence[str] = (),
    bins: int = 20,
) -> Any:
    """Histogram grid of a ``MonteCarloResult`` / ``EnsembleResult``.

    Include optional sampled parameters alongside metrics. Each panel has 5 / 50 / 95%
    percentile markers (taken from ``result.metric_summary`` when present).
    Returns ``(figure, axes)``.
    """
    plt = _matplotlib_pyplot()
    metric_names = list(metrics) if metrics is not None else list(result.metric_values)
    entries = [("parameter", name) for name in parameters] + [
        ("metric", name) for name in metric_names
    ]
    if not entries:
        msg = "result has no parameter samples or metrics to plot"
        raise ValueError(msg)
    figure, axes = plt.subplots(
        1, len(entries), figsize=(3.4 * len(entries) + 0.6, 3.0), squeeze=False
    )
    for axis, (kind, name) in zip(axes[0], entries, strict=True):
        samples = (
            result.parameter_samples if kind == "parameter" else result.metric_values
        )
        values = np.asarray(samples[name], dtype=float)
        axis.hist(values, bins=bins, color=_BAND, alpha=0.75, edgecolor="white")
        summary = (
            getattr(result, "metric_summary", {}).get(name)
            if kind == "metric"
            else None
        )
        if summary is not None:
            q05 = summary.quantiles.get("5", summary.quantiles.get("0.05"))
            q50 = summary.quantiles.get("50", summary.quantiles.get("0.5"))
            q95 = summary.quantiles.get("95", summary.quantiles.get("0.95"))
            marks = [q for q in (q05, q50, q95) if q is not None]
        else:
            marks = list(np.percentile(values, [5, 50, 95]))
        for mark, style in zip(marks, (":", "-", ":"), strict=False):
            axis.axvline(mark, color=_ACCENT, lw=1.4, ls=style)
        axis.set_title(f"sampled {name}" if kind == "parameter" else name)
        unit = (
            getattr(result, "metric_units", {}).get(name)
            or getattr(summary, "unit", None)
            if kind == "metric"
            else None
        )
        if unit:
            axis.set_xlabel(f"[{unit}]")
        axis.set_ylabel("draws")
    figure.tight_layout()
    return figure, axes


class _SensitivityPlotData(Protocol):
    @property
    def parameter_names(self) -> tuple[str, ...]: ...

    @property
    def metrics(self) -> Mapping[str, SensitivityMetricResult]: ...


def plot_sensitivity_indices(
    result: _SensitivityPlotData, *, metric: str | None = None
) -> Any:
    """Compare Sobol first/total-order indices, or Morris mu-star and sigma."""
    selected = [metric] if metric is not None else list(result.metrics)
    if not selected:
        raise ValueError("sensitivity result has no metrics to plot")
    unknown = [name for name in selected if name not in result.metrics]
    if unknown:
        raise ValueError(f"unknown sensitivity metric {unknown[0]!r}")
    plt = _matplotlib_pyplot()
    figure, axes = plt.subplots(
        len(selected), 1, figsize=(7, max(3, 2.8 * len(selected))), squeeze=False
    )
    positions = np.arange(len(result.parameter_names))
    for axis, name in zip(axes[:, 0], selected, strict=True):
        indices = result.metrics[name]
        grouped = getattr(indices, "grouped", None)
        if getattr(indices, "unavailable_reason", None) == "zero_variance":
            labels = (
                tuple(effect.group for effect in grouped.effects)
                if isinstance(grouped, GroupedSobolResult)
                else result.parameter_names
            )
            axis.set_xticks(np.arange(len(labels)), labels)
            axis.set_yticks([])
            axis.set_title(name)
            axis.text(
                0.5,
                0.5,
                "Sobol indices unavailable because base variance is zero",
                transform=axis.transAxes,
                ha="center",
            )
            continue
        if isinstance(grouped, GroupedSobolResult | GroupedMorrisResult):
            group_names = tuple(effect.group for effect in grouped.effects)
            group_series: tuple[
                tuple[str, tuple[float | None, ...], tuple[float | None, ...]], ...
            ]
            if isinstance(grouped, GroupedSobolResult):
                group_series = (
                    (
                        "group first order",
                        tuple(effect.first_order for effect in grouped.effects),
                        tuple(
                            effect.first_order_half_width for effect in grouped.effects
                        ),
                    ),
                    (
                        "group total order",
                        tuple(effect.total_order for effect in grouped.effects),
                        tuple(
                            effect.total_order_half_width for effect in grouped.effects
                        ),
                    ),
                )
            else:
                group_series = (
                    (
                        "group mu*",
                        tuple(effect.mean_absolute for effect in grouped.effects),
                        tuple(
                            effect.mean_absolute_half_width
                            for effect in grouped.effects
                        ),
                    ),
                    (
                        "group sigma (singleton groups)",
                        tuple(effect.sigma for effect in grouped.effects),
                        tuple(None for _ in grouped.effects),
                    ),
                )
            for index, (label, effects, widths) in enumerate(group_series):
                color = PALETTE[index]
                offset = -0.13 if index == 0 else 0.13
                available = tuple(
                    (position + offset, value, width)
                    for position, (value, width) in enumerate(
                        zip(effects, widths, strict=True)
                    )
                    if value is not None
                )
                axis.plot(
                    [point[0] for point in available],
                    [point[1] for point in available],
                    "o",
                    color=color,
                    label=label,
                )
                intervals = tuple(point for point in available if point[2] is not None)
                if intervals:
                    axis.errorbar(
                        [point[0] for point in intervals],
                        [point[1] for point in intervals],
                        yerr=[point[2] for point in intervals],
                        fmt="none",
                        capsize=3,
                        color=color,
                    )
            axis.set_xticks(np.arange(len(group_names)))
            axis.set_xticklabels(group_names)
            axis.set_xlabel("Group of independent inputs")
            axis.set_ylabel(
                "Sobol group index"
                if isinstance(grouped, GroupedSobolResult)
                else "Morris group effect"
            )
            axis.set_title(name)
            axis.legend()
            continue
        first_order = getattr(indices, "first_order", None) or {}
        morris = getattr(indices, "morris_mean_absolute", None) or {}
        if first_order:
            series = (
                (
                    -0.13,
                    first_order,
                    getattr(indices, "first_order_confidence", {}) or {},
                    "first order",
                    PALETTE[0],
                ),
                (
                    0.13,
                    getattr(indices, "total_order", {}) or {},
                    getattr(indices, "total_order_confidence", {}) or {},
                    "total order",
                    PALETTE[1],
                ),
            )
            ylabel = "Sobol index"
        elif morris:
            series = (
                (
                    -0.13,
                    morris,
                    getattr(indices, "morris_mean_absolute_confidence", {}) or {},
                    "mu*",
                    PALETTE[0],
                ),
                (
                    0.13,
                    getattr(indices, "morris_sigma", {}) or {},
                    {},
                    "sigma",
                    PALETTE[1],
                ),
            )
            ylabel = "Morris index"
        else:
            raise ValueError(f"sensitivity metric {name!r} has no plottable indices")
        for offset, values, confidence, label, color in series:
            axis.errorbar(
                positions + offset,
                [values[parameter] for parameter in result.parameter_names],
                yerr=[
                    confidence.get(parameter, 0.0)
                    for parameter in result.parameter_names
                ],
                fmt="o",
                capsize=3,
                color=color,
                label=label,
            )
        axis.set_xticks(positions)
        axis.set_xticklabels(result.parameter_names)
        axis.set_ylabel(ylabel)
        axis.set_title(name)
        axis.legend()
    figure.tight_layout()
    return figure, axes


def plot_posterior_predictive(
    times: _PlotVector,
    predictions: np.ndarray,
    *,
    observed: tuple[_PlotVector, _PlotVector] | None = None,
    quantiles: tuple[float, float] = (0.05, 0.95),
    time_unit: str | None = None,
    value_label: str = "amount",
    ax: Any | None = None,
) -> Any:
    """Posterior-predictive band (``predictions`` is ``(draw, time)``) with the
    observed points overlaid -- the standard model-adequacy check."""
    plt = _matplotlib_pyplot()
    axis = ax if ax is not None else plt.subplots(figsize=(6.4, 3.4))[1]
    draws = np.asarray(predictions, dtype=float)
    if draws.ndim != 2:
        msg = "posterior predictive expects a 2D draw-by-time array"
        raise ValueError(msg)
    x = np.asarray(times, dtype=float)
    lo_q, hi_q = quantiles
    lower = np.quantile(draws, lo_q, axis=0)
    upper = np.quantile(draws, hi_q, axis=0)
    axis.fill_between(
        x,
        lower,
        upper,
        color=_BAND,
        alpha=0.18,
        label=f"{round((hi_q - lo_q) * 100)}% predictive",
    )
    axis.plot(x, np.median(draws, axis=0), color=_BAND, lw=2.0, label="median")
    if observed is not None:
        obs_t, obs_v = observed
        axis.scatter(
            obs_t,
            obs_v,
            s=28,
            zorder=5,
            color=PALETTE[1],
            edgecolor="white",
            linewidth=0.5,
            label="observed",
        )
    axis.set_xlabel(_time_label(time_unit))
    axis.set_ylabel(value_label)
    axis.legend()
    return axis


def plot_residual_diagnostics(
    times: _PlotVector,
    observed: _PlotVector,
    fitted: _PlotVector,
    *,
    sigma: float,
    time_unit: str | None = None,
    value_label: str = "value",
) -> Any:
    """Residual-versus-time and standardized-residual histogram panels."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    time_values = np.asarray(times, dtype=float)
    observed_values = np.asarray(observed, dtype=float)
    fitted_values = np.asarray(fitted, dtype=float)
    if not (
        time_values.ndim == observed_values.ndim == fitted_values.ndim == 1
        and time_values.shape == observed_values.shape == fitted_values.shape
    ):
        raise ValueError("times, observed, and fitted must be equal-length vectors")
    residuals = observed_values - fitted_values
    plt = _matplotlib_pyplot()
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].axhline(0.0, color=_BAND, linewidth=1)
    axes[0].scatter(time_values, residuals, color=PALETTE[1])
    axes[0].set_title("Residuals vs time")
    axes[0].set_xlabel(_time_label(time_unit))
    axes[0].set_ylabel(f"observed - fitted {value_label}")
    axes[1].hist(residuals / sigma, bins=15, color=_BAND)
    axes[1].axvline(0.0, color=PALETTE[1], linewidth=1)
    axes[1].set_title("Standardized residuals")
    axes[1].set_xlabel("residual / observation sigma")
    axes[1].set_ylabel("count")
    figure.tight_layout()
    return figure, axes


def plot_prior_posterior(
    samples: Sequence[float],
    prior: Any,
    *,
    name: str = "parameter",
    credible_mass: float = 0.95,
    ax: Any | None = None,
) -> Any:
    """A fitted posterior (histogram) against the prior it updated.

    ``prior`` is a ``PriorSpec`` (anything with ``.distribution`` and
    ``.parameters``) or a ``(family, params)`` pair. The prior density is drawn
    over the plotted range and the central ``credible_mass`` interval of the
    posterior is shaded.
    """
    plt = _matplotlib_pyplot()
    axis = ax if ax is not None else plt.subplots(figsize=(6.4, 3.4))[1]
    draws = np.asarray(samples, dtype=float)
    if draws.size == 0:
        raise ValueError("cannot plot posterior against prior with no draws")
    frozen, family = _prior_frozen_distribution(prior)
    lo = min(float(np.min(draws)), float(frozen.ppf(0.01)))
    hi = max(float(np.max(draws)), float(frozen.ppf(0.99)))
    pad = 0.05 * (hi - lo)
    grid = np.linspace(lo - pad, hi + pad, 400)
    tail = (1.0 - credible_mass) / 2.0
    ci_lo, ci_hi = np.quantile(draws, [tail, 1.0 - tail])
    axis.plot(
        grid,
        frozen.pdf(grid),
        color=PALETTE[1],
        lw=1.8,
        label=f"prior ({family})",
    )
    axis.hist(draws, bins=60, density=True, color=_BAND, alpha=0.8, label="posterior")
    axis.axvspan(
        ci_lo,
        ci_hi,
        color=_ACCENT,
        alpha=0.18,
        label=f"{round(credible_mass * 100)}% credible interval",
    )
    axis.axvline(float(np.mean(draws)), color=_ACCENT, lw=1.6)
    axis.set_xlabel(name)
    axis.set_ylabel("density")
    axis.legend(loc="upper right")
    return axis


def plot_estimation_diagnostics(
    result: Any,
    *,
    parameters: Sequence[str] | None = None,
) -> Any:
    """Per-chain trace and running mean for a ``HierarchicalEstimateResult``.

    One row per selected population parameter (default: all). Each row shows
    the chain traces and the per-chain running mean; the row title carries the
    parameter's R-hat and bulk ESS from ``result.r_hat`` / ``result.ess``.
    Requires that the fit exposed per-chain samples (``chain_samples``).
    Returns ``(figure, axes)``.
    """
    plt = _matplotlib_pyplot()
    posteriors = [
        posterior
        for posterior in result.population
        if parameters is None or posterior.parameter in set(parameters)
    ]
    if not posteriors:
        msg = "no matching population parameters in the estimation result"
        raise ValueError(msg)
    figure, axes = plt.subplots(
        len(posteriors),
        2,
        figsize=(7.0, 2.6 * len(posteriors)),
        squeeze=False,
    )
    for row, posterior in zip(axes, posteriors, strict=True):
        chains = posterior.chain_samples
        if chains is None:
            chains = np.asarray(posterior.samples, dtype=float)[None, :]
        chains = np.asarray(chains, dtype=float)
        iterations = np.arange(chains.shape[1])
        for index, chain in enumerate(chains):
            color = PALETTE[index % len(PALETTE)]
            row[0].plot(iterations, chain, color=color, lw=0.6, alpha=0.8)
            running = np.cumsum(chain) / (iterations + 1)
            row[1].plot(
                iterations,
                running,
                color=color,
                lw=1.3,
                label=f"chain {index + 1}",
            )
        rhat = _diagnostic_for(result.r_hat, posterior.parameter)
        ess = _diagnostic_for(result.ess, posterior.parameter)
        annotation = (
            f"   (R-hat {rhat:.3f}, ESS {ess:.0f})"
            if rhat is not None and ess is not None
            else ""
        )
        row[0].set_title(f"{posterior.parameter}: trace{annotation}")
        row[0].set_xlabel("iteration")
        row[1].set_title("running mean")
        row[1].set_xlabel("iteration")
        row[1].legend()
    figure.tight_layout()
    return figure, axes


def plot_hierarchical_shrinkage(
    result: Any,
    *,
    parameter: str,
    reference: Mapping[tuple[str, str], float] | None = None,
    independent: Mapping[tuple[str, str], float] | None = None,
    credible_mass: float = 0.9,
) -> Any:
    """Compare group posteriors with known values and separate fits.

    Mapping keys are ``(factor, group label)`` pairs. The returned axis shows
    each group's credible interval and the fitted population mean. Reference
    and independent values are optional so the plot also works with real data.
    """
    if not 0 < credible_mass < 1:
        raise ValueError("credible_mass must be between 0 and 1")
    nodes = [node for node in result.nodes if node.parameter == parameter]
    if not nodes:
        raise ValueError(f"no group posteriors for parameter {parameter!r}")
    plt = _matplotlib_pyplot()
    figure, axis = plt.subplots(figsize=(8, max(2.5, 0.38 * len(nodes) + 1.2)))
    positions = np.arange(len(nodes))
    means = np.asarray([np.mean(node.samples) for node in nodes], dtype=float)
    tail = (1 - credible_mass) / 2
    intervals = np.asarray(
        [np.quantile(node.samples, [tail, 1 - tail]) for node in nodes]
    )
    axis.errorbar(
        means,
        positions,
        xerr=[means - intervals[:, 0], intervals[:, 1] - means],
        fmt="o",
        color=_BAND,
        capsize=3,
        label=f"posterior mean ({credible_mass:.0%} interval)",
    )
    for values, marker, color, label in (
        (reference, "x", PALETTE[1], "known value"),
        (independent, "|", PALETTE[2], "separate fit"),
    ):
        if values:
            selected = [
                (index, values[(node.factor, str(node.label))])
                for index, node in enumerate(nodes)
                if (node.factor, str(node.label)) in values
            ]
            if selected:
                axis.scatter(
                    [value for _, value in selected],
                    [index for index, _ in selected],
                    marker=marker,
                    color=color,
                    label=label,
                    zorder=4,
                )
    population = next(
        (item for item in result.population if item.parameter == parameter), None
    )
    if population is not None:
        axis.axvline(
            population.posterior_mean,
            color=PALETTE[3],
            linestyle="--",
            label="population posterior mean",
        )
    axis.set_yticks(positions)
    axis.set_yticklabels([f"{node.factor}: {node.label}" for node in nodes])
    axis.invert_yaxis()
    axis.set_xlabel(parameter)
    axis.set_title("Hierarchical group estimates")
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    return axis


def _diagnostic_for(table: Mapping[str, float], parameter: str) -> float | None:
    for key in (parameter, f"{parameter}_mu"):
        if key in table:
            return float(table[key])
    return None


# --- ArviZ bridge ---------------------------------------------------------


def _is_estimate_result(obj: Any) -> bool:
    return hasattr(obj, "population") and hasattr(obj, "r_hat")


def _chain_draw(posterior: Any) -> np.ndarray:
    """A ``(chain, draw)`` array for one parameter posterior, adding a
    singleton chain axis when only pooled draws were kept."""
    if getattr(posterior, "chain_samples", None) is not None:
        return np.asarray(posterior.chain_samples, dtype=float)
    return np.asarray(posterior.samples, dtype=float)[None, :]


def to_inference_data(
    result: Any,
    *,
    observed: Mapping[str, Any] | None = None,
    posterior_predictive: Mapping[str, Any] | None = None,
) -> Any:
    """Convert a Kinedym ``HierarchicalEstimateResult`` to
    ``arviz.InferenceData``.

    The ``posterior`` group gets one variable per population parameter (named
    by ``posterior.parameter``), per between-group ``omega``
    (``<parameter>_omega_<level>``), and ``sigma`` / ``sigma_proportional``
    when noise was estimated. ``sample_stats`` (``diverging`` etc.) is filled
    from ``result.sample_stats`` when the backend exposed it. Pointwise values
    from ``result.log_likelihood`` populate ArviZ's ``log_likelihood`` group.
    ``observed`` and ``posterior_predictive`` are passed straight through; a 2-D
    ``(draw, time)`` predictive array is reshaped to ``(1, draw, time)``.

    Unlocks the whole ArviZ toolkit on a Kinedym fit -- ``az.summary``,
    ``az.plot_trace``, ``az.plot_rank``, ``az.plot_ess``, ``az.plot_forest``,
    ``az.loo``, and so on.
    """
    if not _is_estimate_result(result):
        msg = "to_inference_data expects a HierarchicalEstimateResult"
        raise TypeError(msg)
    posterior: dict[str, np.ndarray] = {
        item.parameter: _chain_draw(item) for item in result.population
    }
    for item in result.omega:
        posterior[f"{item.parameter}_omega_{item.level}"] = _chain_draw(item)
    for item in getattr(result, "nodes", ()):
        posterior[f"{item.parameter}_{item.factor}_{item.group}"] = _chain_draw(item)
    if getattr(result, "noise", None) is not None:
        posterior["sigma"] = _chain_draw(result.noise)
    if getattr(result, "noise_proportional", None) is not None:
        posterior["sigma_proportional"] = _chain_draw(result.noise_proportional)

    stats = getattr(result, "sample_stats", None)
    log_likelihood = getattr(result, "log_likelihood", None)
    predictive = (
        {name: _predictive_3d(values) for name, values in posterior_predictive.items()}
        if posterior_predictive is not None
        else None
    )
    return build_inference_data(
        posterior=posterior,
        sample_stats=stats or None,
        log_likelihood=log_likelihood or None,
        observed_data=observed,
        posterior_predictive=predictive,
    )


def _predictive_3d(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[None, ...] if array.ndim == 2 else array


def _as_inference_data(obj: Any) -> Any:
    """Accept a Kinedym estimate result, an InferenceData, or anything ArviZ
    can convert, and return an InferenceData."""
    az = _arviz()
    if _is_estimate_result(obj):
        return to_inference_data(obj)
    if isinstance(obj, az.InferenceData):
        return obj
    return az.convert_to_inference_data(obj)


def inference_data_from_chains(chains: Mapping[str, np.ndarray]) -> Any:
    """Build ArviZ data from named ``(chain, draw)`` sample arrays."""
    if not chains:
        raise ValueError("at least one sampled parameter is required")
    arrays = {name: np.asarray(values) for name, values in chains.items()}
    if any(values.ndim != 2 for values in arrays.values()):
        raise ValueError("each sampled parameter must have (chain, draw) shape")
    if len({values.shape for values in arrays.values()}) != 1:
        raise ValueError("sampled parameters must have matching shapes")
    return build_inference_data(posterior=arrays)


def summarize_chain_samples(
    chains: Mapping[str, np.ndarray],
    *,
    reference: Mapping[str, float] | None = None,
) -> list[dict[str, float | str | None]]:
    """Posterior means, equal-tail intervals, R-hat, and bulk ESS as rows."""
    summary = posterior_summary(inference_data_from_chains(chains))
    rows: list[dict[str, float | str | None]] = []
    for name, values in chains.items():
        pooled = np.asarray(values, dtype=float).reshape(-1)
        low, high = np.quantile(pooled, [0.025, 0.975])
        rows.append(
            {
                "parameter": name,
                "true_value": None if reference is None else reference.get(name),
                "posterior_mean": float(np.mean(pooled)),
                "ci_95_low": float(low),
                "ci_95_high": float(high),
                "r_hat": float(summary.loc[name, "r_hat"]),
                "ess_bulk": float(summary.loc[name, "ess_bulk"]),
            }
        )
    return rows


def posterior_summary(result: Any, **kwargs: Any) -> Any:
    """``arviz.summary`` (mean, sd, HDI, R-hat, ESS, MCSE) for a Kinedym fit
    or any ArviZ-convertible object."""
    return _arviz().summary(_as_inference_data(result), **kwargs)


def plot_forest(result: Any, **kwargs: Any) -> Any:
    """``arviz.plot_forest`` -- credible intervals for every parameter on one
    axis. Accepts a Kinedym estimate result."""
    return _arviz().plot_forest(_as_inference_data(result), **kwargs)


def plot_rank(result: Any, **kwargs: Any) -> Any:
    """``arviz.plot_rank`` -- the rank (histogram) mixing check that
    complements the trace."""
    return _arviz().plot_rank(_as_inference_data(result), **kwargs)


def plot_ess(result: Any, **kwargs: Any) -> Any:
    """``arviz.plot_ess`` -- effective sample size across the quantiles."""
    return _arviz().plot_ess(_as_inference_data(result), **kwargs)


def plot_energy(result: Any, **kwargs: Any) -> Any:
    """``arviz.plot_energy`` -- HMC energy-transition diagnostic. Needs an
    ``energy`` sample statistic in the fit."""
    return _arviz().plot_energy(_as_inference_data(result), **kwargs)


def _prior_frozen_distribution(prior: Any) -> tuple[Any, str]:
    """Resolve a PriorSpec or ``(family, params)`` pair to a frozen
    ``scipy.stats`` distribution and its family name."""
    from kinedym.hierarchical import PriorSpec, _prior_scipy_distribution

    if isinstance(prior, PriorSpec):
        spec = prior
        family = spec.distribution
    elif hasattr(prior, "distribution") and hasattr(prior, "parameters"):
        family = str(prior.distribution).lower()
        spec = PriorSpec(
            family,
            dict(prior.parameters),
            support=getattr(prior, "support", None),
        )
    else:
        family, raw = str(prior[0]).lower(), dict(prior[1])
        spec = PriorSpec(family, raw)
    try:
        frozen = _prior_scipy_distribution(spec)
    except ImportError as error:  # pragma: no cover - broken installation
        msg = "prior plots require Kinedym's core scipy dependency"
        raise RuntimeError(msg) from error
    return frozen, family


def seaborn_objects_available() -> bool:
    try:
        import seaborn.objects  # noqa: F401
    except ImportError:
        return False
    return True


def _matplotlib_pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        msg = "plotting requires Kinedym's core matplotlib dependency"
        raise RuntimeError(msg) from error
    return plt


def _arviz() -> Any:
    try:
        return require_arviz()
    except ImportError as error:
        raise RuntimeError(str(error)) from error
