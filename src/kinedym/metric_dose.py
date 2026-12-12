"""Explicit run inputs for clearance and other dose-dependent metrics."""

from dataclasses import dataclass, replace
from math import isfinite

from kinedym.ir import MetricIR
from kinedym.pk_metrics import METRIC_FUNCTIONS
from kinedym.units import default_unit_system


@dataclass(frozen=True, slots=True)
class MetricDose:
    value: float
    unit: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isfinite(self.value) or self.value <= 0:
            raise ValueError("dose must be finite and positive")
        if self.unit is not None:
            default_unit_system().parse(self.unit)


def metric_dose(value: MetricDose | float | str | None) -> MetricDose | None:
    if value is None or isinstance(value, MetricDose):
        return value
    if isinstance(value, str):
        parts = value.split(maxsplit=1)
        try:
            if parts:
                magnitude = float(parts[0])
            else:
                raise ValueError
        except ValueError as error:
            raise ValueError("dose expects a number with an optional unit") from error
        return MetricDose(magnitude, parts[1] if len(parts) == 2 else None)
    return MetricDose(value)


def dose_metric_units(
    metrics: tuple[MetricIR, ...], dose: MetricDose | None, time_unit: str
) -> tuple[MetricIR, ...]:
    """Attach the unit implied by the chosen dose and the integrated readout."""
    if dose is None or dose.unit is None:
        return metrics
    units = default_unit_system()
    return tuple(
        replace(
            metric,
            resolved_unit=units.divide(
                dose.unit, units.multiply(metric.argument_unit, time_unit)
            ).canonical,
        )
        if metric.argument_unit is not None
        and metric.time is None
        and METRIC_FUNCTIONS[metric.function].needs_dose
        else metric
        for metric in metrics
    )
