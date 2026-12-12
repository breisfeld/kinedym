"""Deterministic display-only decimation for large scientific plot series."""

from __future__ import annotations

from dataclasses import dataclass

MAX_CHART_POINTS = 2_000


@dataclass(frozen=True, slots=True)
class DecimatedSeries:
    """A plotted subset whose indices still refer to the immutable source."""

    x: tuple[float, ...]
    y: tuple[float, ...]
    source_indices: tuple[int, ...]
    source_count: int

    @property
    def was_decimated(self) -> bool:
        return self.source_count > len(self.x)


@dataclass(frozen=True, slots=True)
class DecimatedAlignedSeries:
    """Multiple plotted values selected at one shared set of source indices."""

    x: tuple[float, ...]
    values: tuple[tuple[float, ...], ...]
    source_indices: tuple[int, ...]
    source_count: int

    @property
    def was_decimated(self) -> bool:
        return self.source_count > len(self.x)


def decimate_series(
    x: tuple[float, ...],
    y: tuple[float, ...],
    max_points: int = MAX_CHART_POINTS,
) -> DecimatedSeries:
    """Select representative points with largest-triangle-three-buckets.

    This changes only transient rendering data. The first and last source points
    are always retained, ordering is preserved, and saved specifications remain
    bound to the complete immutable result arrays.
    """
    aligned = decimate_aligned_series(x, (y,), max_points)
    return DecimatedSeries(
        aligned.x,
        aligned.values[0],
        aligned.source_indices,
        aligned.source_count,
    )


def decimate_aligned_series(
    x: tuple[float, ...],
    values: tuple[tuple[float, ...], ...],
    max_points: int = MAX_CHART_POINTS,
) -> DecimatedAlignedSeries:
    """Decimate aligned series without separating an uncertainty envelope."""
    if not values:
        raise ValueError("plot decimation requires at least one value series")
    if any(len(series) != len(x) for series in values):
        raise ValueError("plot coordinates must have equal lengths")
    if max_points < 3:
        raise ValueError("plot decimation requires at least three points")
    count = len(x)
    if count <= max_points:
        return DecimatedAlignedSeries(x, values, tuple(range(count)), count)

    scales = tuple(max(series) - min(series) or 1.0 for series in values)

    bucket_width = (count - 2) / (max_points - 2)
    selected = [0]
    previous = 0
    for bucket in range(max_points - 2):
        average_start = int((bucket + 1) * bucket_width) + 1
        average_end = min(int((bucket + 2) * bucket_width) + 1, count)
        if average_start >= count:
            average_start = count - 1
        average_count = average_end - average_start
        average_x = (
            x[-1]
            if average_count == 0
            else sum(x[average_start:average_end]) / average_count
        )
        average_values = tuple(
            series[-1]
            if average_count == 0
            else sum(series[average_start:average_end]) / average_count
            for series in values
        )

        range_start = int(bucket * bucket_width) + 1
        range_end = min(int((bucket + 1) * bucket_width) + 1, count - 1)
        previous_x = x[previous]
        best_index = range_start
        best_area = -1.0
        for candidate in range(range_start, range_end):
            area = max(
                abs(
                    (previous_x - average_x) * (series[candidate] - series[previous])
                    - (previous_x - x[candidate]) * (average_value - series[previous])
                )
                / scale
                for series, average_value, scale in zip(
                    values, average_values, scales, strict=True
                )
            )
            if area > best_area:
                best_area = area
                best_index = candidate
        selected.append(best_index)
        previous = best_index
    selected.append(count - 1)
    indices = tuple(selected)
    return DecimatedAlignedSeries(
        tuple(x[index] for index in indices),
        tuple(tuple(series[index] for index in indices) for series in values),
        indices,
        count,
    )
