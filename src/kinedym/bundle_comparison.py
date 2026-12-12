"""Compare scientific records captured in verified result bundles."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from kinedym.result_bundle import (
    ArtifactRecord,
    BundleError,
    BundleManifest,
    sha256_bytes,
    verify_bundle,
)
from kinedym.units import UnitError, default_unit_system


@dataclass(frozen=True, slots=True)
class _Quantity:
    value: float | None
    unit: str | None

    @classmethod
    def from_json(cls, value: object) -> _Quantity:
        row = _record(value)
        return cls(_number(row.get("value")), _text(row.get("unit")))

    def to_json(self) -> dict[str, object]:
        return {"value": self.value, "unit": self.unit}


@dataclass(frozen=True, slots=True)
class _Run:
    kind: str
    model: str | None
    task: str | None
    sections: dict[str, dict[str, object]]
    metrics: dict[tuple[str, str], _Quantity]
    definitions: dict[str, Mapping[str, object]]
    clock: str | None
    window: tuple[float, float] | None

    def identity(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "model": self.model,
            "task": self.task,
            "status": self.sections["outcome"].get("status"),
        }


def compare_bundles(left_path: Path, right_path: Path) -> dict[str, object]:
    left = verify_bundle(left_path)
    right = verify_bundle(right_path)
    errors = [
        f"{side}: {error}"
        for side, v in (("left", left), ("right", right))
        for error in v.errors
    ]
    payload: dict[str, object] = {
        "ok": left.ok and right.ok,
        "left_verified": left.ok,
        "right_verified": right.ok,
        "errors": errors,
        "scientific": None,
    }
    if left.manifest is None or right.manifest is None:
        return {**payload, "left": left.to_json(), "right": right.to_json()}

    payload.update(_artifact_diff(left.manifest, right.manifest))
    if left.ok and right.ok:
        if not all(
            any(item.path == "results/result.json" for item in manifest.artifacts)
            for manifest in (left.manifest, right.manifest)
        ):
            payload["warnings"] = [
                "Scientific comparison requires two captured execution results."
            ]
            return payload
        try:
            payload["scientific"] = _compare_runs(
                _read_run(left_path, left.manifest),
                _read_run(right_path, right.manifest),
            )
        except (
            BundleError,
            ValueError,
            KeyError,
            OSError,
            RuntimeError,
            BadZipFile,
        ) as error:
            errors.append(str(error))
            payload["ok"] = False
    return payload


def _artifact_diff(left: BundleManifest, right: BundleManifest) -> dict[str, object]:
    before = {artifact.path: artifact for artifact in left.artifacts}
    after = {artifact.path: artifact for artifact in right.artifacts}
    return {
        "left_root_hash": left.root_hash,
        "right_root_hash": right.root_hash,
        "added": sorted(after.keys() - before.keys()),
        "removed": sorted(before.keys() - after.keys()),
        "changed": sorted(
            path for path in before.keys() & after.keys() if before[path] != after[path]
        ),
        "metadata_changed": {
            "project": left.project != right.project,
            "run": left.run != right.run,
            "reproducibility": left.reproducibility != right.reproducibility,
        },
    }


def _read_json(
    source: ZipFile, artifacts: Mapping[str, ArtifactRecord], member: str
) -> object:
    if (record := artifacts.get(member)) is None:
        raise BundleError(f"captured artifact is missing: {member}")
    data = source.read(member)
    if len(data) != record.bytes or sha256_bytes(data) != record.sha256:
        raise BundleError(f"captured artifact changed during comparison: {member}")
    try:
        decoded: object = json.loads(
            data, parse_float=_json_number, parse_constant=_json_number
        )
    except ValueError as error:
        raise BundleError(f"invalid JSON in {member}: {error}") from error
    return decoded


def _json_number(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("expected a finite number")
    return number


def _read_run(path: Path, manifest: BundleManifest) -> _Run:
    artifacts = {artifact.path: artifact for artifact in manifest.artifacts}
    with ZipFile(path) as source:
        program = _record(_read_json(source, artifacts, "resolved/program-ir.json"))
        command = _record(_read_json(source, artifacts, "resolved/command.json"))
        payload = _record(_read_json(source, artifacts, "results/result.json"))
        if not program or not command or not payload:
            raise BundleError(
                f"{path.name}: invalid captured program, command, or result"
            )
        inputs = _read_json(source, artifacts, "inputs/manifest.json")
        resolved = (
            _record(_read_json(source, artifacts, "resolved/estimation-task.json"))
            if "resolved/estimation-task.json" in artifacts
            else {}
        )

    result = _record(payload.get("result", payload.get("scenario")))
    preflight = _record(payload.get("preflight"))
    model_name = _text(
        preflight.get("model") or payload.get("model") or result.get("model_name")
    )
    task_name = _text(
        preflight.get("task") or result.get("task_name") or command.get("name")
    )
    kind = _text(preflight.get("kind") or payload.get("kind")) or "scenario"
    models = _named(program.get("models"))
    if model_name is None or model_name not in models:
        raise BundleError(
            f"{path.name}: result model {model_name!r} is absent "
            "from the resolved program"
        )
    model = models[model_name]
    task = _named(program.get(f"{kind}_tasks")).get(task_name or "", {})
    clock = _text(
        preflight.get("time_unit") or result.get("time_unit") or model.get("time_unit")
    )
    sections = _sections(payload, result, preflight, model, task, command, resolved)
    sections["data"] = _data(inputs, artifacts)
    return _Run(
        kind,
        model_name,
        task_name,
        sections,
        _metrics(result),
        _named(task.get("metrics")),
        clock,
        _metric_window(preflight, task),
    )


def _sections(
    payload: Mapping[str, object],
    result: Mapping[str, object],
    preflight: Mapping[str, object],
    model: Mapping[str, object],
    task: Mapping[str, object],
    command: Mapping[str, object],
    resolved: Mapping[str, object],
) -> dict[str, dict[str, object]]:
    parameters = _named(model.get("parameters"))
    metadata = _record(payload.get("run_metadata") or result.get("run_metadata"))
    solver = {
        **_fields(
            preflight,
            ("backend", "integrator", "rtol", "atol", "max_step", "fixed_step"),
        ),
        **_record(metadata.get("solver_options")),
        **_fields(metadata, ("solver", "integrator")),
    }
    if resolved.get("native_numerics") is not None:
        solver["native_numerics"] = resolved["native_numerics"]
    declared_overrides = _record(task.get("parameter_overrides"))
    effective_overrides = _record(preflight.get("parameter_overrides"))
    schedules = {
        **_fields(
            preflight,
            ("report_grid", "metric_grid", "observation_times", "dose_schedules"),
        ),
        **_fields(task, ("reports", "output_schedule", "metric_times")),
        **_fields(command, ("times", "until", "points")),
    }
    # A report expression is separate from the times at which it is sampled.
    if isinstance(reports := schedules.get("reports"), list):
        schedules["reports"] = {
            name: _fields(report, ("every", "until", "at_times", "schedule_unit"))
            for name, report in _named(reports).items()
        }
    schedules.update(
        {
            name: _spans_removed(model[name])
            for name in ("events", "root_events", "discrete_system")
            if model.get(name)
        }
    )
    return {
        "parameters": {
            name: _parameter(parameter.get("expression"), parameter.get("unit"))
            for name, parameter in parameters.items()
        },
        "overrides": {
            name: _parameter(
                effective_overrides.get(name, declared_overrides.get(name)),
                parameters.get(name, {}).get("unit"),
            )
            for name in effective_overrides.keys() | declared_overrides.keys()
        },
        "schedules": schedules,
        "solver": solver,
        "sampler": {
            **_fields(preflight, ("sampler", "seed", "member_count")),
            **_record(
                resolved.get("sampler_options", preflight.get("sampler_options"))
            ),
            **_fields(
                command, ("sobol_base_samples", "sobol_replicates", "sobol_workers")
            ),
        },
        "analysis_inputs": {
            **_fields(preflight, ("observation_sources", "observed_outputs")),
            **_fields(
                task,
                (
                    "variables",
                    "parameters",
                    "priors",
                    "likelihood",
                    "method",
                    "morris",
                    "sobol",
                ),
            ),
            "dose": preflight.get("dose", command.get("dose")),
        },
        "outcome": dict(_record(payload.get("outcome"))),
    }


def _data(inputs: object, artifacts: Mapping[str, ArtifactRecord]) -> dict[str, object]:
    if not isinstance(inputs, list):
        raise BundleError("inputs/manifest.json must contain an array")
    data: dict[str, object] = {}
    for item in inputs:
        row = _record(item)
        logical_path = _text(row.get("original"))
        member = _text(row.get("bundle"))
        if (
            logical_path is None
            or member is None
            or member not in artifacts
            or logical_path in data
        ):
            raise BundleError("invalid captured input binding in inputs/manifest.json")
        artifact = artifacts[member]
        data[logical_path] = {"sha256": artifact.sha256, "bytes": artifact.bytes}
    return data


def _parameter(expression: object, unit: object) -> dict[str, object]:
    source = _record(expression)
    value = source.get("value") if source.get("kind") == "number" else expression
    if (number := _number(value)) is not None:
        return {"value": number, "unit": source.get("unit") or unit}
    return {"expression": _spans_removed(expression), "unit": unit}


def _metrics(result: Mapping[str, object]) -> dict[tuple[str, str], _Quantity]:
    metrics = {
        (name, "value"): _Quantity.from_json(record)
        for name, record in _named(result.get("metrics")).items()
        if "value" in record
    }
    for name, summary in _record(result.get("metric_summary")).items():
        record = _record(summary)
        unit = _text(
            record.get("unit") or _record(result.get("metric_units")).get(name)
        )
        statistics = {
            **_fields(record, ("mean", "std")),
            **{
                f"quantile {level}": value
                for level, value in _record(record.get("quantiles")).items()
            },
        }
        metrics.update(
            {
                (name, statistic): _Quantity(_number(value), unit)
                for statistic, value in statistics.items()
            }
        )
    return metrics


def _metric_window(
    preflight: Mapping[str, object], task: Mapping[str, object]
) -> tuple[float, float] | None:
    times = _record(preflight.get("metric_grid")).get("nominal_times")
    if isinstance(times, list) and times:
        start, stop = _number(times[0]), _number(times[-1])
        if start is not None and stop is not None:
            return start, stop
    # The direct metric route does not serialize the forward preflight.
    # Its literal bounds still give the same horizon as the metric solver.
    if not preflight:
        schedule = task.get("metric_times")
        if isinstance(schedule, dict):
            bounds = [schedule.get("until")]
        elif isinstance(schedule, list) and schedule:
            bounds = list(schedule)
        else:
            bounds = [
                time
                for report in _named(task.get("reports")).values()
                for time in [*_items(report.get("at_times")), report.get("until")]
                if time is not None
            ]
        bounds.extend(
            time
            for metric in _named(task.get("metrics")).values()
            if (time := metric.get("time")) is not None
        )
        end = 0.0
        for time in bounds:
            if (value := _constant_time(time)) is None:
                return None
            end = max(end, value)
        if end > 0:
            return 0.0, end
    return None


def _compare_runs(left: _Run, right: _Run) -> dict[str, object]:
    changes: dict[str, list[dict[str, object]]] = {}
    for section, before in left.sections.items():
        after = right.sections[section]
        changes[section] = [
            {"name": name, "left": before.get(name), "right": after.get(name)}
            for name in sorted(before.keys() | after.keys())
            if before.get(name) != after.get(name)
        ]
    for section in ("parameters", "overrides"):
        for row in changes[section]:
            if delta := _quantity_delta(
                _Quantity.from_json(row["left"]), _Quantity.from_json(row["right"])
            ):
                row.update(delta)
    metrics = [
        _metric_delta(left, right, key)
        for key in sorted(left.metrics.keys() | right.metrics.keys())
    ]
    return {
        "left": left.identity(),
        "right": right.identity(),
        "changes": changes,
        "metrics": metrics,
        "metric_note": None
        if metrics
        else "No scalar metrics or distribution summaries were captured.",
    }


def _metric_delta(left: _Run, right: _Run, key: tuple[str, str]) -> dict[str, object]:
    name, statistic = key
    before, after = left.metrics.get(key), right.metrics.get(key)
    row: dict[str, object] = {
        "name": name,
        "statistic": statistic,
        "left": None if before is None else before.to_json(),
        "right": None if after is None else after.to_json(),
        "delta": None,
    }
    if before is None or after is None:
        return {**row, "reason": "Metric is missing from one bundle."}
    if before.value is None or after.value is None:
        return {**row, "reason": "A metric value is unavailable."}
    if reason := _basis_difference(left, right, name):
        return {**row, "reason": reason}
    if before.unit is None or after.unit is None:
        return {**row, "reason": "Metric units were not resolved in both bundles."}
    delta = _quantity_delta(before, after, spread=statistic == "std")
    if delta is None:
        return {**row, "reason": "Metric units do not have a finite common basis."}
    return {**row, **delta}


def _quantity_delta(
    before: _Quantity, after: _Quantity, *, spread: bool = False
) -> dict[str, object] | None:
    if (
        before.value is None
        or after.value is None
        or before.unit is None
        or after.unit is None
    ):
        return None
    units = default_unit_system()
    try:
        unit = units.parse(units.difference_unit(before.unit)).canonical
        units.difference_unit(after.unit)
        if spread:
            factor, offset = (
                units.difference_conversion_factor(after.unit, before.unit),
                0.0,
            )
        else:
            factor, offset = units.conversion_parameters(after.unit, before.unit)
        converted = after.value * factor + offset
        delta = converted - before.value
        if not all(math.isfinite(value) for value in (converted, delta)):
            raise UnitError("non-finite converted metric")
    except (UnitError, ArithmeticError):
        return None
    return {
        "right_in_left_unit": converted,
        "delta": {"value": delta, "unit": unit},
    }


def _basis_difference(left: _Run, right: _Run, name: str) -> str | None:
    if left.kind != right.kind:
        return "Analysis kinds differ."
    before, after = left.definitions.get(name), right.definitions.get(name)
    if before is None or after is None:
        return "A captured metric definition is unavailable."
    if _fields(before, ("function", "expression")) != _fields(
        after, ("function", "expression")
    ):
        return "Metric definitions differ."
    if before.get("time") is not None or after.get("time") is not None:
        first_time = _constant_time(before.get("time"))
        second_time = _constant_time(after.get("time"))
        if first_time is None or second_time is None:
            return "A common point evaluation time could not be established."
        if not _same_times(
            (first_time,),
            left.clock,
            (second_time,),
            right.clock,
        ):
            return "Metric evaluation times differ."
    elif left.window is None or right.window is None:
        return "A common metric time window could not be established."
    elif not _same_times(left.window, left.clock, right.window, right.clock):
        return "Metric time windows differ."
    return None


def _constant_time(value: object) -> float | None:
    """Read a literal in the model clock, including the compiler's unit scale."""
    expression = _record(value)
    if expression.get("kind") == "number":
        return _number(expression.get("value"))
    if expression.get("kind") == "binary_op" and expression.get("operator") == "*":
        left = _constant_time(expression.get("left"))
        right = _constant_time(expression.get("right"))
        if (
            left is not None
            and right is not None
            and math.isfinite(product := left * right)
        ):
            return product
    return None


def _same_times(
    left: tuple[float, ...],
    left_clock: str | None,
    right: tuple[float, ...],
    right_clock: str | None,
) -> bool:
    if left_clock is None or right_clock is None:
        return False
    try:
        factor, offset = default_unit_system().conversion_parameters(
            right_clock, left_clock
        )
    except UnitError:
        return False
    return all(
        math.isclose(a, b * factor + offset, rel_tol=1e-12)
        for a, b in zip(left, right, strict=True)
    )


def _record(value: object) -> Mapping[str, object]:
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return value
    return {}


def _named(value: object) -> dict[str, Mapping[str, object]]:
    result: dict[str, Mapping[str, object]] = {}
    for item in _items(value):
        row = _record(item)
        if isinstance(name := row.get("name"), str):
            result[name] = row
    return result


def _items(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _fields(record: Mapping[str, object], fields: tuple[str, ...]) -> dict[str, object]:
    return {key: _spans_removed(record[key]) for key in fields if key in record}


def _spans_removed(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: _spans_removed(item) for key, item in value.items() if key != "span"
        }
    if isinstance(value, list):
        return [_spans_removed(item) for item in value]
    return value


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _number(value: object) -> float | None:
    return (
        float(value)
        if isinstance(value, int | float) and not isinstance(value, bool)
        else None
    )
