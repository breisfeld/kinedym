"""Readable terminal summaries of structured command results."""

import json
from collections.abc import Mapping

from kinedym.presentation import format_number, quantity_label


def format_payload(title: str, payload: Mapping[str, object]) -> str:
    outcome = _record(payload.get("outcome"))
    status = outcome.get("status")
    if not isinstance(status, str):
        status = "failed" if payload.get("ok") is False else "succeeded"
    if title == "Run" and "plan" in payload:
        title = "Run preflight"
    lines = [f"{title} · {status}"]

    plan = _record(payload.get("plan"))
    result = _record(payload.get("result", payload.get("scenario")))
    trajectory = _record(payload.get("trajectory", payload))
    preflight = _record(plan.get("preflight", payload.get("preflight")))
    model = payload.get(
        "model", plan.get("model", trajectory.get("model", result.get("model_name")))
    )
    analysis = payload.get("task", plan.get("name", result.get("task_name")))
    if isinstance(model, str):
        lines.append(f"Model: {model}")
    if isinstance(analysis, str):
        lines.append(f"Analysis: {analysis}")

    times = trajectory.get("times")
    time_unit = trajectory.get("time_unit", preflight.get("time_unit"))
    grid = _record(preflight.get("report_grid"))
    if isinstance(times, list) and times:
        start, stop = _scalar(times[0]), _scalar(times[-1])
        interval = quantity_label(
            f"{start} to {stop}", time_unit if isinstance(time_unit, str) else None
        )
        lines.append(f"Time: {len(times)} points, {interval}")
    elif isinstance(grid.get("requested_points"), int):
        start, stop = _scalar(grid.get("first_time")), _scalar(grid.get("last_time"))
        interval = quantity_label(
            f"{start} to {stop}", time_unit if isinstance(time_unit, str) else None
        )
        lines.append(f"Report grid: {grid['requested_points']} points, {interval}")
    outputs = _record(trajectory.get("outputs"))
    reports = grid.get("reports")
    report_units: dict[str, str | None] = {}
    if isinstance(reports, list):
        for report in reports:
            row = _record(report)
            name, unit = row.get("output"), row.get("unit")
            if isinstance(name, str):
                report_units[name] = unit if isinstance(unit, str) else None
    labels = [
        quantity_label(name, report_units.get(name))
        for name in (outputs or report_units)
    ]
    if labels:
        suffix = f" and {len(labels) - 8} more" if len(labels) > 8 else ""
        lines.append(f"Outputs: {', '.join(labels[:8])}{suffix}")

    for fields in (
        preflight,
        _record(result.get("run_metadata", trajectory.get("run_metadata"))),
    ):
        details = [
            f"{label}: {text}"
            for key, label in (
                ("integrator", "Integrator"),
                ("sampler", "Sampler"),
                ("seed", "Seed"),
                ("member_count", "Members"),
                ("observation_count", "Observations"),
            )
            if (text := _scalar(fields.get(key))) is not None
        ]
        lines.extend(detail for detail in details if detail not in lines)

    metrics = result.get("metrics")
    if isinstance(metrics, list):
        for raw in metrics[:12]:
            metric = _record(raw)
            name, value, unit = (
                metric.get("name"),
                metric.get("value"),
                metric.get("unit"),
            )
            if isinstance(name, str):
                display = _scalar(value) or "Unavailable"
                label = quantity_label(display, unit if isinstance(unit, str) else None)
                lines.append(f"{name}: {label}")

    if "scientific" in payload:
        _append_bundle_comparison(lines, payload)
    _append_summary_fields(lines, payload)
    _append_diagnostics(lines, payload, outcome)
    return "\n".join(lines)


def _append_bundle_comparison(lines: list[str], payload: Mapping[str, object]) -> None:
    comparison = _record(payload["scientific"])
    for side in ("left", "right"):
        verified = _scalar(payload.get(f"{side}_verified"))
        run = _record(comparison.get(side))
        identity = " / ".join(
            label
            for key in ("kind", "model", "task")
            if isinstance(label := run.get(key), str)
        )
        context = " · ".join(
            text for text in (identity, _scalar(run.get("status"))) if text
        )
        label = f"{side.capitalize()} bundle verified: {verified}"
        lines.append(f"{label} · {context}" if context else label)
    if not comparison:
        return

    changes = _record(comparison.get("changes"))
    for key, label in (
        ("parameters", "Model parameters"),
        ("overrides", "Parameter overrides"),
        ("schedules", "Schedules"),
        ("data", "Data identities"),
        ("solver", "Effective solver settings"),
        ("sampler", "Effective sampler settings"),
        ("analysis_inputs", "Other analysis inputs"),
        ("outcome", "Run outcome"),
    ):
        rows = changes.get(key)
        if not isinstance(rows, list) or not rows:
            continue
        lines.append(label)
        for item in rows[:12]:
            row = _record(item)
            delta = row.get("delta")
            ending = (
                f" · difference {_bundle_value(delta)}" if delta is not None else ""
            )
            lines.append(
                f"  {row['name']}: {_bundle_value(row.get('left'))} → "
                f"{_bundle_value(row.get('right'))}{ending}"
            )
        if len(rows) > 12:
            lines.append(f"  {len(rows) - 12} more in JSON output")

    if isinstance(note := comparison.get("metric_note"), str):
        lines.append(note)
    if isinstance(rows := comparison.get("metrics"), list) and rows:
        lines.append("Metrics")
        for item in rows[:12]:
            row = _record(item)
            statistic = f" ({row['statistic']})" if row["statistic"] != "value" else ""
            ending = _scalar(row.get("reason")) or (
                f"difference {_bundle_value(row.get('delta'))}"
            )
            lines.append(
                f"  {row['name']}{statistic}: {_bundle_value(row.get('left'))} → "
                f"{_bundle_value(row.get('right'))} · {ending}"
            )
        if len(rows) > 12:
            lines.append(f"  {len(rows) - 12} more in JSON output")


def _bundle_value(value: object) -> str:
    if value is None:
        return "Unavailable"
    row = _record(value)
    if "value" in row and "unit" in row:
        unit = row["unit"]
        return quantity_label(
            _scalar(row["value"]) or "Unavailable",
            unit if isinstance(unit, str) else None,
        )
    if (text := _scalar(value)) is not None:
        return text
    rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return rendered if len(rendered) <= 180 else f"{rendered[:177]}…"


def _append_summary_fields(lines: list[str], payload: Mapping[str, object]) -> None:
    for key, label in (
        ("root", "Study"),
        ("archive", "Archive"),
        ("path", "Path"),
        ("bundle", "Result bundle"),
        ("match", "Replay match"),
        ("runtime_mode", "Replay runtime"),
        ("verified", "Verified"),
        ("difference_count", "Differences"),
        ("total", "Total records"),
        ("run_id", "Run"),
        ("configuration_id", "Analysis ID"),
    ):
        value = _scalar(payload.get(key))
        if value is not None:
            lines.append(f"{label}: {value}")
    study = _record(payload.get("study"))
    if isinstance(name := study.get("name"), str):
        lines.append(f"Study name: {name}")
    manifest = _record(payload.get("manifest"))
    if isinstance(bundle_id := manifest.get("bundle_id"), str):
        lines.append(f"Bundle: {bundle_id}")
        lines.append(f"Artifacts: {len(_record(manifest.get('artifacts')))}")
        if isinstance(mode := _record(manifest.get("run")).get("runtime_mode"), str):
            lines.append(f"Replay runtime: {mode}")
    for key, label in (
        ("analysis", "Analysis"),
        ("run", "Run"),
        ("model", "Model"),
        ("version", "Version"),
    ):
        if (identity := _identity(_record(payload.get(key)))) is not None:
            lines.append(f"{label}: {identity}")
    for key, label in (
        ("tasks", "Analyses"),
        ("models", "Models"),
        ("datasets", "Datasets"),
        ("analyses", "Analyses"),
        ("versions", "Versions"),
        ("entries", "History"),
        ("runs", "Runs"),
        ("artifacts", "Artifacts"),
        ("written_files", "Written files"),
        ("plot_files", "Figures"),
        ("recovery", "Recovery actions"),
        ("added", "Added artifacts"),
        ("removed", "Removed artifacts"),
        ("changed", "Changed artifacts"),
    ):
        values = payload.get(key)
        if not isinstance(values, list):
            continue
        lines.append(f"{label}: {len(values)}")
        for value in values[:12]:
            row = _record(value)
            description = (
                _scalar(value)
                or _identity(row)
                or _scalar(row.get("message") or row.get("path") or row.get("id"))
            )
            if description is not None:
                kind = _scalar(row.get("kind", row.get("state")))
                ending = "" if kind is None else f" ({kind})"
                lines.append(f"  {description}{ending}")
        if len(values) > 12:
            lines.append(f"  {len(values) - 12} more")
    generated = _record(payload.get("generated_project")).get("files")
    if isinstance(generated, list):
        for file in generated:
            if isinstance(path := _record(file).get("path"), str):
                lines.append(f"Generated: {path}")
    translation = _record(payload.get("translation"))
    if isinstance(suggested := translation.get("runs"), list):
        lines.append(f"Suggested runs: {len(suggested)}")
        if "written_files" not in payload:
            lines.append(
                "Use --output to write the translated DSL and auxiliary files."
            )
    contracts = _record(payload.get("contracts"))
    for key in ("solvers", "samplers"):
        entries = contracts.get(key)
        if isinstance(entries, list):
            names = [
                name
                for entry in entries
                if isinstance(name := _record(entry).get("name"), str)
            ]
            if names:
                lines.append(f"{key.capitalize()}: {', '.join(names)}")


def _identity(row: Mapping[str, object]) -> str | None:
    configuration = _record(row.get("configuration"))
    metadata = _record(row.get("metadata"))
    name = _scalar(
        configuration.get("name")
        or metadata.get("simulation_name")
        or metadata.get("name")
        or row.get("name")
    )
    identifier = _scalar(
        configuration.get("configuration_id")
        or metadata.get("run_id")
        or metadata.get("model_revision_id")
        or row.get("model_id")
        or row.get("version_id")
    )
    return f"{name} ({identifier})" if name and identifier else name or identifier


def _append_diagnostics(
    lines: list[str],
    payload: Mapping[str, object],
    outcome: Mapping[str, object],
) -> None:
    seen: set[str] = set()
    diagnostics = payload.get("diagnostics")
    if isinstance(diagnostics, list):
        for raw in diagnostics:
            diagnostic = _record(raw)
            code, message = diagnostic.get("code"), diagnostic.get("message")
            if not isinstance(code, str) or not isinstance(message, str):
                continue
            span = _record(diagnostic.get("span"))
            start = _record(span.get("start"))
            filename = span.get("filename")
            where = (
                f" {filename}:{start.get('line')}:{start.get('column')}"
                if isinstance(filename, str)
                else ""
            )
            lines.append(f"{code}{where} {message}")
            seen.add(message)
    for messages in (
        payload.get("errors"),
        payload.get("warnings"),
        outcome.get("reasons"),
    ):
        if isinstance(messages, list):
            for message in messages:
                if isinstance(message, str) and message not in seen:
                    lines.append(message)
                    seen.add(message)


def _record(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        return {}
    return {key: item for key, item in value.items() if isinstance(key, str)}


def _scalar(value: object) -> str | None:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return format_number(value)
    if isinstance(value, str | int):
        return str(value)
    return None
