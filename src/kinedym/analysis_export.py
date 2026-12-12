from __future__ import annotations

import csv
import json
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from shutil import copyfileobj
from typing import Any
from xml.dom.minidom import parseString
from zipfile import ZipFile, ZipInfo

import numpy as np

from kinedym.study_models import StudyModelError

TableRow = Mapping[str, str | int | float | bool | None]
type CsvCell = str | int | float | bool | None


def write_study_csv(
    study_root: str | Path,
    destination: str | Path,
    headers: tuple[str, ...],
    rows: Iterable[tuple[CsvCell, ...]],
) -> tuple[Path, int]:
    """Write a complete export before replacing its destination."""
    root = Path(study_root).resolve()
    target = Path(destination).absolute()
    if target.parent.resolve().is_relative_to(root) or target.resolve().is_relative_to(
        root
    ):
        raise StudyModelError("choose a CSV destination outside the Study")
    count = 0
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        temporary = Path(directory) / target.name
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            for row in rows:
                writer.writerow(row)
                count += 1
        temporary.replace(target)
    return target, count


def write_json(path: str | Path, payload: object) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def write_csv(path: str | Path, rows: Iterable[TableRow]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    materialized = list(rows)
    fieldnames = _fieldnames(materialized)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(materialized)


def write_xlsx(
    path: str | Path, rows: Iterable[TableRow], *, sheet: str = "data"
) -> None:
    try:
        from openpyxl import Workbook
    except ImportError as error:
        msg = "write_xlsx requires openpyxl. Install Kinedym with the xlsx extra."
        raise RuntimeError(msg) from error

    # Excel's own sheet-name limit is 31 characters; raise a clear error
    # here rather than letting openpyxl's less legible one surface (this
    # only matters when write_xlsx is called directly -- export_tables
    # below already truncates to 31 before calling it).
    if len(sheet) > 31:
        msg = f"sheet name {sheet!r} exceeds Excel's 31-character limit"
        raise ValueError(msg)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    materialized = list(rows)
    fieldnames = _fieldnames(materialized)
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = sheet
    worksheet.append(fieldnames)
    for row in materialized:
        worksheet.append([row.get(field) for field in fieldnames])
    # Workbooks with the same cells must compare byte for byte in bundle replay.
    # openpyxl writes the current time into both core properties and ZIP entries.
    zip_epoch = (1980, 1, 1, 0, 0, 0)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        original = Path(directory) / "workbook.xlsx"
        normalized = Path(directory) / "export.xlsx"
        workbook.save(original)
        with ZipFile(original) as source, ZipFile(normalized, "w") as destination:
            for member in source.infolist():
                entry = ZipInfo(member.filename, date_time=zip_epoch)
                entry.compress_type = member.compress_type
                if entry.filename == "docProps/core.xml":
                    with parseString(source.read(member)) as properties:
                        for name in ("created", "modified"):
                            (element,) = properties.getElementsByTagNameNS(
                                "http://purl.org/dc/terms/", name
                            )
                            if element.firstChild is not None:
                                element.removeChild(element.firstChild)
                            element.appendChild(
                                properties.createTextNode("1980-01-01T00:00:00Z")
                            )
                        destination.writestr(entry, properties.toxml(encoding="utf-8"))
                else:
                    entry.file_size = member.file_size
                    with (
                        source.open(member) as content,
                        destination.open(entry, "w") as output,
                    ):
                        copyfileobj(content, output)
        normalized.replace(target)


def export_tables(
    stem: str | Path,
    tables: Mapping[str, Iterable[TableRow]],
    *,
    formats: Iterable[str],
) -> tuple[Path, ...]:
    stem_path = Path(stem)
    output_formats = tuple(formats)
    unsupported = [
        output_format
        for output_format in output_formats
        if output_format not in {"json", "csv", "xlsx"}
    ]
    if unsupported:
        raise ValueError(f"unsupported export format {unsupported[0]!r}")
    written: list[Path] = []
    for name, rows in tables.items():
        materialized = list(rows)
        for output_format in output_formats:
            path = stem_path.with_name(f"{stem_path.name}_{name}.{output_format}")
            if output_format == "json":
                write_json(path, materialized)
            elif output_format == "csv":
                write_csv(path, materialized)
            elif output_format == "xlsx":
                write_xlsx(path, materialized, sheet=name[:31] or "data")
            written.append(path)
    return tuple(written)


def _fieldnames(rows: list[TableRow]) -> list[str]:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    return fields


def _json_default(value: Any) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "to_json"):
        return value.to_json()
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")
