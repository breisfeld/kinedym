"""Typed keyboard shortcut registry for the desktop Workbench."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class ShortcutCommand(StrEnum):
    """Workbench commands that have application-level shortcuts."""

    OPEN_STUDY = "open_study"
    FIND_IN_STUDY = "find_in_study"
    RUN_ACTIVE_ANALYSIS = "run_active_analysis"
    COMPARE_RUNS = "compare_runs"
    COMPOSE_REPORT = "compose_report"
    VALIDATE_MODEL = "validate_model"
    SAVE_MODEL_REVISION = "save_model_revision"


@dataclass(frozen=True, slots=True)
class ShortcutSpec:
    """One documented keyboard binding."""

    command: ShortcutCommand
    sequence: str
    description: str


WORKBENCH_SHORTCUTS = (
    ShortcutSpec(ShortcutCommand.OPEN_STUDY, "Ctrl+O", "Open a Study"),
    ShortcutSpec(ShortcutCommand.FIND_IN_STUDY, "Ctrl+F", "Search the Study Explorer"),
    ShortcutSpec(
        ShortcutCommand.RUN_ACTIVE_ANALYSIS,
        "Ctrl+R",
        "Run the active analysis or model",
    ),
    ShortcutSpec(
        ShortcutCommand.COMPARE_RUNS,
        "Ctrl+Shift+C",
        "Compare the two selected Runs",
    ),
    ShortcutSpec(
        ShortcutCommand.COMPOSE_REPORT,
        "Ctrl+Shift+R",
        "Open the report composer",
    ),
    ShortcutSpec(
        ShortcutCommand.VALIDATE_MODEL,
        "Ctrl+Shift+V",
        "Validate the active model",
    ),
    ShortcutSpec(
        ShortcutCommand.SAVE_MODEL_REVISION,
        "Ctrl+S",
        "Save a new immutable model revision",
    ),
)


def validate_shortcuts(specs: Sequence[ShortcutSpec]) -> None:
    """Reject command and key-sequence conflicts before UI construction."""
    commands: set[ShortcutCommand] = set()
    sequences: set[str] = set()
    for spec in specs:
        normalized = spec.sequence.casefold().replace(" ", "")
        if spec.command in commands:
            raise ValueError(f"duplicate shortcut command: {spec.command}")
        if normalized in sequences:
            raise ValueError(f"duplicate shortcut sequence: {spec.sequence}")
        commands.add(spec.command)
        sequences.add(normalized)


def shortcut_for(command: ShortcutCommand) -> ShortcutSpec:
    """Return the validated binding for a Workbench command."""
    validate_shortcuts(WORKBENCH_SHORTCUTS)
    for spec in WORKBENCH_SHORTCUTS:
        if spec.command is command:
            return spec
    raise ValueError(f"no shortcut registered for {command}")
