"""Readout values and their authored locations, separate from Run inputs."""

from dataclasses import dataclass

from kinedym.source import SourceSpan


@dataclass(frozen=True, slots=True)
class EffectiveSetting:
    name: str
    value: str | int | float | bool
    origin: str
    unit: str | None = None
    span: SourceSpan | None = None
