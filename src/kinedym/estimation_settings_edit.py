"""Translate estimation form values into edits of the selected DSL task."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from kinedym.estimation_validation import INTEGRATION_OPTION_SPECS
from kinedym.lexer.scanner import lex
from kinedym.parser.expressions import parse_expression
from kinedym.source import SourceFile, SourceSpan
from kinedym.task_settings_edit import (
    CallSettings,
    SettingsSourceEdit,
    edited_text,
    task_block,
    task_statements,
)

_BUDGET_FIELDS = ("profile", "chains", "draws", "tune", "seed", "max_draws")


@dataclass(frozen=True, slots=True)
class EstimationSettingsEdit:
    source: SourceFile
    integration: CallSettings
    sampler: CallSettings
    sampler_statement: SourceSpan

    @classmethod
    def read(cls, source: SourceFile, task_name: str) -> EstimationSettingsEdit:
        statements = task_statements(task_block(source, "estimation", task_name))
        sampler = CallSettings.read("sampler", statements, source)
        sampler_span = next(
            item.span for item in statements if item.tokens[0].text == "sampler"
        )
        return cls(
            source,
            CallSettings.read("integration", statements, source, default="auto"),
            sampler,
            sampler_span,
        )

    def integration_fields(self, solver: str) -> tuple[str, ...]:
        backend = self.integration.callee
        if backend == "auto":
            backend = (
                "scipy"
                if solver == "scipy"
                or {"method", "fixed_step"} & self.integration.options.keys()
                else "lsoda"
            )
        fields = INTEGRATION_OPTION_SPECS.get(backend)
        if fields is None:
            raise ValueError(f"The integration backend {backend!r} is unknown.")
        return tuple(
            key
            for key in fields
            if not key.startswith("sensitivity_")
            or self.sampler.callee in {"nuts", "hmc", "random_hmc"}
        )

    @property
    def sampler_fields(self) -> tuple[str, ...]:
        return _BUDGET_FIELDS

    def propose(
        self, integration: Mapping[str, str], sampler: Mapping[str, str]
    ) -> tuple[SettingsSourceEdit, ...]:
        for name, value in (*integration.items(), *sampler.items()):
            if value:
                tokens = lex(SourceFile(self.source.filename, value))
                if (
                    not tokens.ok
                    or tokens.value is None
                    or not parse_expression(tokens.value[:-1]).ok
                ):
                    raise ValueError(f"Enter one DSL value for {name}.")
        return tuple(
            sorted(
                (
                    *self.integration.edits(
                        self.source, integration, before=self.sampler_statement
                    ),
                    *self.sampler.edits(
                        self.source, sampler, before=self.sampler_statement
                    ),
                ),
                key=lambda edit: (edit.span.start.offset, edit.span.end.offset),
            )
        )

    def edited_text(self, edits: tuple[SettingsSourceEdit, ...]) -> str:
        return edited_text(self.source, edits)
