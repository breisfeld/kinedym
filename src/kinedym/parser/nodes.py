from __future__ import annotations

from dataclasses import dataclass

from kinedym.lexer import Token
from kinedym.source import SourceSpan


@dataclass(frozen=True, slots=True)
class StatementNode:
    tokens: tuple[Token, ...]
    span: SourceSpan

    @property
    def text(self) -> str:
        return " ".join(token.text for token in self.tokens if token.text.strip())


@dataclass(frozen=True, slots=True)
class BlockNode:
    header: tuple[Token, ...]
    body: tuple[BlockNode | StatementNode, ...]
    span: SourceSpan

    @property
    def header_text(self) -> str:
        return " ".join(token.text for token in self.header)

    @property
    def kind(self) -> str:
        if not self.header:
            return ""
        return self.header[0].text

    @property
    def name(self) -> str | None:
        if len(self.header) < 2:
            return None
        return self.header[1].text


@dataclass(frozen=True, slots=True)
class DocumentNode:
    body: tuple[BlockNode | StatementNode, ...]
    span: SourceSpan
