from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from kinedym.source import SourceSpan


class TokenKind(StrEnum):
    IDENT = "ident"
    NUMBER = "number"
    STRING = "string"
    UNIT = "unit"
    PLUS = "+"
    MINUS = "-"
    STAR = "*"
    SLASH = "/"
    CARET = "^"
    EQUAL = "="
    PLUS_EQUAL = "+="
    MINUS_EQUAL = "-="
    ARROW = "->"
    TILDE = "~"
    LESS = "<"
    LESS_EQUAL = "<="
    GREATER = ">"
    GREATER_EQUAL = ">="
    EQUAL_EQUAL = "=="
    BANG_EQUAL = "!="
    LBRACE = "{"
    RBRACE = "}"
    LPAREN = "("
    RPAREN = ")"
    LBRACKET = "["
    RBRACKET = "]"
    COMMA = ","
    DOT = "."
    COLON = ":"
    APOSTROPHE = "'"
    NEWLINE = "newline"
    EOF = "eof"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class Token:
    kind: TokenKind
    text: str
    span: SourceSpan
