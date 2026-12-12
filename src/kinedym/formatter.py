"""Source formatting with comments and explicit continuation preserved."""

from collections.abc import Iterator
from dataclasses import dataclass

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.dsl_syntax import LOGICAL_OPERATORS
from kinedym.lexer import Token, TokenKind
from kinedym.lexer.scanner import lex
from kinedym.parser.nodes import BlockNode, DocumentNode, StatementNode
from kinedym.parser.parser import parse_tokens
from kinedym.results import Result
from kinedym.source import SourceFile


def format_source(source: SourceFile) -> Result[str]:
    """Format lexical/structural syntax without resolving or running a model.

    Keep authored expression line breaks, comments, and token spelling, except
    that `a + -b` is written `a - b`. Check the resulting tokens and
    block/statement boundaries before returning text.
    """
    scanned = lex(source)
    if not scanned.ok or scanned.value is None:
        return Result(value=None, diagnostics=scanned.diagnostics)
    parsed = parse_tokens(scanned.value)
    if not parsed.ok or parsed.value is None:
        return Result(value=None, diagnostics=parsed.diagnostics)
    formatted = _Formatter(
        source, _collapse_plus_minus(scanned.value), parsed.value
    ).render()
    rescanned = lex(SourceFile(source.filename, formatted))
    if rescanned.ok and rescanned.value is not None:
        reparsed = parse_tokens(rescanned.value)
        if (
            reparsed.ok
            and reparsed.value is not None
            and _structure(parsed.value.body) == _structure(reparsed.value.body)
        ):
            return Result(value=formatted)
    return Result(
        value=None,
        diagnostics=(
            Diagnostic(
                code="FORMAT001",
                severity=DiagnosticSeverity.ERROR,
                message="formatting could not preserve tokens and statement boundaries",
                span=parsed.value.span,
            ),
        ),
    )


_OPERAND_END = frozenset(
    {
        TokenKind.NUMBER,
        TokenKind.STRING,
        TokenKind.IDENT,
        TokenKind.UNIT,
        TokenKind.RPAREN,
        TokenKind.RBRACKET,
        TokenKind.APOSTROPHE,
    }
)
_PREFIX_KEYWORDS = LOGICAL_OPERATORS | {"return"}


def _ends_operand(token: Token | None) -> bool:
    """True when a following `+` or `-` is binary rather than a sign."""
    return (
        token is not None
        and token.kind in _OPERAND_END
        and token.text not in _PREFIX_KEYWORDS
    )


def _collapse_plus_minus(tokens: tuple[Token, ...]) -> tuple[Token, ...]:
    """Drop a binary `+` directly followed by a sign `-`: `a + -b` -> `a - b`.

    Both forms have the same value: a sign binds looser than `^` and
    distributes over `*` and `/`. The pair must be on one line, so removing
    the `+` never changes where a statement continues.
    """
    collapsed: list[Token] = []
    for index, token in enumerate(tokens):
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if (
            token.kind is TokenKind.PLUS
            and following is not None
            and following.kind is TokenKind.MINUS
            and _ends_operand(collapsed[-1] if collapsed else None)
        ):
            continue
        collapsed.append(token)
    return tuple(collapsed)


def _token_signature(tokens: tuple[Token, ...]) -> tuple[tuple[TokenKind, str], ...]:
    return tuple(
        (token.kind, token.text)
        for token in _collapse_plus_minus(tokens)
        if token.kind is not TokenKind.NEWLINE
    )


def _structure(items: tuple[BlockNode | StatementNode, ...]) -> tuple[object, ...]:
    return tuple(
        ("block", _token_signature(item.header), _structure(item.body))
        if isinstance(item, BlockNode)
        else ("statement", _token_signature(item.tokens))
        for item in items
    )


def _statements(
    items: tuple[BlockNode | StatementNode, ...],
) -> Iterator[StatementNode]:
    for item in items:
        if isinstance(item, BlockNode):
            yield from _statements(item.body)
        else:
            yield item


@dataclass(frozen=True)
class _Comment:
    text: str
    offset: int


def _with_comments(
    source: SourceFile, tokens: tuple[Token, ...]
) -> Iterator[Token | _Comment]:
    # The scanner omits comments, but their source gaps are unambiguous: string
    # and unit token spans already include any '#' characters they contain.
    end = 0
    for token in tokens:
        gap = source.text[end : token.span.start.offset]
        index = gap.find("#")
        if index >= 0:
            yield _Comment(gap[index:].rstrip(), end + index)
        yield token
        end = token.span.end.offset


class _Formatter:
    def __init__(
        self, source: SourceFile, tokens: tuple[Token, ...], document: DocumentNode
    ) -> None:
        self.source = source
        self.tokens = tokens
        self.statements = {
            statement.span.start.offset: statement.span.end.offset
            for statement in _statements(document.body)
        }
        self.statement_start = -1
        self.statement_end = -1
        self.depth = 0
        self.parens = 0
        self.lines: list[str] = []
        self.line = ""
        self.previous: Token | None = None
        self.unary = False
        self.boundary = False
        self.after_newline = False

    def render(self) -> str:
        for item in _with_comments(self.source, self.tokens):
            if isinstance(item, _Comment):
                if not self.line:
                    self.line = self._indent(item.offset)
                else:
                    self.line += "  "
                self.line += item.text
                self.after_newline = False
                continue
            if item.kind is TokenKind.EOF:
                break
            if item.kind is TokenKind.NEWLINE:
                if self.line:
                    self._flush()
                elif self.after_newline and self.lines and self.lines[-1]:
                    self.lines.append("")
                self.after_newline = True
                continue
            self.after_newline = False
            if self.boundary:
                self._flush()
                self.boundary = False
                self.previous = None
            if item.kind is TokenKind.RBRACE:
                self._flush()
                self.depth -= 1
                self.line = "  " * self.depth + "}"
                self.boundary = True
                continue
            if item.kind is TokenKind.LBRACE:
                self.line += " {"
                self.depth += 1
                self.boundary = True
                continue
            if item.span.start.offset in self.statements:
                self.statement_start = item.span.start.offset
                self.statement_end = self.statements[self.statement_start]
                self.previous = None
            closing = item.kind is TokenKind.RPAREN
            if not self.line:
                self.line = self._indent(item.span.start.offset, closing=closing)
            elif self._space_before(item):
                self.line += " "
            self.line += item.text
            self.unary = item.kind in {
                TokenKind.PLUS,
                TokenKind.MINUS,
            } and not _ends_operand(self.previous)
            if item.kind is TokenKind.LPAREN:
                self.parens += 1
            elif closing:
                self.parens -= 1
            self.previous = item
        self._flush()
        while self.lines and not self.lines[-1]:
            self.lines.pop()
        return "\n".join(self.lines) + "\n" if self.lines else ""

    def _indent(self, offset: int, *, closing: bool = False) -> str:
        continuation = max(0, self.parens - int(closing))
        if self.statement_start < offset < self.statement_end:
            continuation = max(0 if closing else 1, continuation)
        return "  " * (self.depth + continuation)

    def _flush(self) -> None:
        if self.line:
            self.lines.append(self.line.rstrip())
            self.line = ""

    def _space_before(self, token: Token) -> bool:
        previous = self.previous
        if previous is None:
            return False
        if token.kind in {
            TokenKind.COMMA,
            TokenKind.RPAREN,
            TokenKind.RBRACKET,
            TokenKind.DOT,
            TokenKind.APOSTROPHE,
            TokenKind.SLASH,
            TokenKind.CARET,
        }:
            return False
        if (
            previous.kind
            in {
                TokenKind.LPAREN,
                TokenKind.LBRACKET,
                TokenKind.DOT,
                TokenKind.SLASH,
                TokenKind.CARET,
            }
            or self.unary
        ):
            return False
        if token.kind is TokenKind.LPAREN:
            if previous.kind is TokenKind.UNIT:
                return False
            if previous.kind is TokenKind.IDENT:
                return previous.text in {
                    "return",
                    "and",
                    "or",
                    "not",
                    "at",
                    "every",
                    "until",
                }
        return True
