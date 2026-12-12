from __future__ import annotations

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.lexer.tokens import Token, TokenKind
from kinedym.results import ParseResult
from kinedym.source import SourceFile


def lex(source: SourceFile) -> ParseResult[tuple[Token, ...]]:
    scanner = _Scanner(source)
    tokens = scanner.scan_tokens()
    return ParseResult(value=tuple(tokens), diagnostics=tuple(scanner.diagnostics))


class _Scanner:
    def __init__(self, source: SourceFile) -> None:
        self.source = source
        self.text = source.text
        self.current = 0
        self.diagnostics: list[Diagnostic] = []

    def scan_tokens(self) -> list[Token]:
        tokens: list[Token] = []
        while not self._is_at_end:
            token = self._scan_token()
            if token is not None:
                tokens.append(token)

        eof_span = self.source.span(len(self.text), len(self.text))
        tokens.append(Token(TokenKind.EOF, "", eof_span))
        return tokens

    @property
    def _is_at_end(self) -> bool:
        return self.current >= len(self.text)

    def _scan_token(self) -> Token | None:
        char = self._advance()
        start = self.current - 1

        match char:
            case " " | "\r" | "\t":
                return None
            case "\n":
                return self._token(TokenKind.NEWLINE, start)
            case "#":
                self._skip_comment()
                return None
            case "+":
                return self._single_or_compound(
                    start, "=", TokenKind.PLUS_EQUAL, TokenKind.PLUS
                )
            case "-":
                if self._match(">"):
                    return self._token(TokenKind.ARROW, start)
                return self._single_or_compound(
                    start, "=", TokenKind.MINUS_EQUAL, TokenKind.MINUS
                )
            case "*":
                return self._token(TokenKind.STAR, start)
            case "/":
                return self._token(TokenKind.SLASH, start)
            case "^":
                return self._token(TokenKind.CARET, start)
            case "=":
                return self._single_or_compound(
                    start, "=", TokenKind.EQUAL_EQUAL, TokenKind.EQUAL
                )
            case "<":
                return self._single_or_compound(
                    start, "=", TokenKind.LESS_EQUAL, TokenKind.LESS
                )
            case ">":
                return self._single_or_compound(
                    start, "=", TokenKind.GREATER_EQUAL, TokenKind.GREATER
                )
            case "!":
                if self._match("="):
                    return self._token(TokenKind.BANG_EQUAL, start)
                span = self.source.span(start, self.current)
                self.diagnostics.append(
                    Diagnostic(
                        code="LEX001",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            "unexpected character '!'; use '!=' or the 'not' keyword"
                        ),
                        span=span,
                    )
                )
                return Token(TokenKind.ERROR, char, span)
            case "~":
                return self._token(TokenKind.TILDE, start)
            case "{":
                return self._token(TokenKind.LBRACE, start)
            case "}":
                return self._token(TokenKind.RBRACE, start)
            case "(":
                return self._token(TokenKind.LPAREN, start)
            case ")":
                return self._token(TokenKind.RPAREN, start)
            case "[":
                # A bracketed comma-separated pair is a sensitivity interval;
                # ordinary bracketed text remains a unit annotation.
                end = self.current
                bracket_depth = 0
                has_top_level_comma = False
                while end < len(self.text) and self.text[end] != "\n":
                    if self.text[end] == "[":
                        bracket_depth += 1
                    elif self.text[end] == "]":
                        if bracket_depth == 0:
                            break
                        bracket_depth -= 1
                    elif self.text[end] == "," and bracket_depth == 0:
                        has_top_level_comma = True
                    end += 1
                if has_top_level_comma:
                    return self._token(TokenKind.LBRACKET, start)
                return self._unit(start)
            case "]":
                return self._token(TokenKind.RBRACKET, start)
            case ",":
                return self._token(TokenKind.COMMA, start)
            case ".":
                if self._peek().isdigit():
                    return self._number(start, leading_dot=True)
                return self._token(TokenKind.DOT, start)
            case ":":
                return self._token(TokenKind.COLON, start)
            case "'":
                return self._token(TokenKind.APOSTROPHE, start)
            case '"':
                return self._string(start)
            case _:
                if char.isalpha() or char == "_":
                    return self._identifier(start)
                if char.isdigit():
                    return self._number(start)

                span = self.source.span(start, self.current)
                self.diagnostics.append(
                    Diagnostic(
                        code="LEX001",
                        severity=DiagnosticSeverity.ERROR,
                        message=f"unexpected character {char!r}",
                        span=span,
                    )
                )
                return Token(TokenKind.ERROR, char, span)

    def _advance(self) -> str:
        char = self.text[self.current]
        self.current += 1
        return char

    def _peek(self) -> str:
        if self._is_at_end:
            return "\0"
        return self.text[self.current]

    def _peek_next(self) -> str:
        if self.current + 1 >= len(self.text):
            return "\0"
        return self.text[self.current + 1]

    def _match(self, expected: str) -> bool:
        if self._is_at_end or self.text[self.current] != expected:
            return False
        self.current += 1
        return True

    def _token(self, kind: TokenKind, start: int) -> Token:
        return Token(
            kind,
            self.text[start : self.current],
            self.source.span(start, self.current),
        )

    def _single_or_compound(
        self,
        start: int,
        expected: str,
        compound: TokenKind,
        single: TokenKind,
    ) -> Token:
        kind = compound if self._match(expected) else single
        return self._token(kind, start)

    def _skip_comment(self) -> None:
        while not self._is_at_end and self._peek() != "\n":
            self._advance()

    def _identifier(self, start: int) -> Token:
        while self._peek().isalnum() or self._peek() == "_":
            self._advance()
        return self._token(TokenKind.IDENT, start)

    def _number(self, start: int, *, leading_dot: bool = False) -> Token:
        if leading_dot:
            # The leading '.' (and the digit that triggered this call) were
            # already consumed by the caller, so the digits right here are
            # the fractional part -- there is no separate integer part to
            # scan for, and a second '.' must not be treated as another
            # fraction-start (that produced malformed tokens like ".5.6").
            while self._peek().isdigit():
                self._advance()
        else:
            while self._peek().isdigit():
                self._advance()

            if self._peek() == "." and self._peek_next().isdigit():
                self._advance()
                while self._peek().isdigit():
                    self._advance()

        if self._peek() in {"e", "E"}:
            exponent_start = self.current
            self._advance()
            if self._peek() in {"+", "-"}:
                self._advance()
            if self._peek().isdigit():
                while self._peek().isdigit():
                    self._advance()
            else:
                self.current = exponent_start

        return self._token(TokenKind.NUMBER, start)

    def _string(self, start: int) -> Token:
        while not self._is_at_end and self._peek() not in {'"', "\n"}:
            if self._peek() == "\\":
                self._advance()
                if self.current >= len(self.text):
                    # A trailing backslash with nothing after it (source
                    # ends mid-escape, no closing quote): stop here rather
                    # than let the unconditional advance below run past the
                    # end of the source text. The unterminated-string check
                    # right after this loop reports it correctly.
                    break
            self._advance()

        if self._is_at_end or self._peek() == "\n":
            span = self.source.span(start, self.current)
            self.diagnostics.append(
                Diagnostic(
                    code="LEX002",
                    severity=DiagnosticSeverity.ERROR,
                    message="unterminated string literal",
                    span=span,
                )
            )
            return Token(TokenKind.ERROR, self.text[start : self.current], span)

        self._advance()
        return self._token(TokenKind.STRING, start)

    def _unit(self, start: int) -> Token:
        while not self._is_at_end and self._peek() not in {"]", "\n"}:
            self._advance()

        if self._is_at_end or self._peek() == "\n":
            span = self.source.span(start, self.current)
            self.diagnostics.append(
                Diagnostic(
                    code="LEX003",
                    severity=DiagnosticSeverity.ERROR,
                    message="unterminated unit annotation",
                    span=span,
                )
            )
            return Token(TokenKind.ERROR, self.text[start : self.current], span)

        self._advance()
        return self._token(TokenKind.UNIT, start)
