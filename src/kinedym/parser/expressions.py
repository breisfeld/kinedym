from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from types import MappingProxyType

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.ir import (
    BinaryOperator,
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    NameIR,
    NumberIR,
    StringIR,
    UnaryOperator,
    UnaryOpIR,
    UnitLiteralIR,
)
from kinedym.lexer import Token, TokenKind
from kinedym.results import ParseResult
from kinedym.source import SourceSpan


def parse_expression(tokens: tuple[Token, ...]) -> ParseResult[ExpressionIR]:
    parser = _ExpressionParser(tokens)
    expression = parser.parse()
    return ParseResult(value=expression, diagnostics=tuple(parser.diagnostics))


def parse_forward_seed(tokens: tuple[Token, ...]) -> int | None:
    """Accept only seeds whose written integer equals the realized value."""
    expression = parse_expression(tokens)
    if not expression.ok or expression.value is None:
        return None
    return exact_seed_literal(expression.value, tokens)


def exact_seed_literal(
    expression: ExpressionIR, tokens: tuple[Token, ...]
) -> int | None:
    """Validate the exact spelling using the parsed number's source span."""
    if (
        not isinstance(expression, NumberIR)
        or expression.unit is not None
        or not math.isfinite(expression.value)
        or not expression.value.is_integer()
    ):
        return None
    literal = next(
        (
            token.text
            for token in tokens
            if token.kind is TokenKind.NUMBER and token.span == expression.span
        ),
        None,
    )
    if literal is None:
        return None
    try:
        exact = Decimal(literal)
    except InvalidOperation:
        return None
    realized = int(expression.value)
    if exact != realized or not 0 <= realized <= 2**63 - 1:
        return None
    return realized


_MAX_EXPRESSION_DEPTH = 80

# Calls whose arguments are `key -> value` rows (not a plain argument list),
# so they need `_finish_arrow_rows` rather than `_finish_call`.
_ARROW_ROW_CALLS = frozenset({"select", "spikes", "piecewise"})

_COMPARISON_TOKENS = (
    TokenKind.LESS,
    TokenKind.LESS_EQUAL,
    TokenKind.GREATER,
    TokenKind.GREATER_EQUAL,
    TokenKind.EQUAL_EQUAL,
    TokenKind.BANG_EQUAL,
)


class _ExpressionParser:
    def __init__(self, tokens: tuple[Token, ...]) -> None:
        self.tokens = tuple(
            token for token in tokens if token.kind is not TokenKind.NEWLINE
        )
        self.current = 0
        self.diagnostics: list[Diagnostic] = []
        self._depth = 0

    def parse(self) -> ExpressionIR | None:
        if self._is_at_end:
            self._error_at_end("expected expression")
            return None

        expression = self._or()
        if not self._is_at_end:
            self._error(self._peek(), f"unexpected token {self._peek().text!r}")
        return expression

    def _keyword(self, text: str) -> bool:
        # `and`/`or`/`not` are contextual keywords: the lexer emits them as
        # plain identifiers, and only their position (as an infix connective
        # or a prefix) makes them operators here. A bare reference to a name
        # spelled `and` still parses as a NameIR -- though declaring such a
        # name is rejected by the checker (CHECK016).
        return self._check(TokenKind.IDENT) and self._peek().text == text

    def _or(self) -> ExpressionIR:
        expression = self._and()
        while self._keyword("or"):
            self._advance()
            right = self._and()
            expression = BinaryOpIR(
                operator=BinaryOperator.OR,
                left=expression,
                right=right,
                span=_combine_spans(expression.span, right.span),
            )
        return expression

    def _and(self) -> ExpressionIR:
        expression = self._not_expr()
        while self._keyword("and"):
            self._advance()
            right = self._not_expr()
            expression = BinaryOpIR(
                operator=BinaryOperator.AND,
                left=expression,
                right=right,
                span=_combine_spans(expression.span, right.span),
            )
        return expression

    def _not_expr(self) -> ExpressionIR:
        if not self._keyword("not"):
            return self._comparison()
        # A chain of `not`s recurses here without passing through `_unary`,
        # so the shared depth guard has to be applied at this level too.
        self._depth += 1
        try:
            if self._depth > _MAX_EXPRESSION_DEPTH:
                message = "expression is too deeply nested"
                if self._is_at_end:
                    self._error_at_end(message)
                else:
                    self._error(self._peek(), message)
                return NameIR(parts=("<error>",), span=None)
            operator_token = self._advance()
            operand = self._not_expr()
            return UnaryOpIR(
                operator=UnaryOperator.NOT,
                operand=operand,
                span=_combine_spans(operator_token.span, operand.span),
            )
        finally:
            self._depth -= 1

    def _comparison(self) -> ExpressionIR:
        expression = self._sum()
        if not self._check(*_COMPARISON_TOKENS):
            return expression

        operator_token = self._advance()
        right = self._sum()
        expression = BinaryOpIR(
            operator=_binary_operator(operator_token.kind),
            left=expression,
            right=right,
            span=_combine_spans(expression.span, right.span),
        )

        if self._check(*_COMPARISON_TOKENS):
            # `a < b < c` almost never means `(a < b) < c`; require the
            # explicit `a < b and b < c`. Report once, then keep consuming
            # left-associatively so the parse ends cleanly rather than
            # cascading an "unexpected token" error on top of this one.
            self.diagnostics.append(
                Diagnostic(
                    code="PARSE_EXPR003",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        "comparison operators do not chain; write `a < b and b < c`"
                    ),
                    span=self._peek().span,
                )
            )
            while self._check(*_COMPARISON_TOKENS):
                chained_token = self._advance()
                chained_right = self._sum()
                expression = BinaryOpIR(
                    operator=_binary_operator(chained_token.kind),
                    left=expression,
                    right=chained_right,
                    span=_combine_spans(expression.span, chained_right.span),
                )
        return expression

    def _sum(self) -> ExpressionIR:
        expression = self._product()
        while self._match(TokenKind.PLUS, TokenKind.MINUS):
            operator_token = self._previous()
            right = self._product()
            expression = BinaryOpIR(
                operator=_binary_operator(operator_token.kind),
                left=expression,
                right=right,
                span=_combine_spans(expression.span, right.span),
            )
        return expression

    def _product(self) -> ExpressionIR:
        expression = self._unary()
        while self._match(TokenKind.STAR, TokenKind.SLASH):
            operator_token = self._previous()
            right = self._unary()
            expression = BinaryOpIR(
                operator=_binary_operator(operator_token.kind),
                left=expression,
                right=right,
                span=_combine_spans(expression.span, right.span),
            )
        return expression

    def _unary(self) -> ExpressionIR:
        # Every recursive-descent path that can add nesting depth --
        # parenthesized subexpressions, function-call arguments, and a
        # chain of unary signs -- passes through here at least once per
        # nesting level (parens/calls re-enter via _sum -> _product ->
        # _unary; a sign chain recurses into _unary directly), so this is
        # the one place a depth guard needs to live to catch all of them
        # and turn a deeply-nested/adversarial expression into a clean
        # diagnostic instead of an interpreter RecursionError.
        self._depth += 1
        try:
            if self._depth > _MAX_EXPRESSION_DEPTH:
                message = "expression is too deeply nested"
                if self._is_at_end:
                    self._error_at_end(message)
                else:
                    self._error(self._peek(), message)
                return NameIR(parts=("<error>",), span=None)

            # Unary +/- binds *looser* than power, so that "-2^2" parses as
            # "-(2^2)" (matching Python/conventional math notation) rather
            # than "(-2)^2". A leading sign therefore wraps a full power
            # expression, not just the primary that follows it.
            if self._match(TokenKind.PLUS, TokenKind.MINUS):
                operator_token = self._previous()
                operand = self._unary()
                return UnaryOpIR(
                    operator=(
                        UnaryOperator.PLUS
                        if operator_token.kind is TokenKind.PLUS
                        else UnaryOperator.MINUS
                    ),
                    operand=operand,
                    span=_combine_spans(operator_token.span, operand.span),
                )
            return self._power()
        finally:
            self._depth -= 1

    def _power(self) -> ExpressionIR:
        expression = self._primary()
        if self._match(TokenKind.UNIT):
            unit_token = self._previous()
            self._error(
                unit_token,
                f"use `convert(value, {unit_token.text})` within an expression "
                "or declare the unit on the left-hand side of an assignment",
            )
        if self._match(TokenKind.CARET):
            operator_token = self._previous()
            # Right side goes through _unary (not _power) so that both
            # right-associativity ("2^3^2" == "2^(3^2)") and a unary sign on
            # the exponent ("2^-3") work without double-parsing power.
            right = self._unary()
            expression = BinaryOpIR(
                operator=_binary_operator(operator_token.kind),
                left=expression,
                right=right,
                span=_combine_spans(expression.span, right.span),
            )
        return expression

    def _primary(self) -> ExpressionIR:
        if self._is_at_end:
            self._error_at_end("expected expression")
            return NameIR(parts=("<error>",), span=None)

        if self._match(TokenKind.NUMBER):
            token = self._previous()
            unit = None
            span = token.span
            if self._match(TokenKind.UNIT):
                unit_token = self._previous()
                unit = unit_token.text[1:-1].strip()
                span = _combine_spans(span, unit_token.span) or span
            try:
                value = float(token.text)
            except ValueError:
                self._error(token, f"invalid numeric literal {token.text!r}")
                value = 0.0
            return NumberIR(value=value, unit=unit, span=span)

        if self._match(TokenKind.STRING):
            token = self._previous()
            span = token.span
            # A string may carry a trailing [unit] annotation (e.g. an
            # estimation import time column: time = "t_min" [min]). StringIR
            # has no unit field, so the unit is recovered separately from the
            # raw tokens at lowering; here we only consume it so the string
            # parses cleanly instead of leaving a dangling [unit] that would
            # break the enclosing call's argument list.
            if self._match(TokenKind.UNIT):
                span = _combine_spans(span, self._previous().span) or span
            return StringIR(value=_unquote(token.text), span=span)

        if self._match(TokenKind.UNIT):
            token = self._previous()
            return UnitLiteralIR(
                unit=token.text[1:-1].strip(),
                span=token.span,
            )

        if self._match(TokenKind.IDENT):
            identifier = self._previous()
            parts = [identifier.text]
            while self._match(TokenKind.DOT):
                if not self._match(TokenKind.IDENT):
                    self._error(self._previous(), "expected identifier after '.'")
                    break
                parts.append(self._previous().text)

            name_span = _combine_spans(identifier.span, self._previous().span)
            if (
                (
                    identifier.text in _ARROW_ROW_CALLS
                    or (identifier.text == "tolerances" and self._has_arrow_rows())
                )
                and len(parts) == 1
                and self._check(TokenKind.LPAREN)
            ):
                # Selection, schedules and integration tolerances take arrow rows,
                # which `_finish_call` cannot read. They desugar to a flat
                # `FunctionCallIR(name, (k1, v1, k2, v2, ...))` -- the SBML
                # `piecewise` shape -- so every existing FunctionCallIR
                # walker handles them for free. `select` additionally
                # requires a trailing `otherwise -> value`. `spikes` is an
                # event input, and `piecewise` also supports named rates.
                # Tolerances
                # are literal integration data; ordinary user-defined calls
                # with the same name retain their normal argument grammar.
                self._advance()
                return self._finish_arrow_rows(identifier.text, identifier.span)
            if self._match(TokenKind.LPAREN):
                if len(parts) > 1:
                    # The grammar only allows a plain identifier as a call
                    # target (function_call ::= IDENT "(" ... ")") -- a
                    # dotted target here used to be silently truncated to
                    # just its first segment (e.g. "math.log(x)" quietly
                    # became a call to "math" with "log"'s tokens dropped),
                    # producing wrong IR with no diagnostic at all.
                    self._error(
                        self._previous(),
                        "function call target must be a plain identifier, "
                        f"not {'.'.join(parts)!r}",
                    )
                return self._finish_call(identifier.text, identifier.span)
            return NameIR(parts=tuple(parts), span=name_span)

        if self._match(TokenKind.LPAREN):
            left = self._previous()
            expression = self._or()
            if self._match(TokenKind.RPAREN):
                return expression
            self._error(left, "missing closing ')' for expression")
            return expression

        token = self._advance()
        self._error(token, f"expected expression, found {token.text!r}")
        return NameIR(parts=("<error>",), span=token.span)

    def _has_arrow_rows(self) -> bool:
        depth = 0
        for token in self.tokens[self.current :]:
            if token.kind is TokenKind.LPAREN:
                depth += 1
            elif token.kind is TokenKind.RPAREN:
                depth -= 1
                if depth == 0:
                    return False
            elif token.kind is TokenKind.ARROW and depth == 1:
                return True
        return False

    def _finish_call(self, name: str, start_span: SourceSpan) -> FunctionCallIR:
        arguments: list[ExpressionIR] = []
        named_arguments: dict[str, ExpressionIR] = {}

        while not self._check(TokenKind.RPAREN) and not self._is_at_end:
            if self._check(TokenKind.IDENT) and self._check_next(TokenKind.EQUAL):
                argument_token = self._advance()
                argument_name = argument_token.text
                self._advance()
                value = self._or()
                if argument_name in named_arguments:
                    self._error(
                        argument_token,
                        f"duplicate named argument '{argument_name}'",
                    )
                else:
                    named_arguments[argument_name] = value
            else:
                arguments.append(self._or())

            if not self._match(TokenKind.COMMA):
                break

        if self._match(TokenKind.RPAREN):
            end_span = self._previous().span
        else:
            self._error_at_end(f"missing closing ')' for call to {name}")
            end_span = self._previous().span

        return FunctionCallIR(
            name=name,
            arguments=tuple(arguments),
            named_arguments=MappingProxyType(named_arguments),
            span=_combine_spans(start_span, end_span),
        )

    def _finish_arrow_rows(self, name: str, start_span: SourceSpan) -> FunctionCallIR:
        # `(` already consumed. Grammar:
        #   name "(" ( expr "->" expr "," )* [ "otherwise" "->" expr ] ","? ")"
        # Result args are flattened [k1, v1, k2, v2, ..., (default)]; `select`
        # requires the trailing `otherwise` row (totality), the schedule
        # calls do not. Schedule calls also accept named column-unit declarations
        # among the rows; their names and unit literals are checked separately.
        requires_otherwise = name == "select"
        arguments: list[ExpressionIR] = []
        named_arguments: dict[str, ExpressionIR] = {}
        seen_otherwise = False

        while not self._check(TokenKind.RPAREN) and not self._is_at_end:
            if (
                not requires_otherwise
                and self._check(TokenKind.IDENT)
                and self._check_next(TokenKind.EQUAL)
            ):
                argument_token = self._advance()
                self._advance()
                value = self._or()
                if argument_token.text in named_arguments:
                    self._error(
                        argument_token,
                        f"duplicate named argument '{argument_token.text}'",
                    )
                else:
                    named_arguments[argument_token.text] = value
                if not self._match(TokenKind.COMMA):
                    break
                continue
            if requires_otherwise and self._keyword("otherwise"):
                self._advance()
                if not self._match(TokenKind.ARROW):
                    self._error(self._peek(), "expected '->' after 'otherwise'")
                arguments.append(self._or())
                seen_otherwise = True
                self._match(TokenKind.COMMA)  # tolerate a trailing comma
                break

            key = self._or()
            if not self._match(TokenKind.ARROW):
                self.diagnostics.append(
                    Diagnostic(
                        code="PARSE_EXPR005",
                        severity=DiagnosticSeverity.ERROR,
                        message=f"expected '->' in {name} row `key -> value`",
                        span=self._peek().span,
                    )
                )
                # Recover to the closing paren so this one mistake does not
                # cascade into a pile of follow-on parse errors.
                while not self._check(TokenKind.RPAREN) and not self._is_at_end:
                    self._advance()
                break
            value = self._or()
            arguments.append(key)
            arguments.append(value)
            if not self._match(TokenKind.COMMA):
                break

        if self._match(TokenKind.RPAREN):
            end_span = self._previous().span
        else:
            self._error_at_end(f"missing closing ')' for {name}")
            end_span = self._previous().span

        if requires_otherwise and not seen_otherwise:
            self.diagnostics.append(
                Diagnostic(
                    code="PARSE_EXPR004",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        "select must end with an `otherwise -> ...` row so it "
                        "always produces a value"
                    ),
                    span=_combine_spans(start_span, end_span) or start_span,
                )
            )

        return FunctionCallIR(
            name=name,
            arguments=tuple(arguments),
            named_arguments=MappingProxyType(named_arguments),
            span=_combine_spans(start_span, end_span),
        )

    def _match(self, *kinds: TokenKind) -> bool:
        if self._check(*kinds):
            self._advance()
            return True
        return False

    def _check(self, *kinds: TokenKind) -> bool:
        if self._is_at_end:
            return False
        return self._peek().kind in kinds

    def _check_next(self, kind: TokenKind) -> bool:
        if self.current + 1 >= len(self.tokens):
            return False
        return self.tokens[self.current + 1].kind is kind

    def _advance(self) -> Token:
        token = self._peek()
        if not self._is_at_end:
            self.current += 1
        return token

    def _peek(self) -> Token:
        return self.tokens[self.current]

    def _previous(self) -> Token:
        return self.tokens[self.current - 1]

    @property
    def _is_at_end(self) -> bool:
        return self.current >= len(self.tokens)

    def _error(self, token: Token, message: str) -> None:
        self.diagnostics.append(
            Diagnostic(
                code="PARSE_EXPR001",
                severity=DiagnosticSeverity.ERROR,
                message=message,
                span=token.span,
            )
        )

    def _error_at_end(self, message: str) -> None:
        span = self.tokens[-1].span if self.tokens else None
        self.diagnostics.append(
            Diagnostic(
                code="PARSE_EXPR002",
                severity=DiagnosticSeverity.ERROR,
                message=message,
                span=span,
            )
        )


def _binary_operator(kind: TokenKind) -> BinaryOperator:
    match kind:
        case TokenKind.PLUS:
            return BinaryOperator.ADD
        case TokenKind.MINUS:
            return BinaryOperator.SUBTRACT
        case TokenKind.STAR:
            return BinaryOperator.MULTIPLY
        case TokenKind.SLASH:
            return BinaryOperator.DIVIDE
        case TokenKind.CARET:
            return BinaryOperator.POWER
        case TokenKind.LESS:
            return BinaryOperator.LESS
        case TokenKind.LESS_EQUAL:
            return BinaryOperator.LESS_EQUAL
        case TokenKind.GREATER:
            return BinaryOperator.GREATER
        case TokenKind.GREATER_EQUAL:
            return BinaryOperator.GREATER_EQUAL
        case TokenKind.EQUAL_EQUAL:
            return BinaryOperator.EQUAL
        case TokenKind.BANG_EQUAL:
            return BinaryOperator.NOT_EQUAL
        case _:
            msg = f"unsupported binary operator token {kind}"
            raise ValueError(msg)


def _combine_spans(
    left: SourceSpan | None, right: SourceSpan | None
) -> SourceSpan | None:
    if left is None:
        return right
    if right is None:
        return left
    return SourceSpan(filename=left.filename, start=left.start, end=right.end)


_STRING_ESCAPES = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    '"': '"',
    "\\": "\\",
}


def _unquote(text: str) -> str:
    # Only interpret the handful of recognized backslash escapes and leave
    # every other character (including non-ASCII text) untouched. Round-
    # tripping through bytes/"unicode_escape" (the previous approach) mangles
    # any non-ASCII character, since that codec assumes Latin-1 input.
    body = text[1:-1]
    result: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            next_char = body[index + 1]
            if next_char in _STRING_ESCAPES:
                result.append(_STRING_ESCAPES[next_char])
            else:
                # An unrecognized escape (e.g. "\q") keeps both characters
                # rather than silently dropping the backslash -- masking a
                # likely typo (a real escape sequence misspelled, or a
                # literal backslash the author meant to keep) is worse than
                # preserving the exact source text here.
                result.append(char)
                result.append(next_char)
            index += 2
        else:
            result.append(char)
            index += 1
    return "".join(result)
