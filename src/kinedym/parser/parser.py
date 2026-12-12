from __future__ import annotations

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.lexer import Token, TokenKind
from kinedym.parser.nodes import BlockNode, DocumentNode, StatementNode
from kinedym.results import ParseResult
from kinedym.source import SourceSpan


def parse_tokens(tokens: tuple[Token, ...]) -> ParseResult[DocumentNode]:
    parser = _Parser(tokens)
    document = parser.parse_document()
    return ParseResult(value=document, diagnostics=tuple(parser.diagnostics))


_MAX_BLOCK_DEPTH = 80


class _Parser:
    def __init__(self, tokens: tuple[Token, ...]) -> None:
        self.tokens = tokens
        self.current = 0
        self.diagnostics: list[Diagnostic] = []
        # _parse_block -> _parse_items -> _parse_item -> _parse_block is
        # mutual recursion with no other bound, so pathologically nested
        # `{ }` input (malformed or adversarial) would otherwise blow the
        # interpreter's call stack with a raw RecursionError instead of a
        # diagnostic -- mirrors the expression parser's own
        # _MAX_EXPRESSION_DEPTH guard (parser/expressions.py) for the
        # identical problem one level up the grammar.
        self._depth = 0
        self._depth_exceeded = False

    def parse_document(self) -> DocumentNode:
        body = self._parse_items(until_rbrace=False)
        start = self.tokens[0].span.start
        end = self.tokens[-1].span.end
        return DocumentNode(
            body=tuple(body),
            span=SourceSpan(self.tokens[0].span.filename, start, end),
        )

    def _parse_items(self, *, until_rbrace: bool) -> list[BlockNode | StatementNode]:
        items: list[BlockNode | StatementNode] = []
        while not self._is_at_end:
            if self._check(TokenKind.NEWLINE):
                self._advance()
                continue
            if self._check(TokenKind.RBRACE):
                if until_rbrace:
                    break
                token = self._advance()
                self.diagnostics.append(
                    Diagnostic(
                        code="PARSE001",
                        severity=DiagnosticSeverity.ERROR,
                        message="unexpected closing brace",
                        span=token.span,
                    )
                )
                continue

            item = self._parse_item()
            if item is not None:
                items.append(item)
        return items

    def _parse_item(self) -> BlockNode | StatementNode | None:
        brace_index = self._find_header_lbrace()

        if brace_index is not None:
            return self._parse_block()

        return self._parse_statement()

    def _parse_block(self) -> BlockNode:
        header_start = self.current
        while not self._check(TokenKind.LBRACE) and not self._is_at_end:
            self._advance()

        header = tuple(self.tokens[header_start : self.current])
        lbrace = self._advance()

        if not header:
            self.diagnostics.append(
                Diagnostic(
                    code="PARSE003",
                    severity=DiagnosticSeverity.ERROR,
                    message="block is missing a header before '{'",
                    span=lbrace.span,
                )
            )

        self._depth += 1
        try:
            if self._depth > _MAX_BLOCK_DEPTH:
                if not self._depth_exceeded:
                    self._depth_exceeded = True
                    self.diagnostics.append(
                        Diagnostic(
                            code="PARSE005",
                            severity=DiagnosticSeverity.ERROR,
                            message="input is too deeply nested to parse",
                            span=lbrace.span,
                        )
                    )
                # Stop descending and bail out to end of input rather than
                # keep recursing (the crash this guard exists to prevent) or
                # re-parsing the same unclosed block forever. The token
                # stream always ends with an EOF sentinel; land on it rather
                # than past it, since _is_at_end indexes self.tokens directly.
                end = lbrace.span.end
                self.current = len(self.tokens) - 1
                first_span = header[0].span if header else lbrace.span
                return BlockNode(
                    header=header,
                    body=(),
                    span=SourceSpan(first_span.filename, first_span.start, end),
                )
            body = self._parse_items(until_rbrace=True)
        finally:
            self._depth -= 1

        if self._check(TokenKind.RBRACE):
            rbrace = self._advance()
            end = rbrace.span.end
        else:
            # The braces only show that *some* block is unclosed; indentation
            # shows which. Blame the innermost block that holds an item
            # indented like the block's own header (its intended sibling).
            unclosed = _misindented_block(body)
            if unclosed is None:
                name, span = _tokens_text(header), lbrace.span
            else:
                name, span = _tokens_text(unclosed[0].header), _header_span(unclosed[0])
            message = f"missing closing brace for block '{name}'"
            if unclosed is not None:
                sibling = unclosed[1]
                message += (
                    f"; '{_item_text(sibling)}' on line {sibling.span.start.line} "
                    "is indented as if that block had ended"
                )
            self.diagnostics.append(
                Diagnostic(
                    code="PARSE002",
                    severity=DiagnosticSeverity.ERROR,
                    message=message,
                    span=span,
                )
            )
            end = self.tokens[self.current - 1].span.end

        first_span = header[0].span if header else lbrace.span
        return BlockNode(
            header=header,
            body=tuple(body),
            span=SourceSpan(first_span.filename, first_span.start, end),
        )

    def _parse_statement(self) -> StatementNode | None:
        start = self.current
        paren_depth = 0
        # Track the outermost open '(' and recover at the enclosing block.
        # A closing brace never belongs to a statement expression.
        unmatched_paren: Token | None = None
        while not self._is_at_end:
            if self._check(TokenKind.RBRACE):
                break
            if paren_depth == 0 and self._check(TokenKind.NEWLINE):
                if not self._statement_continues():
                    break
                while self._check(TokenKind.NEWLINE):
                    self._advance()
                continue

            token = self._advance()
            if token.kind is TokenKind.LPAREN:
                if paren_depth == 0:
                    unmatched_paren = token
                paren_depth += 1
            elif token.kind is TokenKind.RPAREN and paren_depth > 0:
                paren_depth -= 1
                if paren_depth == 0:
                    unmatched_paren = None

        if unmatched_paren is not None:
            self.diagnostics.append(
                Diagnostic(
                    code="PARSE004",
                    severity=DiagnosticSeverity.ERROR,
                    message="missing closing ')' for '(' opened here",
                    span=unmatched_paren.span,
                )
            )

        statement_tokens = tuple(self.tokens[start : self.current])
        if not statement_tokens:
            return None

        return StatementNode(
            tokens=statement_tokens,
            span=SourceSpan(
                statement_tokens[0].span.filename,
                statement_tokens[0].span.start,
                statement_tokens[-1].span.end,
            ),
        )

    def _statement_continues(self) -> bool:
        if self.current == 0:
            return False

        previous = self.tokens[self.current - 1]
        next_token = self._next_non_newline(self.current + 1)
        if next_token is None or next_token.kind in {TokenKind.EOF, TokenKind.RBRACE}:
            return False
        # A complete statement ends at a newline regardless of indentation.
        # An operator still needs its operand, even across comments/blank lines.
        return previous.kind in {
            TokenKind.EQUAL,
            TokenKind.PLUS_EQUAL,
            TokenKind.MINUS_EQUAL,
            TokenKind.PLUS,
            TokenKind.MINUS,
            TokenKind.STAR,
            TokenKind.SLASH,
            TokenKind.CARET,
            TokenKind.COMMA,
            TokenKind.LESS,
            TokenKind.LESS_EQUAL,
            TokenKind.GREATER,
            TokenKind.GREATER_EQUAL,
            TokenKind.EQUAL_EQUAL,
            TokenKind.BANG_EQUAL,
            TokenKind.TILDE,
            TokenKind.ARROW,
        } or (
            previous.kind is TokenKind.IDENT and previous.text in {"and", "or", "not"}
        )

    def _next_non_newline(self, index: int) -> Token | None:
        while index < len(self.tokens):
            token = self.tokens[index]
            if token.kind is not TokenKind.NEWLINE:
                return token
            index += 1
        return None

    def _find_header_lbrace(self) -> int | None:
        index = self.current
        paren_depth = 0
        while index < len(self.tokens):
            token = self.tokens[index]
            if token.kind is TokenKind.EOF:
                return None
            if token.kind is TokenKind.LPAREN:
                paren_depth += 1
            elif token.kind is TokenKind.RPAREN and paren_depth > 0:
                paren_depth -= 1
            elif paren_depth == 0 and token.kind is TokenKind.LBRACE:
                return index
            elif paren_depth == 0 and token.kind in {
                TokenKind.NEWLINE,
                TokenKind.RBRACE,
            }:
                return None
            index += 1
        return None

    def _check(self, kind: TokenKind) -> bool:
        if self._is_at_end:
            return False
        return self.tokens[self.current].kind is kind

    def _advance(self) -> Token:
        token = self.tokens[self.current]
        if not self._is_at_end:
            self.current += 1
        return token

    @property
    def _is_at_end(self) -> bool:
        return self.tokens[self.current].kind is TokenKind.EOF


def _misindented_block(
    body: list[BlockNode | StatementNode],
) -> tuple[BlockNode, BlockNode | StatementNode] | None:
    """Return the innermost block that swallowed a sibling, and that sibling."""
    for item in body:
        if not isinstance(item, BlockNode) or not item.header:
            continue
        inner = _misindented_block(list(item.body))
        if inner is not None:
            return inner
        header = item.header[0].span.start
        # Only trust indentation the author is visibly using: the block's
        # first item must sit deeper than its header.
        if not item.body or item.body[0].span.start.column <= header.column:
            continue
        for child in item.body:
            start = child.span.start
            if start.line > header.line and start.column <= header.column:
                return item, child
    return None


def _header_span(block: BlockNode) -> SourceSpan:
    first, last = block.header[0].span, block.header[-1].span
    return SourceSpan(first.filename, first.start, last.end)


def _item_text(item: BlockNode | StatementNode) -> str:
    if isinstance(item, BlockNode):
        return f"{_tokens_text(item.header)} {{"
    return _tokens_text(
        tuple(t for t in item.tokens if t.kind is not TokenKind.NEWLINE)
    )


def _tokens_text(tokens: tuple[Token, ...]) -> str:
    return " ".join(token.text for token in tokens)
