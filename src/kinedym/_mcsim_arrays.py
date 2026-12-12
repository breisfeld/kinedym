"""Compile-time expansion of MCSim's one-dimensional vector notation."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field, replace

from kinedym._mcsim_hierarchy import _ImportError, _Token


def _bounds(tokens: list[_Token]) -> range:
    text = "".join(token.text for token in tokens)
    match = re.fullmatch(r"(\d+)(?:-(\d+))?", text)
    if match is None:
        raise _ImportError(
            "MCSIM003",
            "array declarations and assignment bounds need integer literals",
            tokens[0].span if tokens else None,
        )
    start = int(match[1])
    stop = start if match[2] is None else int(match[2])
    if stop < start:
        raise _ImportError("MCSIM002", "array range is descending", tokens[0].span)
    if stop - start >= 100_000:
        raise _ImportError(
            "MCSIM003", "array expansion exceeds 100000 components", tokens[0].span
        )
    return range(start, stop + 1)


def _index(expression: ast.expr, current: int | None, token: _Token) -> int:
    if isinstance(expression, ast.Constant) and type(expression.value) is int:
        return expression.value
    if (
        isinstance(expression, ast.Name)
        and expression.id == "i"
        and current is not None
    ):
        return current
    if isinstance(expression, ast.UnaryOp):
        value = _index(expression.operand, current, token)
        if isinstance(expression.op, ast.UAdd):
            return value
        if isinstance(expression.op, ast.USub):
            return -value
    if isinstance(expression, ast.BinOp):
        left = _index(expression.left, current, token)
        right = _index(expression.right, current, token)
        if isinstance(expression.op, ast.Add):
            return left + right
        if isinstance(expression.op, ast.Sub):
            return left - right
        if isinstance(expression.op, ast.Mult):
            return left * right
        if isinstance(expression.op, ast.Div) and right != 0:
            # MCSim's bracket arithmetic uses C integer division.
            return (abs(left) // abs(right)) * (-1 if (left < 0) != (right < 0) else 1)
    raise _ImportError(
        "MCSIM003",
        "array indices require integer arithmetic and a bound running index 'i'",
        token.span,
    )


@dataclass(slots=True)
class ArrayExpander:
    components: dict[str, set[int]] = field(default_factory=dict)
    parameters: set[str] = field(default_factory=set)

    def declare(
        self,
        name: _Token,
        bounds: list[_Token],
        *,
        parameter: bool = False,
    ) -> list[_Token]:
        indices = _bounds(bounds)
        if (
            name.text in self.components
            and parameter
            and name.text not in self.parameters
        ):
            for index in indices:
                self._component(name, index)
        else:
            self.components.setdefault(name.text, set()).update(indices)
            if parameter:
                self.parameters.add(name.text)
        return [self._component(name, index) for index in indices]

    def _component(self, name: _Token, index: int) -> _Token:
        if index not in self.components.get(name.text, ()):
            raise _ImportError(
                "MCSIM002",
                f"undeclared array component {name.text}[{index}]",
                name.span,
            )
        return replace(name, text=f"{name.text}_{index}")

    @staticmethod
    def _closing(tokens: list[_Token], opening: int) -> int:
        for index in range(opening + 1, len(tokens)):
            if tokens[index].text == "[":
                raise _ImportError(
                    "MCSIM003",
                    "nested or multidimensional arrays are unsupported",
                    tokens[index].span,
                )
            if tokens[index].text == "]":
                return index
        raise _ImportError("MCSIM002", "unclosed array index", tokens[opening].span)

    def references(
        self,
        tokens: list[_Token],
        *,
        current: int | None = None,
        ranges: bool = False,
    ) -> list[_Token]:
        result: list[_Token] = []
        position = 0
        while position < len(tokens):
            name = tokens[position]
            if position + 1 < len(tokens) and tokens[position + 1].text == "[":
                end = self._closing(tokens, position + 1)
                inner = tokens[position + 2 : end]
                if ranges and re.fullmatch(
                    r"\d+-\d+", "".join(token.text for token in inner)
                ):
                    for offset, index in enumerate(_bounds(inner)):
                        if offset:
                            result.append(replace(name, text=","))
                        result.append(self._component(name, index))
                else:
                    text = "".join(token.text for token in inner)
                    try:
                        expression = ast.parse(text, mode="eval").body
                    except SyntaxError as error:
                        raise _ImportError(
                            "MCSIM002", "invalid array index", name.span
                        ) from error
                    result.append(
                        self._component(name, _index(expression, current, name))
                    )
                position = end + 1
            else:
                if name.text in {"[", "]"}:
                    raise _ImportError(
                        "MCSIM003", "unsupported array notation", name.span
                    )
                result.append(name)
                position += 1
        return result

    def assignment(
        self,
        tokens: list[_Token],
        *,
        declaration: bool = False,
    ) -> list[list[_Token]]:
        equals = next(
            (index for index, token in enumerate(tokens) if token.text == "="),
            len(tokens),
        )
        opening = next(
            (index for index, token in enumerate(tokens[:equals]) if token.text == "["),
            None,
        )
        if opening is None:
            return [
                self.references(
                    tokens,
                    ranges=equals + 1 < len(tokens)
                    and tokens[equals + 1].text in {"NDoses", "Spikes", "Events"},
                )
            ]
        name = tokens[opening - 1]
        end = self._closing(tokens, opening)
        bounds = tokens[opening + 1 : end]
        indices = _bounds(bounds)
        if declaration:
            self.declare(name, bounds, parameter=True)
        result = []
        for index in indices:
            target = self._component(name, index)
            expanded = [*tokens[: opening - 1], target, *tokens[end + 1 :]]
            result.append(
                self.references(
                    expanded,
                    current=index,
                    ranges=equals + 1 < len(tokens)
                    and tokens[equals + 1].text in {"NDoses", "Spikes", "Events"},
                )
            )
        return result

    def input_tokens(self, tokens: list[_Token]) -> list[_Token]:
        """Expand assignments and report arguments without changing block scopes."""
        result: list[_Token] = []
        statement: list[_Token] = []
        for token in tokens:
            if token.text in {"{", "}"}:
                result.extend([*statement, token])
                statement = []
            elif token.text == ";":
                if any(item.text == "=" for item in statement):
                    statements = self.assignment(statement)
                else:
                    statements = [
                        self.references(
                            statement,
                            ranges=bool(statement)
                            and statement[0].text
                            in {
                                "Print",
                                "PrintStep",
                                "Prediction",
                                "SetPoints",
                            },
                        )
                    ]
                for expanded in statements:
                    result.extend([*expanded, token])
                statement = []
            else:
                statement.append(token)
        result.extend(statement)
        return result
