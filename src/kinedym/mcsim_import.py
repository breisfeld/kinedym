from __future__ import annotations

import ast
import csv
import io
import json
import math
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

from kinedym._mcsim_arrays import ArrayExpander
from kinedym._mcsim_hierarchy import (
    MCSIM_VERSION,
    _Distribution,
    _expand_hierarchy,
    _ImportError,
    _Leaf,
    _Level,
    _likelihood_output,
    _Node,
    _Simulation,
    _Site,
    _Token,
)
from kinedym._mcsim_jacobian import mask_jacobian_bodies
from kinedym._mcsim_lowering import _Branch, _group_branches
from kinedym.checker.model import check_document, declared_name_problem
from kinedym.compiler import build_program_ir, resolve_document
from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.ir import EventOperation
from kinedym.lexer.scanner import lex
from kinedym.parser.parser import parse_tokens
from kinedym.results import GeneratedFile, ImportResult
from kinedym.source import SourceFile, SourcePosition, SourceSpan

if TYPE_CHECKING:
    from kinedym.backends.scipy import ScipySolverOptions

_TOKEN = re.compile(
    r'"(?:[^"\\]|\\.)*"|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?|'
    r"[A-Za-z_]\w*|<=|>=|==|!=|<>|[{}()\[\],;=+\-*/?:.<>]"
)
_UNSUPPORTED_ANALYSES = {
    "OptimalDesign",
}
_FUNCTION_NAMES = {
    "CDFNormal": "normal_cdf",
    "fabs": "abs",
    "fmax": "max",
    "fmin": "min",
    "fmod": "mod",
}


@dataclass(frozen=True, slots=True)
class MCSimRun:
    model: str
    integrator: str
    method: str | None = None
    rtol: float | None = None
    atol: float | None = None
    fixed_step: float | None = None

    def solver_options(self) -> ScipySolverOptions:
        from kinedym.backends.scipy import ScipySolverOptions

        return ScipySolverOptions(
            method=self.method or "LSODA",
            rtol=self.rtol if self.rtol is not None else 1e-9,
            atol=self.atol if self.atol is not None else 1e-12,
            fixed_step=self.fixed_step,
        )

    def to_json(self) -> dict[str, object]:
        return {
            "model": self.model,
            "integrator": self.integrator,
            "method": self.method,
            "rtol": self.rtol,
            "atol": self.atol,
            "fixed_step": self.fixed_step,
        }


@dataclass(frozen=True, slots=True)
class MCSimTranslation:
    dsl: str
    runs: tuple[MCSimRun, ...]
    files: tuple[GeneratedFile, ...] = ()
    compatibility_version: str = MCSIM_VERSION

    def to_json(self) -> dict[str, object]:
        return {
            "dsl": self.dsl,
            "runs": [run.to_json() for run in self.runs],
            "files": [file.to_json() for file in self.files],
            "compatibility_version": self.compatibility_version,
        }


@dataclass(slots=True)
class _Model:
    arrays: ArrayExpander = field(default_factory=ArrayExpander)
    states: list[str] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    globals: dict[str, list[_Token]] = field(default_factory=dict)
    initialize: dict[str, list[_Token]] = field(default_factory=dict)
    derivatives: dict[str, list[_Token]] = field(default_factory=dict)
    derived: dict[str, list[_Token]] = field(default_factory=dict)
    dynamics_derived: dict[str, list[_Token]] = field(default_factory=dict)
    calc_outputs: dict[str, list[_Token]] = field(default_factory=dict)
    input_variants: dict[str, tuple[tuple[_Token, ...], ...]] = field(
        default_factory=dict
    )
    input_selector: str | None = None
    simulation_end: str | None = None
    renamed_inputs: dict[str, str] = field(default_factory=dict)
    jacobians: list[SourceSpan] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _MonteCarlo:
    samples: int
    seed: int
    distributions: tuple[_Distribution, ...]


@dataclass(frozen=True, slots=True)
class _SetPoints:
    source: str
    runs: int
    parameters: tuple[str, ...]
    distributions: tuple[_Distribution, ...] = ()


@dataclass(frozen=True, slots=True)
class _MCMC:
    iterations: int
    seed: int
    root: _Level
    arguments: tuple[list[_Token], ...] = ()


@dataclass(frozen=True, slots=True)
class _StateReset:
    name: str
    target: str
    time: list[_Token]
    operation: EventOperation
    value: list[_Token]
    selector: tuple[str, int] | None = None


_StatisticalAnalysis = _MonteCarlo | _SetPoints | _MCMC | None


_KINEDYM_RESERVED_NAMES = frozenset(
    {"time", "t", "every", "until", "at", "and", "or", "not", "otherwise"}
)


def _reserved_in_kinedym(name: str) -> bool:
    return name in _KINEDYM_RESERVED_NAMES or declared_name_problem(name) is not None


def _renamed_tokens(tokens: list[_Token], renames: Mapping[str, str]) -> list[_Token]:
    """Rename variable references, leaving function calls such as `exp(` intact."""
    renamed: list[_Token] = []
    for index, token in enumerate(tokens):
        alias = renames.get(token.text)
        is_call = index + 1 < len(tokens) and tokens[index + 1].text == "("
        renamed.append(
            replace(token, text=alias) if alias is not None and not is_call else token
        )
    return renamed


def _rename_reserved_names(model: _Model) -> None:
    """Rename MCSim names that Kinedym reserves, recording each alias."""
    mappings = (
        model.globals,
        model.initialize,
        model.derivatives,
        model.derived,
        model.dynamics_derived,
        model.calc_outputs,
    )
    occupied = {
        *model.globals,
        *model.states,
        *model.inputs,
        *model.outputs,
        *model.derived,
        *model.dynamics_derived,
        *model.calc_outputs,
    }
    renames: dict[str, str] = {}
    for name in sorted(occupied):
        if not _reserved_in_kinedym(name):
            continue
        alias = f"mcsim_input_{name}" if name in model.inputs else f"mcsim_{name}"
        while alias in occupied or alias in renames.values():
            alias += "_"
        renames[name] = alias
    if not renames:
        return
    model.renamed_inputs.update(renames)
    model.states = [renames.get(name, name) for name in model.states]
    model.inputs = [renames.get(name, name) for name in model.inputs]
    model.outputs = [renames.get(name, name) for name in model.outputs]
    for mapping in mappings:
        renamed = {
            renames.get(name, name): _renamed_tokens(expression, renames)
            for name, expression in mapping.items()
        }
        mapping.clear()
        mapping.update(renamed)
    model.input_variants = {
        renames.get(name, name): tuple(
            tuple(_renamed_tokens(list(variant), renames)) for variant in variants
        )
        for name, variants in model.input_variants.items()
    }
    if model.input_selector is not None:
        model.input_selector = renames.get(model.input_selector, model.input_selector)


def import_mcsim(
    model_path: str | Path,
    input_path: str | Path,
    *,
    time_unit: str = "h",
    allow_truncation_approximation: bool = False,
) -> ImportResult[MCSimTranslation]:
    """Translate using 6.2.0 semantics, retaining truncation bounds by default.

    ``allow_truncation_approximation`` permits the legacy MCMC truncated-lognormal
    approximation. Each affected clone receives a source-located warning.
    """
    diagnostics: list[Diagnostic] = []
    try:
        model_source = _read_source(model_path)
        input_source = _read_source(input_path)
        model = _parse_model(
            _tokens(
                SourceFile(model_source.filename, mask_jacobian_bodies(model_source))
            )
        )
        _rename_reserved_names(model)
        input_tokens = _renamed_tokens(_tokens(input_source), model.renamed_inputs)
        simulations, global_integrator, analysis = _parse_input(
            model.arrays.input_tokens(input_tokens)
        )
        dsl, runs, files, warnings = _emit(
            model,
            simulations,
            global_integrator,
            analysis,
            Path(model_path).stem,
            time_unit,
            allow_truncation_approximation,
            Path(input_path).parent,
        )
        diagnostics.extend(warnings)
        _validate_dsl(dsl, diagnostics)
    except _ImportError as error:
        diagnostics.append(
            Diagnostic(
                error.code,
                DiagnosticSeverity.ERROR,
                error.message,
                error.span,
            )
        )
        return ImportResult(value=None, diagnostics=tuple(diagnostics))
    except (IndexError, KeyError, OverflowError, ValueError) as error:
        diagnostics.append(
            Diagnostic(
                "MCSIM002",
                DiagnosticSeverity.ERROR,
                f"malformed MCSim input: {error}",
            )
        )
        return ImportResult(value=None, diagnostics=tuple(diagnostics))
    if any(item.severity is DiagnosticSeverity.ERROR for item in diagnostics):
        return ImportResult(value=None, diagnostics=tuple(diagnostics))
    return ImportResult(
        value=MCSimTranslation(dsl=dsl, runs=tuple(runs), files=tuple(files)),
        diagnostics=tuple(diagnostics),
    )


def _read_source(path: str | Path) -> SourceFile:
    source_path = Path(path)
    try:
        text = source_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise _ImportError(
            "MCSIM001", f"cannot read MCSim source {str(source_path)!r}: {error}"
        ) from error
    return SourceFile(str(source_path), text)


def _tokens(source: SourceFile) -> list[_Token]:
    tokens: list[_Token] = []
    offset = 0
    for line_number, raw_line in enumerate(source.text.splitlines(keepends=True), 1):
        line = raw_line.split("#", 1)[0]
        cursor = 0
        for match in _TOKEN.finditer(line):
            if line[cursor : match.start()].strip():
                raise _ImportError(
                    "MCSIM002",
                    f"unrecognized MCSim syntax {line[cursor : match.start()]!r}",
                    _source_span(
                        source.filename, offset + cursor, line_number, cursor + 1
                    ),
                )
            tokens.append(
                _Token(
                    match.group(),
                    _source_span(
                        source.filename,
                        offset + match.start(),
                        line_number,
                        match.start() + 1,
                        len(match.group()),
                    ),
                )
            )
            cursor = match.end()
        if line[cursor:].strip():
            raise _ImportError(
                "MCSIM002",
                f"unrecognized MCSim syntax {line[cursor:]!r}",
                _source_span(source.filename, offset + cursor, line_number, cursor + 1),
            )
        offset += len(raw_line)
    return tokens


def _source_span(
    filename: str,
    offset: int,
    line: int,
    column: int,
    length: int = 1,
) -> SourceSpan:
    return SourceSpan(
        filename,
        SourcePosition(offset, line, column),
        SourcePosition(offset + length, line, column + length),
    )


class _Cursor:
    def __init__(self, tokens: list[_Token]):
        self.tokens = tokens
        self.index = 0

    def peek(self, offset: int = 0) -> _Token | None:
        index = self.index + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def take(self, expected: str | None = None) -> _Token:
        token = self.peek()
        if token is None:
            raise _ImportError("MCSIM002", "unexpected end of MCSim source")
        if expected is not None and token.text != expected:
            raise _ImportError(
                "MCSIM002", f"expected {expected!r}, got {token.text!r}", token.span
            )
        self.index += 1
        return token

    def statement(self) -> list[_Token]:
        result: list[_Token] = []
        depth = 0
        while (token := self.peek()) is not None:
            if token.text == ";" and depth == 0:
                self.take()
                return result
            token = self.take()
            result.append(token)
            depth += token.text in {"(", "["}
            depth -= token.text in {
                ")",
                "]",
            }
        raise _ImportError("MCSIM002", "MCSim statement is missing ';'")


def _parse_model(tokens: list[_Token]) -> _Model:
    cursor = _Cursor(tokens)
    model = _Model()
    while (token := cursor.peek()) is not None:
        if token.text.lower() == "end":
            break
        if token.text == "Jacobian":
            model.jacobians.append(cursor.take().span)
            cursor.take("{")
            depth = 1
            while depth:
                item = cursor.take()
                depth += item.text == "{"
                depth -= item.text == "}"
            following = cursor.peek()
            if following is not None and following.text == ";":
                cursor.take()
            continue
        if token.text in {"States", "Inputs", "Outputs"}:
            kind = cursor.take().text.lower()
            cursor.take("=")
            names = _declaration_names(cursor, model.arrays)
            setattr(model, kind, names)
            continue
        if token.text in {"Initialize", "Dynamics", "CalcOutputs"}:
            section = cursor.take().text
            statements = [
                expanded
                for statement in _block_statements(cursor)
                for expanded in model.arrays.assignment(statement)
            ]
            for statement in statements:
                target, expression = _assignment(statement)
                if target.startswith("dt("):
                    if section != "Dynamics":
                        raise _ImportError(
                            "MCSIM003", "derivatives are supported only in Dynamics"
                        )
                    model.derivatives[target[3:-1]] = expression
                elif section == "Initialize":
                    model.initialize[target] = expression
                elif section == "Dynamics":
                    model.dynamics_derived[target] = expression
                else:
                    model.calc_outputs[target] = expression
            continue
        for statement in model.arrays.assignment(cursor.statement(), declaration=True):
            if len(statement) == 1 and re.fullmatch(r"[A-Za-z_]\w*", statement[0].text):
                model.globals[statement[0].text] = [_synthetic_token("0")]
                continue
            target, expression = _assignment(statement)
            model.globals[target] = expression
    for name in set(model.dynamics_derived) & set(model.calc_outputs):
        dynamic = [token.text for token in model.dynamics_derived[name]]
        output = [token.text for token in model.calc_outputs[name]]
        if dynamic != output:
            raise _ImportError(
                "MCSIM003",
                f"{name!r} differs between Dynamics and CalcOutputs; "
                "Kinedym has one derived-expression phase",
            )
    calc_only = set(model.calc_outputs) - set(model.dynamics_derived)
    dynamic_expressions = [
        *model.derivatives.values(),
        *model.dynamics_derived.values(),
    ]
    phase_dependencies = sorted(
        calc_only
        & {token.text for expression in dynamic_expressions for token in expression}
    )
    if phase_dependencies:
        raise _ImportError(
            "MCSIM003",
            "Dynamics depends on CalcOutputs-only value(s): "
            + ", ".join(phase_dependencies),
        )
    model.derived = {**model.dynamics_derived, **model.calc_outputs}
    if not model.derivatives and not model.derived:
        raise _ImportError("MCSIM002", "model has no Dynamics or CalcOutputs equations")
    missing = sorted(set(model.states) - set(model.derivatives))
    if missing:
        raise _ImportError(
            "MCSIM002", f"states have no derivative equation: {', '.join(missing)}"
        )
    return model


def _declaration_names(cursor: _Cursor, arrays: ArrayExpander) -> list[str]:
    cursor.take("{")
    names: list[str] = []
    while (token := cursor.peek()) is not None and token.text != "}":
        name = cursor.take()
        next_token = cursor.peek()
        if next_token is not None and next_token.text == "[":
            cursor.take("[")
            bounds: list[_Token] = []
            while (part := cursor.peek()) is not None and part.text != "]":
                bounds.append(cursor.take())
            cursor.take("]")
            names.extend(item.text for item in arrays.declare(name, bounds))
        else:
            names.append(name.text)
        next_token = cursor.peek()
        if next_token is not None and next_token.text == ",":
            cursor.take()
    cursor.take("}")
    if (following := cursor.peek()) is not None and following.text == ";":
        cursor.take(";")
    return names


def _block_statements(cursor: _Cursor) -> list[list[_Token]]:
    cursor.take("{")
    statements: list[list[_Token]] = []
    while (token := cursor.peek()) is not None and token.text != "}":
        statements.append(cursor.statement())
    cursor.take("}")
    return statements


def _assignment(tokens: list[_Token]) -> tuple[str, list[_Token]]:
    equals = next(
        (index for index, token in enumerate(tokens) if token.text == "="), None
    )
    if equals is None:
        span = tokens[0].span if tokens else None
        raise _ImportError("MCSIM002", "expected an assignment", span)
    target_tokens = tokens[:equals]
    if len(target_tokens) == 1:
        target = target_tokens[0].text
    elif (
        len(target_tokens) == 4
        and target_tokens[0].text == "dt"
        and target_tokens[1].text == "("
        and target_tokens[3].text == ")"
    ):
        target = f"dt({target_tokens[2].text})"
    else:
        raise _ImportError(
            "MCSIM003",
            "array or complex assignment targets are not supported",
            target_tokens[0].span,
        )
    if not tokens[equals + 1 :]:
        raise _ImportError("MCSIM002", f"assignment to {target!r} has no value")
    return target, tokens[equals + 1 :]


def _parse_input(
    tokens: list[_Token],
) -> tuple[list[_Simulation], list[_Token] | None, _StatisticalAnalysis]:
    cursor = _Cursor(tokens)
    simulations: list[_Simulation] = []
    global_integrator: list[_Token] | None = None
    global_assignments: dict[str, list[_Token]] = {}
    distributions: list[_Distribution] = []
    montecarlo: tuple[int, int] | None = None
    setpoints: _SetPoints | None = None
    mcmc: _MCMC | None = None
    while (token := cursor.peek()) is not None:
        if token.text.lower() == "end":
            break
        if token.text in _UNSUPPORTED_ANALYSES:
            raise _ImportError(
                "MCSIM003",
                f"MCSim analysis {token.text!r} is not supported",
                token.span,
            )
        if token.text in {"Simulation", "Experiment"}:
            cursor.take()
            simulation = _parse_simulation(cursor)
            simulation.assignments = {**global_assignments, **simulation.assignments}
            simulations.append(simulation)
            continue
        statement = cursor.statement()
        name = statement[0].text if statement else ""
        if name == "MonteCarlo":
            arguments = _call_arguments(statement)
            if len(arguments) != 3:
                raise _ImportError("MCSIM002", "MonteCarlo expects 3 arguments")
            montecarlo = (
                int(float(_number(arguments[1]))),
                _translated_seed(arguments[2]),
            )
        elif name == "SetPoints":
            if distributions:
                raise _ImportError(
                    "MCSIM003", "Distrib statements must follow SetPoints"
                )
            arguments = _call_arguments(statement)
            if len(arguments) < 4:
                raise _ImportError(
                    "MCSIM002",
                    "SetPoints requires two filenames, a run count, and parameters",
                )
            count = float(_number(arguments[2]))
            if not math.isfinite(count) or not count.is_integer() or count < 0:
                raise _ImportError(
                    "MCSIM003", "SetPoints run count must be a nonnegative integer"
                )
            parameters = tuple(_argument_name(argument) for argument in arguments[3:])
            if len(set(parameters)) != len(parameters):
                raise _ImportError(
                    "MCSIM003", "SetPoints parameter names must be unique"
                )
            setpoints = _SetPoints(
                _argument_string(arguments[1]), int(count), parameters
            )
        elif name == "MCMC":
            arguments = _call_arguments(statement)
            if len(arguments) != 8:
                raise _ImportError("MCSIM002", "MCMC expects 8 arguments")
            next_token = cursor.peek()
            if next_token is None or next_token.text != "Level":
                raise _ImportError("MCSIM002", "MCMC requires one top Level")
            cursor.take("Level")
            root = _parse_level(cursor)
            mcmc = _MCMC(
                iterations=int(float(_number(arguments[3]))),
                seed=_translated_seed(arguments[7]),
                root=root,
                arguments=tuple(arguments),
            )
            simulations = _level_simulations(root)
        elif name == "Distrib":
            distributions.append(_distribution(statement))
        elif name == "Integrate":
            global_integrator = statement
        elif name in {"OutputFile", "StartTime"}:
            continue
        else:
            target, expression = _assignment(statement)
            global_assignments[target] = expression
    if not simulations:
        raise _ImportError(
            "MCSIM002", "input file contains no Simulation or Experiment"
        )
    if montecarlo is not None and mcmc is not None:
        raise _ImportError("MCSIM003", "one input cannot combine MonteCarlo and MCMC")
    if setpoints is not None and (montecarlo is not None or mcmc is not None):
        raise _ImportError(
            "MCSIM003", "one input cannot combine SetPoints with another analysis"
        )
    analysis: _StatisticalAnalysis = None
    if montecarlo is not None:
        analysis = _MonteCarlo(montecarlo[0], montecarlo[1], tuple(distributions))
    elif mcmc is not None:
        analysis = mcmc
        if global_assignments or distributions:
            raise _ImportError(
                "MCSIM003",
                "MCMC assignments and distributions must be inside Level blocks",
            )
    elif setpoints is not None:
        analysis = replace(setpoints, distributions=tuple(distributions))
    for simulation in simulations:
        simulation.assignments = {**global_assignments, **simulation.assignments}
    return simulations, global_integrator, analysis


def _parse_simulation(cursor: _Cursor) -> _Simulation:
    opening = cursor.peek()
    simulation = _Simulation(span=opening.span if opening else None)
    for statement in _block_statements(cursor):
        if not statement:
            continue
        name = statement[0].text
        if name in _UNSUPPORTED_ANALYSES:
            raise _ImportError(
                "MCSIM003",
                f"MCSim analysis {name!r} is not supported",
                statement[0].span,
            )
        if name in {"Print", "Prediction", "PrintStep"}:
            simulation.reports.append(
                (name, _expand_simple_value_lists(_call_arguments(statement)))
            )
        elif name == "Data":
            arguments = _expand_simple_value_lists(_call_arguments(statement))
            if len(arguments) < 2:
                raise _ImportError("MCSIM002", "Data requires an output and values")
            simulation.data[_argument_name(arguments[0])] = arguments[1:]
        elif name == "Integrate":
            simulation.integrator = statement
        elif name == "StartTime":
            arguments = _call_arguments(statement)
            if len(arguments) != 1:
                raise _ImportError("MCSIM002", "StartTime expects one argument")
            simulation.start_time = arguments[0]
        else:
            target, expression = _assignment(statement)
            simulation.assignments[target] = expression
    simulation.local_assignments = dict(simulation.assignments)
    return simulation


def _parse_level(cursor: _Cursor) -> _Level:
    level = _Level(span=cursor.take("{").span)
    while (token := cursor.peek()) is not None and token.text != "}":
        if token.text == "Level":
            cursor.take()
            level.children.append(_parse_level(cursor))
        elif token.text in {"Simulation", "Experiment"}:
            cursor.take()
            level.children.append(_parse_simulation(cursor))
        else:
            statement = cursor.statement()
            name = statement[0].text if statement else ""
            if name in {"Distrib", "Density"}:
                level.distributions.append(_distribution(statement))
            elif name == "Likelihood":
                level.likelihoods.append(_call_arguments(statement))
            elif name in {"Print", "Prediction", "PrintStep", "Data"}:
                raise _ImportError("MCSIM003", f"{name} must be inside a Simulation")
            elif any(token.text == "=" for token in statement):
                target, expression = _assignment(statement)
                level.assignments[target] = expression
            else:
                raise _ImportError("MCSIM003", f"unsupported Level statement {name!r}")
    cursor.take("}")
    return level


def _distribution(statement: list[_Token]) -> _Distribution:
    arguments = _call_arguments(statement)
    if len(arguments) < 3:
        raise _ImportError("MCSIM002", "Distrib requires target, family, and arguments")
    return _Distribution(
        target=_argument_name(arguments[0]),
        family=_argument_name(arguments[1]),
        arguments=tuple(arguments[2:]),
        span=statement[0].span,
    )


def _level_simulations(level: _Level) -> list[_Simulation]:
    return [
        simulation
        for child in level.children
        for simulation in (
            _level_simulations(child) if isinstance(child, _Level) else [child]
        )
    ]


def _translated_seed(tokens: list[_Token]) -> int:
    return abs(int(float(_number(tokens)))) % (2**32)


def _call_arguments(tokens: list[_Token]) -> list[list[_Token]]:
    if len(tokens) < 3 or tokens[1].text != "(" or tokens[-1].text != ")":
        raise _ImportError("MCSIM002", f"invalid call syntax for {tokens[0].text!r}")
    return _split_arguments(tokens[2:-1])


def _split_arguments(tokens: list[_Token]) -> list[list[_Token]]:
    arguments: list[list[_Token]] = []
    current: list[_Token] = []
    depth = 0
    for token in tokens:
        if token.text == "," and depth == 0:
            arguments.append(current)
            current = []
            continue
        current.append(token)
        depth += token.text == "("
        depth -= token.text == ")"
    if current:
        arguments.append(current)
    return arguments


def _expand_simple_value_lists(arguments: list[list[_Token]]) -> list[list[_Token]]:
    expanded: list[list[_Token]] = []
    scalar = re.compile(r"[A-Za-z_]\w*|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
    for argument in arguments:
        values: list[list[_Token]] = []
        index = 0
        while index < len(argument):
            token = argument[index]
            if token.text in {"+", "-"} and index + 1 < len(argument):
                number = argument[index + 1]
                if not re.fullmatch(
                    r"(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?", number.text
                ):
                    values = []
                    break
                values.append([token, number])
                index += 2
            elif scalar.fullmatch(token.text):
                values.append([token])
                index += 1
            else:
                values = []
                break
        if len(values) > 1:
            expanded.extend(values)
        else:
            expanded.append(argument)
    return expanded


def _emit(
    model: _Model,
    simulations: list[_Simulation],
    global_integrator: list[_Token] | None,
    analysis: _StatisticalAnalysis,
    stem: str,
    time_unit: str,
    allow_truncation_approximation: bool,
    input_root: Path,
) -> tuple[str, list[MCSimRun], list[GeneratedFile], list[Diagnostic]]:
    outputs: list[str] = []
    runs: list[MCSimRun] = []
    files: list[GeneratedFile] = []
    diagnostics: list[Diagnostic] = [
        Diagnostic(
            "MCSIM101",
            DiagnosticSeverity.WARNING,
            "MCSim has no unit metadata; translated model quantities are unannotated",
        )
    ]
    for name, alias in model.renamed_inputs.items():
        kind = "Input" if alias.startswith("mcsim_input_") else "variable"
        diagnostics.append(
            Diagnostic(
                "MCSIM109",
                DiagnosticSeverity.WARNING,
                f"MCSim {kind} {name!r} renamed to {alias!r}; "
                "the original name is reserved in Kinedym",
            )
        )
    for span in model.jacobians:
        diagnostics.append(
            Diagnostic(
                "MCSIM108",
                DiagnosticSeverity.WARNING,
                "MCSim Jacobian callback omitted; translated ODE equations "
                "use the solver's numerical Jacobian",
                span,
            )
        )
    if isinstance(analysis, _MCMC):
        return _emit_mcmc_program(
            model,
            analysis,
            global_integrator,
            stem,
            time_unit,
            diagnostics,
            allow_truncation_approximation,
            input_root,
        )
    emitted_simulations = simulations
    model_names: list[str] = []
    for index, simulation in enumerate(emitted_simulations, 1):
        model_name = _identifier(
            f"MCSim_{stem}_{index if len(emitted_simulations) > 1 else ''}"
        )
        integrator = simulation.integrator or global_integrator
        run, warning = _run_config(model_name, integrator)
        runs.append(run)
        model_names.append(model_name)
        if warning is not None:
            diagnostics.append(warning)
        if _has_final_forcing_transition(model, simulation):
            diagnostics.append(
                Diagnostic(
                    "MCSIM104",
                    DiagnosticSeverity.WARNING,
                    "MCSim keeps the pre-transition forcing value at final "
                    "simulation time; Kinedym evaluates the new value",
                )
            )
        outputs.append(
            _emit_model(
                model,
                simulation,
                model_name,
                time_unit,
                run,
                scenario_name=f"{model_name}_Trajectory",
                random_exclusions=frozenset(
                    distribution.target for distribution in analysis.distributions
                )
                if isinstance(analysis, _MonteCarlo)
                else frozenset(analysis.parameters)
                | frozenset(d.target for d in analysis.distributions)
                if isinstance(analysis, _SetPoints)
                else frozenset(),
            )
        )
    if isinstance(analysis, _MonteCarlo):
        diagnostics.append(
            Diagnostic(
                "MCSIM106",
                DiagnosticSeverity.WARNING,
                "MonteCarlo solver settings are emitted as run metadata; pass "
                "MCSimRun.solver_options() when executing run_monte_carlo",
            )
        )
        for model_name, simulation in zip(model_names, simulations, strict=True):
            overridden = sorted(
                distribution.target
                for distribution in analysis.distributions
                if distribution.target in simulation.local_assignments
            )
            if overridden:
                diagnostics.append(
                    Diagnostic(
                        "MCSIM105",
                        DiagnosticSeverity.WARNING,
                        "Simulation overrides take precedence over MonteCarlo "
                        f"distributions for: {', '.join(overridden)}",
                    )
                )
            outputs.append(
                _emit_montecarlo(
                    model_name, simulation, analysis, model.derivatives, time_unit
                )
            )
    elif isinstance(analysis, _SetPoints):
        _validate_setpoints_distributions(model, analysis)
        file = _setpoints_file(model, simulations, analysis, stem, input_root)
        files.append(file)
        diagnostics.append(
            Diagnostic(
                "MCSIM106",
                DiagnosticSeverity.WARNING,
                "SetPoints solver settings are emitted as run metadata; pass "
                "MCSimRun.solver_options() when executing run_ensemble",
            )
        )
        if analysis.distributions:
            diagnostics.append(
                Diagnostic(
                    "MCSIM111",
                    DiagnosticSeverity.WARNING,
                    "SetPoints draws run once per row in declaration order and "
                    "are shared across Simulations; Kinedym uses a reproducible "
                    "PCG64 stream, not MCSim's random stream",
                )
            )
        for model_name, simulation in zip(model_names, simulations, strict=True):
            distributions = [
                distribution
                for distribution in analysis.distributions
                if distribution.target not in simulation.local_assignments
            ]
            outputs.append(
                "\n".join(
                    [
                        f"ensemble {model_name}_SetPoints for {model_name} {{",
                        f'  parameters = import("{file.path}")',
                        *(
                            [
                                "  seed = 20260905",
                                "  vary {",
                                *(
                                    f"    {distribution.target} ~ "
                                    + _montecarlo_distribution(
                                        distribution, model.derivatives
                                    )
                                    for distribution in distributions
                                ),
                                "  }",
                            ]
                            if distributions
                            else []
                        ),
                        "  metrics {",
                        *(
                            f"    {metric}"
                            for metric in _metric_lines(simulation, time_unit)
                        ),
                        "  }",
                        "}",
                    ]
                )
            )
    return "\n\n".join(outputs).rstrip() + "\n", runs, files, diagnostics


def _validate_setpoints_distributions(model: _Model, analysis: _SetPoints) -> None:
    known_parameters = set(model.globals) - {
        *model.states,
        *model.inputs,
        *model.outputs,
    }
    available = set(analysis.parameters)
    sampled: set[str] = set()
    for distribution in analysis.distributions:
        if distribution.target not in known_parameters:
            raise _ImportError(
                "MCSIM003",
                "SetPoints Distrib targets must be scalar model parameters",
                distribution.span,
            )
        if distribution.target in sampled:
            raise _ImportError(
                "MCSIM003",
                "repeated SetPoints Distrib targets are not supported",
                distribution.span,
            )
        for argument in distribution.arguments:
            if len(argument) == 1 and argument[0].text == distribution.target:
                raise _ImportError(
                    "MCSIM003",
                    "MCSim SetPoints distributions cannot reference themselves",
                    distribution.span,
                )
            if not _is_number(argument) and (
                len(argument) != 1 or argument[0].text not in available
            ):
                raise _ImportError(
                    "MCSIM003",
                    "SetPoints distribution parents must appear in "
                    "the parameter file or an earlier Distrib statement",
                    distribution.span,
                )
        sampled.add(distribution.target)
        available.add(distribution.target)


def _setpoints_file(
    model: _Model,
    simulations: list[_Simulation],
    analysis: _SetPoints,
    stem: str,
    input_root: Path,
) -> GeneratedFile:
    parameters = set(model.globals) - {*model.states, *model.inputs, *model.outputs}
    unknown = sorted(set(analysis.parameters) - parameters)
    if unknown:
        raise _ImportError(
            "MCSIM003",
            f"SetPoints names are not scalar model parameters: {', '.join(unknown)}",
        )
    overridden = sorted(
        (set(analysis.parameters) | {d.target for d in analysis.distributions})
        & {name for simulation in simulations for name in simulation.local_assignments}
    )
    if overridden:
        raise _ImportError(
            "MCSIM003",
            "SetPoints parameters also have Simulation assignments: "
            + ", ".join(overridden),
        )
    source = input_root / analysis.source
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise _ImportError(
            "MCSIM001", f"cannot read SetPoints file {source!s}: {error}"
        ) from error
    rows: list[dict[str, str]] = []
    for line_number, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < len(analysis.parameters) + 1:
            raise _ImportError(
                "MCSIM002", f"SetPoints row {line_number} has too few fields"
            )
        try:
            int(fields[0])
            values = [
                float(field) for field in fields[1 : len(analysis.parameters) + 1]
            ]
        except ValueError as error:
            raise _ImportError(
                "MCSIM002", f"SetPoints row {line_number} has a nonnumeric value"
            ) from error
        if not all(math.isfinite(value) for value in values):
            raise _ImportError("MCSIM002", f"SetPoints row {line_number} is not finite")
        rows.append(
            dict(
                zip(
                    analysis.parameters,
                    fields[1 : len(analysis.parameters) + 1],
                    strict=True,
                )
            )
        )
    if not rows or analysis.runs > len(rows):
        raise _ImportError("MCSIM002", "SetPoints file has fewer rows than requested")
    if analysis.runs:
        rows = rows[: analysis.runs]
    return GeneratedFile(f"{_identifier(stem)}_setpoints.csv", _csv(rows))


def _emit_montecarlo(
    model_name: str,
    simulation: _Simulation,
    analysis: _MonteCarlo,
    derivatives: dict[str, list[_Token]],
    time_unit: str,
) -> str:
    distributions = tuple(
        distribution
        for distribution in analysis.distributions
        if distribution.target not in simulation.local_assignments
    )
    if not distributions:
        raise _ImportError("MCSIM002", "MonteCarlo requires at least one Distrib")
    metrics = _metric_lines(simulation, time_unit)
    lines = [
        f"montecarlo {model_name}_MonteCarlo for {model_name} {{",
        f"  samples = {analysis.samples}",
        f"  seed = {analysis.seed}",
        "  vary {",
    ]
    for distribution in distributions:
        lines.append(
            f"    {distribution.target} ~ "
            f"{_montecarlo_distribution(distribution, derivatives)}"
        )
    lines.extend(["  }", "  metrics {"])
    lines.extend(f"    {metric}" for metric in metrics)
    lines.extend(["  }", "}"])
    return "\n".join(lines)


def _montecarlo_distribution(
    distribution: _Distribution, derivatives: dict[str, list[_Token]]
) -> str:
    family = distribution.family
    args = [_expression(argument, derivatives) for argument in distribution.arguments]
    if family in {"Uniform", "LogUniform"} and len(args) == 2:
        return f"{family.lower()}(lower = {args[0]}, upper = {args[1]})"
    if family == "Normal" and len(args) == 2:
        return f"normal(mean = {args[0]}, sd = {args[1]})"
    if family == "Normal_v" and len(args) == 2:
        return f"normal(mean = {args[0]}, sd = sqrt({args[1]}))"
    if family == "Normal_cv" and len(args) == 2:
        return f"normal(mean = {args[0]}, sd = abs({args[0]} * {args[1]}))"
    if family == "LogNormal" and len(args) == 2:
        # MCSim LogNormal(gm, gsd) is already a geometric mean / geometric SD,
        # exactly Kinedym's `gm`/`gsd` pair -- translate verbatim, no log().
        return f"lognormal(gm = {args[0]}, gsd = {args[1]})"
    if family == "LogNormal_v" and len(args) == 2:
        # LogNormal_v's second argument is a log-scale variance.
        return f"lognormal(meanlog = log({args[0]}), sdlog = sqrt({args[1]}))"
    if family in {"TruncLogNormal", "TruncLogNormal_v"} and len(args) == 4:
        scale = (
            f"sdlog = sqrt({args[1]})" if family.endswith("_v") else f"gsd = {args[1]}"
        )
        return (
            f"trunclognormal(gm = {args[0]}, {scale}, "
            f"lower = {args[2]}, upper = {args[3]})"
        )
    if family in {"TruncNormal", "TruncNormal_v", "TruncNormal_cv"} and len(args) == 4:
        sd = args[1]
        if family.endswith("_v"):
            sd = f"sqrt({sd})"
        elif family.endswith("_cv"):
            sd = f"abs({args[0]} * {sd})"
        return (
            f"truncnormal(mean = {args[0]}, sd = {sd}, "
            f"lower = {args[2]}, upper = {args[3]})"
        )
    if family == "Beta" and len(args) == 2:
        return f"beta(alpha = {args[0]}, beta = {args[1]})"
    if family == "Beta" and len(args) == 4:
        return (
            f"scaled_beta(alpha = {args[0]}, beta = {args[1]}, "
            f"lower = {args[2]}, upper = {args[3]})"
        )
    named = {
        "Gamma": ("gamma", ("shape", "rate")),
        "InvGamma": ("invgamma", ("shape", "scale")),
        "Exponential": ("exponential", ("rate",)),
        "HalfNormal": ("halfnormal", ("sd",)),
        "HalfCauchy": ("halfcauchy", ("scale",)),
        "Cauchy": ("cauchy", ("scale",)),
        "StudentT": ("student_t", ("df", "loc", "scale")),
        "GenLogNormal": (
            "genlognormal",
            ("mean", "sd_normal", "sd_log"),
        ),
        "Piecewise": (
            "piecewise_density",
            ("minimum", "left", "right", "maximum"),
        ),
        "TruncInvGamma": (
            "truncinvgamma",
            ("shape", "scale", "lower", "upper"),
        ),
        "NegativeBinomial": (
            "negative_binomial",
            ("failures", "probability"),
        ),
        "BinomialBeta": (
            "binomial_beta",
            ("expectation", "alpha", "beta"),
        ),
        "Poisson": ("poisson", ("rate",)),
        "Binomial": ("binomial", ("probability", "trials")),
    }
    if family in named and len(args) == len(named[family][1]):
        translated, names = named[family]
        return (
            translated
            + "("
            + ", ".join(
                f"{name} = {value}" for name, value in zip(names, args, strict=True)
            )
            + ")"
        )
    if family == "Chi2" and len(args) == 1:
        return f"gamma(shape = {args[0]} / 2, rate = 0.5)"
    raise _ImportError(
        "MCSIM003",
        f"unsupported MonteCarlo distribution {family!r} with {len(args)} arguments",
    )


def _metric_lines(simulation: _Simulation, time_unit: str) -> list[str]:
    metrics = []
    for output, time in _report_points(simulation):
        label = _identifier(
            f"{output}_{_format_number(time).replace('.', '_')}_{time_unit}"
        )
        metrics.append(f"{label} = {output} at {_format_number(time)} [{time_unit}]")
    if not metrics:
        raise _ImportError("MCSIM002", "statistical simulation has no report metrics")
    return metrics


def _report_points(simulation: _Simulation) -> list[tuple[str, float]]:
    result: list[tuple[str, float]] = []
    for kind, arguments in simulation.reports:
        if kind == "PrintStep":
            if len(arguments) < 4:
                raise _ImportError(
                    "MCSIM002", "PrintStep requires outputs, start, end, step"
                )
            outputs = [_argument_name(value) for value in arguments[:-3]]
            times = _expanded_times(
                *(float(_number(value)) for value in arguments[-3:])
            )
        else:
            first_time = next(
                (index for index, value in enumerate(arguments) if _is_number(value)),
                None,
            )
            if first_time is None:
                raise _ImportError(
                    "MCSIM003", "Print output/time separation is ambiguous"
                )
            outputs = [_argument_name(value) for value in arguments[:first_time]]
            times = [float(_number(value)) for value in arguments[first_time:]]
        result.extend((output, time) for output in outputs for time in times)
    return result


def _has_final_forcing_transition(model: _Model, simulation: _Simulation) -> bool:
    points = _report_points(simulation)
    if not points:
        return False
    horizon = max(time for _, time in points)
    values: dict[str, float] = {}
    for name, expression in {**model.globals, **simulation.assignments}.items():
        try:
            values[name] = float(_number(expression))
        except _ImportError:
            continue

    def numeric(argument: list[_Token]) -> float | None:
        if len(argument) == 1 and argument[0].text in values:
            return values[argument[0].text]
        try:
            return float(_number(argument))
        except _ImportError:
            return None

    expressions = [*model.globals.values(), *simulation.assignments.values()]
    for expression in expressions:
        if not expression or expression[0].text not in {
            "PerDose",
            "PerExp",
            "PerTransit",
            "NDoses",
            "Spikes",
        }:
            continue
        name = expression[0].text
        arguments = _call_arguments(expression)
        transitions: list[float] = []
        if name in {"NDoses", "Spikes"}:
            count = int(numeric(arguments[0]) or 0)
            transitions = [
                value
                for argument in arguments[1 + count :]
                if (value := numeric(argument)) is not None
            ]
        else:
            period = numeric(arguments[1])
            offset = numeric(arguments[2])
            if period is None or offset is None or period <= 0:
                continue
            transition = offset
            while transition <= horizon:
                transitions.append(transition)
                if name == "PerDose":
                    exposure = numeric(arguments[3])
                    if exposure is not None:
                        transitions.append(transition + min(exposure, period))
                transition += period
        if any(
            math.isclose(value, horizon, rel_tol=1e-12, abs_tol=1e-12)
            for value in transitions
        ):
            return True
    return False


def _mcmc_distribution(
    node: _Node, branch: _Branch, allow_truncation_approximation: bool
) -> str:
    distribution = node.declaration
    supported = {
        "Uniform",
        "LogUniform",
        "Normal",
        "Normal_v",
        "Normal_cv",
        "LogNormal",
        "LogNormal_v",
        "TruncNormal",
        "TruncNormal_v",
        "TruncNormal_cv",
        "TruncLogNormal",
        "TruncLogNormal_v",
        "Gamma",
        "InvGamma",
        "Exponential",
        "HalfNormal",
        "HalfCauchy",
        "Chi2",
    }
    if distribution.family not in supported:
        raise _ImportError(
            "MCSIM003",
            f"unsupported MCMC distribution {distribution.family!r}",
            distribution.span,
        )
    arguments = [
        branch.reference(parent, node.site) if parent else _number(tokens)
        for parent, tokens in zip(node.parents, distribution.arguments, strict=True)
    ]
    family = distribution.family
    if family == "LogUniform":
        if len(arguments) != 2:
            raise _ImportError(
                "MCSIM002", "LogUniform requires two arguments", distribution.span
            )
        return f"mcsim_loguniform(lower = {arguments[0]}, upper = {arguments[1]})"
    if (
        family in {"TruncLogNormal", "TruncLogNormal_v"}
        and allow_truncation_approximation
    ):
        if len(arguments) != 4:
            raise _ImportError(
                "MCSIM002", f"{family} requires four arguments", distribution.span
            )
        # The emission gate requires explicit opt-in and diagnoses each clone.
        family = family.removeprefix("Trunc")
        arguments = arguments[:2]
    translated = _Distribution(
        distribution.target,
        family,
        tuple([_synthetic_token(argument)] for argument in arguments),
        distribution.span,
    )
    return _montecarlo_distribution(translated, {})


def _mcmc_parameter_blocks(
    branch: _Branch,
    allow_truncation_approximation: bool,
    initial_values: dict[_Site, float] | None = None,
) -> list[str]:
    priors: list[str] = []
    conditionals: dict[str, dict[str, str]] = {}
    signatures: dict[tuple[str, str], tuple[str, ...]] = {}
    for node in branch.nodes:
        distribution = _mcmc_distribution(node, branch, allow_truncation_approximation)
        parameter = branch.parameter_name(node.site)
        if node.site in branch.populations:
            priors.append(f"    {parameter} ~ {distribution}")
            continue
        factor = branch.factors[0 if branch.scalar_nodes else len(node.site.path)]
        if node.fixed is not None:
            distribution = (
                distribution[:-1] + f", conditioned = {_number(list(node.fixed))})"
            )
        elif initial_values is not None:
            distribution = (
                distribution[:-1] + f", initial = {initial_values[node.site]!r})"
            )
        rows = conditionals.setdefault(parameter, {})
        # Keep even diagnosed truncation differences visible across branches.
        signature = tuple(t.text for arg in node.declaration.arguments[2:] for t in arg)
        if factor in rows and (
            rows[factor] != distribution or signatures[parameter, factor] != signature
        ):
            raise _ImportError(
                "MCSIM003",
                "conditional distributions differ across MCSim branches",
                node.declaration.span,
            )
        rows[factor] = distribution
        signatures[parameter, factor] = signature
    lines = ["  priors {", *priors, "  }"] if priors else []
    if conditionals:
        spine = " -> ".join(branch.factors.values())
        complete = all(
            len(rows) == len(branch.factors) for rows in conditionals.values()
        )
        lines.append("  hierarchical {")
        if complete:
            lines.append(f"    nested {spine}")
            selection = ""
        else:
            lines.append(f"    nested mcsim_groups = {spine}")
            selection = " in mcsim_groups"
        for parameter, rows in conditionals.items():
            lines.append(f"    {parameter}{selection} {{")
            lines.extend(
                f"      {factor} ~ {distribution}"
                for factor, distribution in rows.items()
            )
            lines.append("    }")
        lines.append("  }")
    return lines


@dataclass(frozen=True, slots=True)
class _Observation:
    observed: str
    prediction: str
    error: str
    noise: str | None = None
    trials: str | None = None
    noise_prediction: str | None = None

    @property
    def error_expression(self) -> str:
        if self.error == "binomial":
            return f'binomial(trials = "trials_{self.prediction}")'
        return self.error


def _mcmc_observations(leaf: _Leaf) -> dict[str, _Observation]:
    if not leaf.likelihoods:
        raise _ImportError(
            "MCSIM003",
            "each Simulation requires an effective Likelihood",
            leaf.simulation.span,
        )
    result: dict[str, _Observation] = {}
    for likelihood in leaf.likelihoods:
        observation = _mcmc_observation(leaf, likelihood)
        if observation.prediction in result:
            raise _ImportError(
                "MCSIM003",
                "multiple likelihoods for one prediction are unsupported",
                leaf.simulation.span,
            )
        result[observation.prediction] = observation
    return result


def _mcmc_observation(leaf: _Leaf, likelihood: list[list[_Token]]) -> _Observation:
    output = _likelihood_output(likelihood)
    family = _argument_name(likelihood[1])
    if len(likelihood) != 4 or family not in {
        "Normal",
        "Normal_v",
        "LogNormal",
        "LogNormal_v",
        "Binomial",
    }:
        raise _ImportError(
            "MCSIM003", "unsupported MCMC observation likelihood", leaf.simulation.span
        )
    prediction = likelihood[2]
    if (
        len(prediction) != 4
        or prediction[0].text != "Prediction"
        or prediction[1].text != "("
        or prediction[3].text != ")"
        or not prediction[2].text.isidentifier()
    ):
        raise _ImportError(
            "MCSIM003",
            "Likelihood requires Prediction(output)",
            prediction[0].span,
        )
    predicted = prediction[2].text
    if family == "Binomial":
        trials = likelihood[3]
        if (
            len(trials) == 4
            and tuple(t.text for t in (trials[0], trials[1], trials[3]))
            == ("Data", "(", ")")
            and trials[2].text.isidentifier()
        ):
            trial_source = trials[2].text
        elif not any(leaf.likelihood_parents[output]):
            count = float(_number(trials))
            if not math.isfinite(count) or count < 0 or not count.is_integer():
                raise _ImportError(
                    "MCSIM002",
                    "Binomial trials must be nonnegative integers",
                    trials[0].span,
                )
            trial_source = _format_number(count)
        else:
            raise _ImportError(
                "MCSIM003",
                "Binomial trials must be Data(name) or a fixed integer",
                trials[0].span,
            )
        return _Observation(output, predicted, "binomial", trials=trial_source)
    if predicted != output:
        raise _ImportError(
            "MCSIM003",
            "continuous likelihood requires a matching Prediction(output)",
            prediction[0].span,
        )
    scale_tokens = likelihood[3]
    if (
        len(scale_tokens) == 4
        and tuple(
            token.text for token in (scale_tokens[0], scale_tokens[1], scale_tokens[3])
        )
        == ("Prediction", "(", ")")
        and scale_tokens[2].text.isidentifier()
    ):
        name = scale_tokens[2].text
        scale_expression = f"prediction({name})"
        if family.endswith("_v"):
            scale_expression = f"sqrt({scale_expression})"
        elif family == "LogNormal":
            scale_expression = f"log({scale_expression})"
        return _Observation(
            output,
            predicted,
            "lognormal" if family.startswith("Log") else "normal",
            scale_expression,
            noise_prediction=name,
        )
    parent = leaf.likelihood_parents[output][1]
    if parent is not None:
        if leaf.bindings.get(parent.parameter) != parent:
            raise _ImportError(
                "MCSIM003",
                "likelihood scale resolves to a shadowed sampling site",
                likelihood[3][0].span,
            )
        scale_expression = f"sampled({parent.parameter})"
        if family.endswith("_v"):
            scale_expression = f"sqrt({scale_expression})"
        elif family == "LogNormal":
            scale_expression = f"log({scale_expression})"
        return _Observation(
            output,
            predicted,
            "lognormal" if family.startswith("Log") else "normal",
            scale_expression,
        )
    scale = float(_number(likelihood[3]))
    if family.endswith("_v"):
        scale = math.sqrt(scale) if scale >= 0 else math.nan
    elif family == "LogNormal":
        scale = math.log(scale) if scale > 0 else math.nan
    if not math.isfinite(scale) or scale <= 0:
        raise _ImportError(
            "MCSIM003",
            "likelihood scale must be finite and positive",
            likelihood[3][0].span,
        )
    return _Observation(
        output,
        predicted,
        "lognormal" if family.startswith("Log") else "normal",
        _format_number(scale),
    )


def _mcmc_conditions(
    model: _Model, branch: _Branch
) -> tuple[_Model, dict[str, list[_Token]], dict[str, list[str]]]:
    """Separate shared model defaults from fixed per-simulation covariates."""
    names = {
        name
        for leaf in branch.leaves
        for name, value in leaf.bindings.items()
        if isinstance(value, tuple)
    }
    shared: dict[str, list[_Token]] = {}
    varying: dict[str, list[str]] = {}
    lowered = _freeze_global_defaults(
        model,
        {name for leaf in branch.leaves for name in leaf.bindings}
        | set(model.initialize),
    )
    lowered = replace(lowered, globals=dict(lowered.globals), input_variants={})
    occupied = {
        *model.globals,
        *model.states,
        *model.inputs,
        *model.outputs,
        *model.derived,
        *model.initialize,
    }

    def fresh(prefix: str) -> str:
        while prefix in occupied:
            prefix += "_"
        occupied.add(prefix)
        return prefix

    def parameter(prefix: str, values: list[str]) -> str:
        name = fresh(prefix)
        lowered.globals[name] = [_synthetic_token(values[0])]
        varying[name] = values
        return name

    for leaf in branch.leaves:
        effective = {
            name: list(value)
            for name, value in leaf.bindings.items()
            if isinstance(value, tuple)
        }
        simulation = replace(leaf.simulation, assignments=effective)
        _validate_simulation_assignments(model, simulation)
        _validate_start_time(model, simulation)
        _state_resets(model, simulation)
        for name, expression in effective.items():
            if name not in model.inputs and not _is_number(expression):
                raise _ImportError(
                    "MCSIM003",
                    "MCMC fixed scalar assignments must be numeric",
                    expression[0].span,
                )
    for name in sorted(names):
        values = [
            leaf.bindings.get(
                name, tuple(model.globals.get(name, [_synthetic_token("0")]))
            )
            for leaf in branch.leaves
        ]
        if any(isinstance(value, _Site) for value in values):
            raise _ImportError(
                "MCSIM003", "mixed fixed and sampled parameter bindings are unsupported"
            )
        expressions = [list(value) for value in values if not isinstance(value, _Site)]
        if len({tuple(t.text for t in value) for value in expressions}) == 1:
            shared[name] = expressions[0]
        else:
            if name in model.inputs and not all(
                _is_number(value) for value in expressions
            ):
                if lowered.input_selector is None:
                    lowered.input_selector = parameter(
                        "mcsim_simulation",
                        [str(index) for index in range(len(branch.leaves))],
                    )
                lowered.input_variants[name] = tuple(
                    tuple(value) for value in expressions
                )
                shared[name] = [_synthetic_token("0")]
            elif name in {*model.states, *model.inputs, *model.initialize}:
                alias = parameter(
                    f"mcsim_initial_{name}", [_number(value) for value in expressions]
                )
                shared[name] = [_synthetic_token(alias)]
            else:
                varying[name] = [_number(value) for value in expressions]
    has_resets = any(
        value and value[0].text == "Events" for value in model.globals.values()
    ) or any(
        value and value[0].text == "Events"
        for leaf in branch.leaves
        for value in leaf.bindings.values()
        if isinstance(value, tuple)
    )
    horizons = [
        max(time for _, time in _report_points(leaf.simulation))
        for leaf in branch.leaves
    ]
    if has_resets and len(set(horizons)) > 1:
        lowered.simulation_end = parameter(
            "mcsim_report_end", [_format_number(time) for time in horizons]
        )
    return lowered, shared, varying


def _mcmc_select(selector: str, values: list[list[_Token]]) -> list[_Token]:
    fallback = values[-1]
    if all(
        tuple(t.text for t in value) == tuple(t.text for t in fallback)
        for value in values[:-1]
    ):
        return fallback
    expression = [_synthetic_token("select"), _synthetic_token("(")]
    for index, value in enumerate(values[:-1]):
        expression.extend(
            [
                _synthetic_token(selector),
                _synthetic_token("=="),
                _synthetic_token(str(index)),
                _synthetic_token("->"),
                *value,
                _synthetic_token(","),
            ]
        )
    expression.extend(
        [
            _synthetic_token("otherwise"),
            _synthetic_token("->"),
            *fallback,
            _synthetic_token(")"),
        ]
    )
    return expression


def _mcmc_scalar_likelihoods(
    model: _Model,
    branch: _Branch,
    selector: str,
) -> tuple[_Model, _Branch]:
    """Bind each likelihood to its exact source scale site, including fixed ones."""
    scales: dict[str, list[list[_Token]]] = {}
    names: dict[str, str] = {}
    occupied = {
        *model.globals,
        *model.derived,
        *model.states,
        *model.inputs,
        *model.outputs,
    }
    for index, leaf in enumerate(branch.leaves):
        for likelihood in leaf.likelihoods:
            output = _likelihood_output(likelihood)
            family = _argument_name(likelihood[1])
            if family not in {"Normal", "Normal_v", "LogNormal", "LogNormal_v"}:
                continue
            if len(likelihood) != 4:
                raise _ImportError(
                    "MCSIM003",
                    "unsupported MCMC observation likelihood",
                    leaf.simulation.span,
                )
            parent = leaf.likelihood_parents[output][1]
            if parent is not None:
                value = [_synthetic_token(branch.site_names[parent])]
            else:
                # Preserve static-scale validation and Prediction syntax checks.
                _mcmc_observation(leaf, likelihood)
                tokens = likelihood[3]
                value = (
                    [tokens[2]]
                    if len(tokens) == 4 and tokens[0].text == "Prediction"
                    else tokens
                )
            # Canonicalize to variance, with invalid raw SD/GSD represented by a
            # finite negative variance so rejection occurs in the likelihood.
            if family in {"Normal", "LogNormal"}:
                threshold = "1" if family == "LogNormal" else "0"
                squared = (
                    [
                        _synthetic_token("log"),
                        _synthetic_token("("),
                        *value,
                        _synthetic_token(")"),
                    ]
                    if family == "LogNormal"
                    else value
                )
                value = [
                    _synthetic_token("("),
                    *value,
                    _synthetic_token(">"),
                    _synthetic_token(threshold),
                    _synthetic_token("?"),
                    _synthetic_token("pow"),
                    _synthetic_token("("),
                    *squared,
                    _synthetic_token(","),
                    _synthetic_token("2"),
                    _synthetic_token(")"),
                    _synthetic_token(":"),
                    _synthetic_token("-1"),
                    _synthetic_token(")"),
                ]
            if output not in scales:
                name = f"mcsim_variance_{output}"
                while name in occupied:
                    name += "_"
                occupied.add(name)
                names[output] = name
                scales[output] = [list(value) for _ in branch.leaves]
            scales[output][index] = value
    derived = dict(model.derived)
    outputs = dict(model.calc_outputs)
    for output, values in scales.items():
        expression = _mcmc_select(selector, values)
        derived[names[output]] = expression
        outputs[names[output]] = expression
    leaves: list[_Leaf] = []
    for leaf in branch.leaves:
        likes: list[list[list[_Token]]] = []
        parents = dict(leaf.likelihood_parents)
        for likelihood in leaf.likelihoods:
            output = _likelihood_output(likelihood)
            if output not in scales:
                likes.append(likelihood)
                continue
            family = _argument_name(likelihood[1])
            canonical = "LogNormal_v" if family.startswith("Log") else "Normal_v"
            likes.append(
                [
                    likelihood[0],
                    [_synthetic_token(canonical)],
                    likelihood[2],
                    [
                        _synthetic_token("Prediction"),
                        _synthetic_token("("),
                        _synthetic_token(names[output]),
                        _synthetic_token(")"),
                    ],
                ]
            )
            parents[output] = (None, None)
        leaves.append(replace(leaf, likelihoods=likes, likelihood_parents=parents))
    return replace(
        model,
        derived=derived,
        calc_outputs=outputs,
        outputs=[*model.outputs, *names.values()],
    ), replace(branch, leaves=tuple(leaves))


def _mcmc_scalar_conditions(
    model: _Model,
    branch: _Branch,
) -> tuple[_Model, dict[str, list[_Token]], dict[str, list[str]], str]:
    """Bind exactly the source sites that exist, retaining one joint posterior."""
    parameters = {node.site.parameter for node in branch.nodes}
    frozen = _freeze_global_defaults(model, parameters | set(model.initialize))
    leaves = tuple(
        replace(
            leaf,
            bindings={
                name: value
                for name, value in leaf.bindings.items()
                if name not in parameters
            },
        )
        for leaf in branch.leaves
    )
    lowered, shared, covariates = _mcmc_conditions(
        frozen, replace(branch, leaves=leaves)
    )
    occupied = {
        *lowered.globals,
        *lowered.derived,
        *lowered.states,
        *lowered.inputs,
        *lowered.outputs,
        *lowered.initialize,
        *branch.site_names.values(),
    }
    selector = "mcsim_leaf"
    while selector in occupied:
        selector += "_"
    lowered.globals[selector] = [_synthetic_token("0")]
    covariates[selector] = [str(index) for index in range(len(branch.leaves))]
    for node in branch.nodes:
        default = (
            list(node.fixed)
            if node.fixed is not None
            else frozen.globals.get(node.site.parameter, [])
        )
        lowered.globals[branch.site_names[node.site]] = (
            default if _is_number(default) else [_synthetic_token("1")]
        )
    for parameter in sorted(parameters):
        values: list[list[_Token]] = []
        for leaf in branch.leaves:
            binding = leaf.bindings.get(parameter)
            if isinstance(binding, _Site):
                values.append([_synthetic_token(branch.site_names[binding])])
            elif binding is not None:
                values.append(list(binding))
            else:
                values.append(
                    list(frozen.globals.get(parameter, [_synthetic_token("0")]))
                )
        expression = _mcmc_select(selector, values)
        lowered.globals[parameter] = expression
        # Initialize rewriting a fitted source parameter is a separate semantic
        # boundary, shared with dense lowering, and must not hide the selector.
        if parameter in lowered.initialize:
            raise _ImportError(
                "MCSIM003",
                "Initialize overwrites a sampled scalar-site parameter",
                lowered.initialize[parameter][0].span,
            )
    return lowered, shared, covariates, selector


def _freeze_global_defaults(model: _Model, changed: set[str]) -> _Model:
    """MCSim evaluates global defaults before Simulation overrides/Initialize."""
    targets = {
        name
        for name, expression in model.globals.items()
        if name not in model.inputs
        and any(token.text in changed for token in expression)
    }
    if not targets:
        return model
    from kinedym.backends.scipy import eval_expression
    from kinedym.parser.expressions import parse_expression

    environment: dict[str, float] = dict.fromkeys(
        {*model.globals, *model.states, *model.inputs, *model.outputs}, 0.0
    )
    defaults = dict(model.globals)
    for name, expression in model.globals.items():
        if name in model.inputs:
            if _is_number(expression):
                environment[name] = float(_number(expression))
            continue
        text = _expression(expression, model.derivatives)
        scanned = lex(SourceFile("MCSim global default", text))
        if scanned.value is None:
            raise _ImportError(
                "MCSIM003", "cannot evaluate MCSim global default", expression[0].span
            )
        parsed = parse_expression(scanned.value)
        if parsed.value is None:
            raise _ImportError(
                "MCSIM003", "cannot evaluate MCSim global default", expression[0].span
            )
        try:
            value = float(eval_expression(parsed.value, environment))
        except (ArithmeticError, KeyError, ValueError) as error:
            raise _ImportError(
                "MCSIM003",
                f"cannot evaluate global default {name!r}: {error}",
                expression[0].span,
            ) from error
        if not math.isfinite(value):
            raise _ImportError(
                "MCSIM002", "global defaults must be finite", expression[0].span
            )
        environment[name] = value
        if name in targets:
            defaults[name] = [_synthetic_token(_format_number(value))]
    return replace(model, globals=defaults)


def _mcmc_data(
    branch: _Branch,
    specs: dict[str, _Observation],
    time_unit: str,
    covariates: dict[str, list[str]],
) -> tuple[dict[str, list[dict[str, str]]], dict[str, str]]:
    outputs = list(specs)
    trial_columns = {
        f"trials_{name}" for name, spec in specs.items() if spec.error == "binomial"
    }
    if trial_columns & {*outputs, f"time_{time_unit}", *branch.factors.values()}:
        raise _ImportError(
            "MCSIM003",
            "generated Binomial trial column collides with observation columns",
        )
    used = {*outputs, f"time_{time_unit}", *branch.factors.values(), *trial_columns}
    if len(used) != len(branch.factors) + len(outputs) + len(trial_columns) + 1:
        raise _ImportError(
            "MCSIM003",
            "observation name collides with generated hierarchy/time columns",
        )
    columns: dict[str, str] = {}
    for name in covariates:
        column = f"covariate_{name}"
        while column in used:
            column += "_"
        used.add(column)
        columns[name] = column
    rows: dict[str, list[dict[str, str]]] = {output: [] for output in outputs}
    for index, leaf in enumerate(branch.leaves):
        reports = _report_points(leaf.simulation)
        labels = {
            factor: "joint" if depth == 0 else "_".join(map(str, leaf.path[:depth]))
            for depth, factor in branch.factors.items()
        }
        labels.update(
            (columns[name], values[index]) for name, values in covariates.items()
        )
        count = 0
        leaf_specs = _mcmc_observations(leaf)
        for output in outputs:
            if output not in leaf_specs:
                continue
            points = [time for name, time in reports if name == output]
            spec = specs[output]
            observations = leaf.simulation.data.get(spec.observed)
            if observations is None or len(observations) != len(points):
                raise _ImportError(
                    "MCSIM002",
                    f"Data values for {output!r} must match reported observation times",
                    leaf.simulation.span,
                )
            trial_values = (
                leaf.simulation.data.get(spec.trials)
                if spec.trials is not None
                else None
            )
            if (
                spec.error == "binomial"
                and spec.trials is not None
                and spec.trials.isidentifier()
                and (trial_values is None or len(trial_values) != len(points))
            ):
                raise _ImportError(
                    "MCSIM002",
                    "Binomial trial data must match prediction report times",
                    leaf.simulation.span,
                )
            for row_index, (time, value) in enumerate(
                zip(points, observations, strict=True)
            ):
                observed = _number(value)
                if float(observed) != -1:
                    trial_row: dict[str, str] = {}
                    if spec.error == "binomial":
                        trial = (
                            _number(trial_values[row_index])
                            if trial_values is not None
                            else spec.trials
                        )
                        assert trial is not None
                        n = float(trial)
                        y = float(observed)
                        if (
                            not math.isfinite(n)
                            or not math.isfinite(y)
                            or n < 0
                            or not n.is_integer()
                            or y < 0
                            or not y.is_integer()
                            or y > n
                        ):
                            raise _ImportError(
                                "MCSIM002",
                                "Binomial counts must be integers: "
                                "0 <= observed <= trials",
                                leaf.simulation.span,
                            )
                        trial_row[f"trials_{output}"] = trial
                    rows[output].append(
                        {
                            **labels,
                            **trial_row,
                            f"time_{time_unit}": _format_number(time),
                            output: observed,
                        }
                    )
                    count += 1
        if count == 0:
            raise _ImportError(
                "MCSIM003",
                "Simulation data is entirely missing; dropping its "
                "sampling sites is not equivalent",
                leaf.simulation.span,
            )
    if any(not values for values in rows.values()):
        raise _ImportError(
            "MCSIM003", "an observed output is entirely missing across the branch"
        )
    return rows, columns


def _mcmc_data_sources(
    branch: _Branch,
    branch_name: str,
    rows: dict[str, list[dict[str, str]]],
    time_unit: str,
) -> list[tuple[GeneratedFile, list[str]]]:
    outputs = list(rows)
    if len(outputs) == 1:
        return [
            (
                GeneratedFile(f"{branch_name}_mcmc_data.csv", _csv(rows[outputs[0]])),
                outputs,
            )
        ]
    if branch.factors:
        # Separate sources preserve asynchronous schedules and per-output missing
        # values without introducing artificial observations or blank CSV cells.
        return [
            (
                GeneratedFile(f"{branch_name}_mcmc_data_{output}.csv", _csv(values)),
                [output],
            )
            for output, values in rows.items()
        ]
    reference = rows[outputs[0]]
    times = [row[f"time_{time_unit}"] for row in reference]
    if any(
        [row[f"time_{time_unit}"] for row in values] != times
        for values in rows.values()
    ):
        raise _ImportError(
            "MCSIM003",
            "flat multi-output estimation requires aligned nonmissing report times",
            branch.leaves[0].simulation.span,
        )
    merged = [
        {
            **row,
            **{
                key: value
                for output in outputs
                for key, value in rows[output][index].items()
            },
        }
        for index, row in enumerate(reference)
    ]
    return [(GeneratedFile(f"{branch_name}_mcmc_data.csv", _csv(merged)), outputs)]


def _normalize_output_distributions(level: _Level, outputs: frozenset[str]) -> None:
    retained: list[_Distribution] = []
    for distribution in level.distributions:
        if distribution.target in outputs:
            level.likelihoods.append(
                [
                    [_synthetic_token(distribution.target)],
                    [_synthetic_token(distribution.family)],
                    *distribution.arguments,
                ]
            )
        else:
            retained.append(distribution)
    level.distributions = retained
    for child in level.levels:
        _normalize_output_distributions(child, outputs)


def _load_external_observations(
    analysis: _MCMC,
    input_root: Path,
    stem: str,
) -> tuple[GeneratedFile, ...]:
    if not analysis.arguments:
        return ()
    filename = _argument_string(analysis.arguments[2])
    if not filename:
        return ()
    source = input_root / filename
    try:
        content = source.read_text()
    except (OSError, UnicodeError) as error:
        raise _ImportError(
            "MCSIM001",
            f"cannot read external MCMC data {str(source)!r}: {error}",
            analysis.arguments[2][0].span,
        ) from error
    lines = content.splitlines()
    if not lines:
        raise _ImportError(
            "MCSIM002", f"external MCMC data {str(source)!r} has no header line"
        )
    # ReadDataFile skips the first line unconditionally. Remaining whitespace
    # separates numbers; it is not a CSV and row boundaries have no meaning.
    values = " ".join(lines[1:]).split()
    for value in values:
        try:
            finite = math.isfinite(float(value))
        except ValueError as error:
            raise _ImportError(
                "MCSIM002",
                f"invalid external MCMC data value {value!r} in {str(source)!r}",
            ) from error
        if not finite:
            raise _ImportError(
                "MCSIM002",
                f"external MCMC data must be finite: {value!r} in {str(source)!r}",
            )
    position = 0

    def visit(level: _Level) -> None:
        nonlocal position
        for child in level.children:
            if isinstance(child, _Level):
                visit(child)
                continue
            data: dict[str, list[list[_Token]]] = {}
            for output, _ in _report_points(child):
                if position >= len(values):
                    raise _ImportError(
                        "MCSIM002",
                        f"external MCMC data {str(source)!r} is too short "
                        f"for reported output {output!r}",
                        child.span,
                    )
                data.setdefault(output, []).append([_synthetic_token(values[position])])
                position += 1
            child.data = data

    visit(analysis.root)
    if position != len(values):
        raise _ImportError(
            "MCSIM002",
            f"external MCMC data {str(source)!r} has "
            f"{len(values) - position} extra values",
        )
    return (GeneratedFile(f"{_identifier(stem)}_mcsim_external_data.txt", content),)


def _load_restart_values(
    analysis: _MCMC,
    nodes: tuple[_Node, ...],
    input_root: Path,
    stem: str,
    *,
    check_conditioned: bool = True,
) -> tuple[dict[_Site, float] | None, tuple[GeneratedFile, ...]]:
    if not analysis.arguments:
        return None, ()
    filename = _argument_string(analysis.arguments[1])
    if not filename:
        return None, ()
    source = input_root / filename
    try:
        content = source.read_text()
    except (OSError, UnicodeError) as error:
        raise _ImportError(
            "MCSIM001",
            f"cannot read MCMC restart file {str(source)!r}: {error}",
            analysis.arguments[1][0].span,
        ) from error
    # ReadRestart skips a header and a dummy first field, then reads sites in
    # native depth-first declaration order. Header names and trailing fields
    # (such as saved densities) are deliberately not used to bind parameters.
    values: list[float] | None = None
    for line_number, line in enumerate(content.splitlines()[1:], 2):
        fields = line.split()
        if not fields:
            continue
        if len(fields) < len(nodes) + 1:
            raise _ImportError(
                "MCSIM002",
                f"MCMC restart row {line_number} has too few parameter values",
            )
        try:
            values = [float(value) for value in fields[1 : len(nodes) + 1]]
        except ValueError as error:
            raise _ImportError(
                "MCSIM002", f"MCMC restart row {line_number} has a nonnumeric parameter"
            ) from error
        if not all(math.isfinite(value) for value in values):
            raise _ImportError(
                "MCSIM002", f"MCMC restart row {line_number} has a nonfinite parameter"
            )
    if values is None:
        raise _ImportError("MCSIM002", "MCMC restart file has no parameter rows")
    initial_values = {
        node.site: value for node, value in zip(nodes, values, strict=True)
    }
    for node in nodes:
        if (
            check_conditioned
            and node.fixed is not None
            and initial_values[node.site] != float(_number(list(node.fixed)))
        ):
            raise _ImportError(
                "MCSIM003",
                f"restart value for conditioned site {node.site.column} differs "
                "from its fixed assignment",
                node.declaration.span,
            )
    return initial_values, (
        GeneratedFile(f"{_identifier(stem)}_mcsim_restart.txt", content),
    )


def _emit_mcmc_program(
    model: _Model,
    analysis: _MCMC,
    global_integrator: list[_Token] | None,
    stem: str,
    time_unit: str,
    diagnostics: list[Diagnostic],
    allow_truncation_approximation: bool,
    input_root: Path,
) -> tuple[str, list[MCSimRun], list[GeneratedFile], list[Diagnostic]]:
    mode = float(_number(analysis.arguments[4])) if analysis.arguments else 0
    if mode not in {0, 1}:
        raise _ImportError(
            "MCSIM003", "only MCMC modes 0 (sampling) and 1 (prediction) are supported"
        )
    _normalize_output_distributions(
        analysis.root, frozenset({*model.outputs, *model.states})
    )
    external_files = _load_external_observations(analysis, input_root, stem)
    graph = _expand_hierarchy(analysis.root)
    initial_values, restart_files = _load_restart_values(
        analysis, graph.nodes, input_root, stem, check_conditioned=mode != 1
    )
    if mode == 1:
        if initial_values is None:
            raise _ImportError(
                "MCSIM003", "MCMC prediction mode 1 requires a restart file"
            )
        return _emit_mcmc_predictions(
            model,
            graph.nodes,
            graph.leaves,
            initial_values,
            global_integrator,
            stem,
            time_unit,
            diagnostics,
            [*external_files, *restart_files],
        )
    if initial_values is not None:
        diagnostics.append(
            Diagnostic(
                "MCSIM110",
                DiagnosticSeverity.WARNING,
                "MCMC restart initializes parameters from the last row only; "
                "iteration counts, proposal adaptation, and random state "
                "are not restored",
                analysis.arguments[1][0].span,
            )
        )
    for node in graph.nodes:
        declaration = node.declaration
        if declaration.family not in {"TruncLogNormal", "TruncLogNormal_v"}:
            continue
        if not allow_truncation_approximation:
            continue
        if len(declaration.arguments) != 4:
            raise _ImportError(
                "MCSIM002",
                f"{declaration.family} requires four arguments",
                declaration.span,
            )
        bounds = [
            parent.column if parent else _number(tokens)
            for parent, tokens in zip(
                node.parents[2:], declaration.arguments[2:], strict=True
            )
        ]
        diagnostics.append(
            Diagnostic(
                "MCSIM107",
                DiagnosticSeverity.WARNING,
                f"{node.site.column}: approximating {declaration.family} by "
                f"LogNormal; dropping lower={bounds[0]}, upper={bounds[1]} "
                "and the truncation normalizer changes support and density",
                declaration.span,
            )
        )
    branches = _group_branches(
        graph,
        frozenset(
            {
                *model.globals,
                *model.derived,
                *model.states,
                *model.inputs,
                *model.outputs,
                *model.initialize,
            }
        ),
        force_scalar=initial_values is not None,
    )
    if not branches:
        raise _ImportError("MCSIM003", "MCMC has no sampling branches")
    known_parameters = set(model.globals) - {
        *model.states,
        *model.outputs,
        *model.inputs,
    }
    for node in graph.nodes:
        if node.site.parameter not in known_parameters:
            raise _ImportError(
                "MCSIM003",
                "MCMC targets must be declared scalar model parameters",
                node.declaration.span,
            )
    if any(
        _has_final_forcing_transition(
            model,
            replace(
                leaf.simulation,
                assignments={
                    name: list(value)
                    for name, value in leaf.bindings.items()
                    if isinstance(value, tuple)
                },
            ),
        )
        for leaf in graph.leaves
    ):
        diagnostics.append(
            Diagnostic(
                "MCSIM104",
                DiagnosticSeverity.WARNING,
                "MCSim keeps the pre-transition forcing value at final "
                "simulation time; Kinedym evaluates the new value",
            )
        )
    reports: dict[str, set[float]] = {}
    for leaf in graph.leaves:
        for output, time in _report_points(leaf.simulation):
            reports.setdefault(output, set()).add(time)
        # Source scale sites are bound after choosing dense/scalar lowering.
        # Collect explicit prediction-scale report times without prematurely
        # resolving a fixed or shadowed sampled scale to a model parameter.
        for likelihood in leaf.likelihoods:
            if len(likelihood) != 4:
                continue
            scale = likelihood[3]
            mean = likelihood[2]
            if (
                len(scale) == 4
                and scale[0].text == "Prediction"
                and len(mean) == 4
                and mean[0].text == "Prediction"
            ):
                reports.setdefault(scale[2].text, set()).update(
                    time
                    for output, time in _report_points(leaf.simulation)
                    if output == mean[2].text
                )
    combined_reports = [
        (
            "Print",
            [
                [_synthetic_token(output)],
                *[[_synthetic_token(_format_number(time))] for time in sorted(times)],
            ],
        )
        for output, times in reports.items()
    ]
    outputs: list[str] = []
    runs: list[MCSimRun] = []
    files: list[GeneratedFile] = [*external_files, *restart_files]
    model_names: dict[tuple[object, ...], str] = {}
    base_name = _identifier(f"MCSim_{stem}")
    for branch in branches:
        if branch.scalar_nodes:
            branch_model, conditions, covariates, selector = _mcmc_scalar_conditions(
                model, branch
            )
            branch_model, branch = _mcmc_scalar_likelihoods(
                branch_model, branch, selector
            )
        else:
            branch_model, conditions, covariates = _mcmc_conditions(model, branch)
        observations = [_mcmc_observations(leaf) for leaf in branch.leaves]
        observation_specs: dict[str, _Observation] = {}
        for observation in observations:
            for name, spec in observation.items():
                if name in observation_specs and observation_specs[name] != spec:
                    raise _ImportError(
                        "MCSIM003",
                        "conflicting likelihoods for the same output "
                        "across Simulations",
                        branch.leaves[-1].simulation.span,
                    )
                observation_specs[name] = spec
        if branch.scalar_nodes:
            files.append(
                GeneratedFile(
                    f"{base_name}_Branch{branch.index}_mcsim_sites.json",
                    json.dumps(
                        {
                            branch.site_names[node.site]: {
                                "source": node.site.column,
                                "conditioned": float(_number(list(node.fixed)))
                                if node.fixed is not None
                                else None,
                                **(
                                    {"initial": initial_values[node.site]}
                                    if initial_values is not None
                                    else {}
                                ),
                            }
                            for node in branch.nodes
                        },
                        indent=2,
                    )
                    + "\n",
                )
            )
        branch_reports = list(combined_reports)
        for spec in observation_specs.values():
            if (
                spec.noise_prediction is not None
                and spec.noise_prediction not in reports
            ):
                branch_reports.append(
                    (
                        "Print",
                        [
                            [_synthetic_token(spec.noise_prediction)],
                            *[
                                [_synthetic_token(_format_number(time))]
                                for time in sorted(reports[spec.prediction])
                            ],
                        ],
                    )
                )
        first_observation = next(iter(observation_specs.values()))
        integrators = {
            tuple(
                t.text for t in (leaf.simulation.integrator or global_integrator or [])
            )
            for leaf in branch.leaves
        }
        if len(integrators) != 1:
            raise _ImportError(
                "MCSIM003",
                "Simulation leaves sharing parameters use different integrators",
            )
        integrator = branch.leaves[0].simulation.integrator or global_integrator
        key = (
            tuple(
                (name, tuple(token.text for token in expression))
                for name, expression in branch_model.globals.items()
            ),
            tuple(
                (
                    name,
                    tuple(
                        tuple(token.text for token in expression)
                        for expression in variants
                    ),
                )
                for name, variants in branch_model.input_variants.items()
            ),
            branch_model.simulation_end,
            tuple(
                (name, tuple(t.text for t in expr))
                for name, expr in sorted(conditions.items())
            ),
            next(iter(integrators)),
        )
        model_name = model_names.get(key)
        if model_name is None:
            model_name = (
                base_name
                if not model_names
                else f"{base_name}_Model{len(model_names) + 1}"
            )
            model_names[key] = model_name
            run, warning = _run_config(model_name, integrator)
            if warning is not None:
                diagnostics.append(warning)
            representative = replace(
                branch.leaves[0].simulation,
                assignments=conditions,
                reports=branch_reports,
            )
            outputs.append(
                _emit_model(
                    branch_model,
                    representative,
                    model_name,
                    time_unit,
                    run,
                    scenario_name=f"{model_name}_Trajectory",
                    random_exclusions=frozenset(
                        node.site.parameter for node in graph.nodes
                    )
                    | frozenset(covariates),
                    allow_random=False,
                )
            )
            runs.append(run)
        else:
            run = next(item for item in runs if item.model == model_name)
        branch_name = (
            f"{base_name}_Branch{branch.index}" if len(branches) > 1 else base_name
        )
        rows, columns = _mcmc_data(branch, observation_specs, time_unit, covariates)
        lines = [
            f"estimation {branch_name}_Hierarchical for {model_name} {{",
            "  data {",
        ]
        for data_file, outputs_in_file in _mcmc_data_sources(
            branch, branch_name, rows, time_unit
        ):
            files.append(data_file)
            lines.extend(
                [
                    f'    source "{data_file.path}" {{',
                    f'      time = "time_{time_unit}" [{time_unit}]',
                    *(
                        f'      observe {output} = "{output}" [unitless]'
                        for output in outputs_in_file
                    ),
                    *(
                        f'      id {factor} = "{factor}"'
                        for factor in branch.factors.values()
                    ),
                    "    }",
                ]
            )
        lines.append("  }")
        if columns:
            lines.extend(
                [
                    "  covariates {",
                    *(f'    {name} = "{column}"' for name, column in columns.items()),
                    "  }",
                ]
            )
        lines.extend(
            _mcmc_parameter_blocks(
                branch, allow_truncation_approximation, initial_values
            )
        )
        lines.extend(
            [
                "  likelihood {",
                f"    error = {first_observation.error_expression}",
                *(
                    [f"    noise = {first_observation.noise}"]
                    if first_observation.noise is not None
                    and "sampled(" not in first_observation.noise
                    and first_observation.noise_prediction is None
                    else []
                ),
            ]
        )
        for output, spec in observation_specs.items():
            lines.extend(
                [
                    f"    output {output} {{",
                    f"      error = {spec.error_expression}",
                    *(
                        [f"      noise = {spec.noise}"]
                        if spec.noise is not None
                        else []
                    ),
                    "    }",
                ]
            )
        lines.extend(
            [
                "  }",
                f"  integration = {_integration_expression(run)}",
                "  sampler = random_walk(",
                f"    chains = 1, draws = {analysis.iterations},",
                f"    tune = {max(100, analysis.iterations // 2)}, "
                f"seed = {analysis.seed}"
                + (
                    ", initialize_from_map = false"
                    if initial_values is not None
                    else ""
                ),
                "  )",
                "}",
            ]
        )
        outputs.append("\n".join(lines))
    diagnostics.append(
        Diagnostic(
            "MCSIM103",
            DiagnosticSeverity.WARNING,
            "MCMC uses resolved MCSim 6.2.0 sampling sites; adaptation, thinning, "
            "and random streams differ",
        )
    )
    return "\n\n".join(outputs) + "\n", runs, files, diagnostics


def _emit_mcmc_predictions(
    model: _Model,
    nodes: tuple[_Node, ...],
    leaves: tuple[_Leaf, ...],
    values: dict[_Site, float],
    global_integrator: list[_Token] | None,
    stem: str,
    time_unit: str,
    diagnostics: list[Diagnostic],
    files: list[GeneratedFile],
) -> tuple[str, list[MCSimRun], list[GeneratedFile], list[Diagnostic]]:
    """Run each leaf at the last restart vector, without constructing a fit."""
    _validate_prediction_restart_bounds(nodes, values)
    outputs: list[str] = []
    runs: list[MCSimRun] = []
    observations: list[dict[str, str]] = []
    simulations: list[dict[str, object]] = []
    for index, leaf in enumerate(leaves, 1):
        name = _identifier(f"MCSim_{stem}_Prediction{index}")
        assignments = {
            parameter: [_synthetic_token(repr(values[binding]))]
            if isinstance(binding, _Site)
            else list(binding)
            for parameter, binding in leaf.bindings.items()
        }
        simulation = replace(leaf.simulation, assignments=assignments)
        run, warning = _run_config(name, simulation.integrator or global_integrator)
        if warning is not None:
            diagnostics.append(warning)
        if _has_final_forcing_transition(model, simulation):
            diagnostics.append(
                Diagnostic(
                    "MCSIM104",
                    DiagnosticSeverity.WARNING,
                    "MCSim keeps the pre-transition forcing value at final "
                    "simulation time; Kinedym evaluates the new value",
                    simulation.span,
                )
            )
        outputs.append(
            _emit_model(
                model,
                simulation,
                name,
                time_unit,
                run,
                scenario_name=name,
                scenario_metrics=_metric_lines(simulation, time_unit),
            )
        )
        runs.append(run)
        points = _report_points(simulation)
        counts: dict[str, int] = {}
        for output, _ in points:
            counts[output] = counts.get(output, 0) + 1
        for output, observed_values in simulation.data.items():
            if output in counts and len(observed_values) != counts[output]:
                raise _ImportError(
                    "MCSIM002",
                    "mode 1 Data must match the output's report times",
                    simulation.span,
                )
        positions: dict[str, int] = {}
        for output, time in points:
            position = positions.get(output, 0)
            positions[output] = position + 1
            data = simulation.data.get(output)
            observations.append(
                {
                    "model": name,
                    "level": "_".join(map(str, leaf.path)),
                    "simulation": str(index),
                    "output": output,
                    f"time_{time_unit}": _format_number(time),
                    "data": _number(data[position]) if data is not None else "",
                }
            )
        simulations.append(
            {
                "model": name,
                "path": list(leaf.path),
                "bindings": {
                    parameter: binding.column
                    if isinstance(binding, _Site)
                    else _expression(list(binding), model.derivatives)
                    for parameter, binding in leaf.bindings.items()
                },
                # Keep unprinted Data (such as Binomial counts/trials) as well.
                "data": {
                    output: [float(_number(value)) for value in data]
                    for output, data in simulation.data.items()
                },
            }
        )
    base = _identifier(stem)
    files.extend(
        [
            GeneratedFile(f"{base}_prediction_observations.csv", _csv(observations)),
            GeneratedFile(
                f"{base}_mcsim_predictions.json",
                json.dumps(
                    {
                        "mode": 1,
                        "sites": {
                            node.site.column: values[node.site] for node in nodes
                        },
                        "simulations": simulations,
                    },
                    indent=2,
                    allow_nan=False,
                )
                + "\n",
            ),
        ]
    )
    diagnostics.append(
        Diagnostic(
            "MCSIM112",
            DiagnosticSeverity.WARNING,
            "MCMC mode 1 emits forward scenarios at the last restart values; "
            "no sampling or likelihood evaluation is performed. "
            "Translated solver settings are included in each scenario",
        )
    )
    return "\n\n".join(outputs) + "\n", runs, files, diagnostics


def _validate_prediction_restart_bounds(
    nodes: tuple[_Node, ...], values: dict[_Site, float]
) -> None:
    """Mirror 6.2.0 SetMCVars bounds, without evaluating prior densities."""
    maximum = sys.float_info.max
    for node in nodes:
        declaration = node.declaration
        arguments = [
            values[parent] if parent is not None else float(_number(argument))
            for parent, argument in zip(
                node.parents, declaration.arguments, strict=True
            )
        ]
        # Validate family/arity using the existing forward distribution mapping.
        _montecarlo_distribution(declaration, {})
        family = declaration.family
        lower, upper = 0.0, maximum
        if family in {"Uniform", "LogUniform"}:
            lower, upper = arguments
        elif family.startswith("Trunc"):
            lower, upper = arguments[-2:]
        elif family == "Beta":
            lower, upper = arguments[2:] if len(arguments) == 4 else [0.0, 1.0]
        elif family in {"Normal", "Normal_v", "Normal_cv", "Cauchy"}:
            lower, upper = -maximum * 0.5, maximum * 0.5
        elif family == "Piecewise":
            lower, upper = arguments[0], arguments[3]
        elif family in {"StudentT", "GenLogNormal", "BinomialBeta"}:
            # Native SetMCVars treats dParm[2] as a lower bound even for
            # families that store a scale/shape in that slot.
            lower = arguments[2]
        elif family == "Binomial" and node.parents[1] is None:
            upper = arguments[1]
        if not lower <= values[node.site] <= upper:
            raise _ImportError(
                "MCSIM003",
                f"restart value for {node.site.column} is outside "
                f"MCSim bounds [{lower}, {upper}]",
                declaration.span,
            )


def _argument_string(tokens: list[_Token]) -> str:
    if len(tokens) != 1 or not tokens[0].text.startswith('"'):
        raise _ImportError("MCSIM002", "expected an MCMC filename string")
    return tokens[0].text[1:-1]


def _csv(rows: list[dict[str, str]]) -> str:
    if not rows:
        return ""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _lower_random_outputs(
    model: _Model,
    simulation: _Simulation,
    exclusions: frozenset[str],
    allow_random: bool,
) -> _Model:
    """Fold fixed zero spread and retain report-time random draws and self lags."""
    definitions = {**model.globals, **simulation.assignments}
    for name, expression in model.initialize.items():
        definitions[name] = _initialize_expression(
            name, expression, definitions.get(name, [_synthetic_token("0")])
        )

    def constant(
        expression: list[_Token], visiting: frozenset[str] = frozenset()
    ) -> float | None:
        def value(node: ast.AST) -> float | None:
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.Name):
                name = node.id
                if name in exclusions or name in visiting or name not in definitions:
                    return None
                return constant(definitions[name], visiting | {name})
            if isinstance(node, ast.UnaryOp):
                operand = value(node.operand)
                if operand is not None:
                    if isinstance(node.op, ast.USub):
                        return -operand
                    if isinstance(node.op, ast.UAdd):
                        return operand
            if isinstance(node, ast.BinOp):
                left, right = value(node.left), value(node.right)
                if isinstance(node.op, ast.Mult) and (
                    (
                        left == 0
                        and (right is not None or isinstance(node.right, ast.Name))
                    )
                    or (
                        right == 0
                        and (left is not None or isinstance(node.left, ast.Name))
                    )
                ):
                    return 0.0
                if left is not None and right is not None:
                    if isinstance(node.op, ast.Add):
                        return left + right
                    if isinstance(node.op, ast.Sub):
                        return left - right
                    if isinstance(node.op, ast.Mult):
                        return left * right
                    if isinstance(node.op, ast.Div) and right != 0:
                        return left / right
            return None

        try:
            return value(
                ast.parse(
                    " ".join(token.text for token in expression), mode="eval"
                ).body
            )
        except (SyntaxError, OverflowError):
            return None

    def lower(tokens: list[_Token], target: str | None) -> list[_Token]:
        result: list[_Token] = []
        index = 0
        while index < len(tokens):
            token = tokens[index]
            if (
                not token.text.endswith("Random")
                or index + 1 >= len(tokens)
                or tokens[index + 1].text != "("
            ):
                result.append(token)
                index += 1
                continue
            end, depth = index + 1, 0
            while end < len(tokens):
                if tokens[end].text == "(":
                    depth += 1
                elif tokens[end].text == ")":
                    depth -= 1
                    if depth == 0:
                        break
                end += 1
            call = tokens[index : end + 1]
            if token.text not in {"NormalRandom", "UniformRandom"}:
                raise _ImportError(
                    "MCSIM003", f"unsupported random function {token.text}", token.span
                )
            arguments = _call_arguments(call)
            if len(arguments) != 2:
                raise _ImportError(
                    "MCSIM002", f"{token.text} requires two arguments", token.span
                )
            left, right = (constant(argument) for argument in arguments)
            if token.text == "NormalRandom" and right == 0:
                replacement = lower(arguments[0], target)
            elif token.text == "UniformRandom" and left is not None and left == right:
                replacement = [_synthetic_token(_format_number(left))]
            else:
                if target is None:
                    raise _ImportError(
                        "MCSIM003",
                        "random model functions are supported only in CalcOutputs",
                        token.span,
                    )
                if not allow_random:
                    raise _ImportError(
                        "MCSIM003",
                        "active random outputs cannot be used in MCMC; "
                        "use a Likelihood or fix the random spread to zero",
                        token.span,
                    )
                lowered = [lower(argument, target) for argument in arguments]
                for argument in lowered:
                    for pos in range(len(argument) - 1, -1, -1):
                        if argument[pos].text == target:
                            argument[pos : pos + 1] = [
                                _synthetic_token(part)
                                for part in ("previous_output", "(", target, ")")
                            ]
                name = (
                    "normal_random"
                    if token.text == "NormalRandom"
                    else "uniform_random"
                )
                replacement = [
                    _synthetic_token(name),
                    _synthetic_token("("),
                    *lowered[0],
                    _synthetic_token(","),
                ]
                if token.text == "NormalRandom":
                    replacement += [
                        _synthetic_token("abs"),
                        _synthetic_token("("),
                        *lowered[1],
                        _synthetic_token(")"),
                    ]
                else:
                    replacement += lowered[1]
                replacement.append(_synthetic_token(")"))
            result.extend([_synthetic_token("("), *replacement, _synthetic_token(")")])
            index = end + 1
        return result

    # Fixed calls outside CalcOutputs are safe only when they fold away.
    globals_ = {name: lower(tokens, None) for name, tokens in model.globals.items()}
    initialize = {
        name: lower(tokens, None) for name, tokens in model.initialize.items()
    }
    derivatives = {
        name: lower(tokens, None) for name, tokens in model.derivatives.items()
    }
    dynamic = {
        name: lower(tokens, None) for name, tokens in model.dynamics_derived.items()
    }
    outputs = {name: lower(tokens, name) for name, tokens in model.calc_outputs.items()}
    return replace(
        model,
        globals=globals_,
        initialize=initialize,
        derivatives=derivatives,
        dynamics_derived=dynamic,
        calc_outputs=outputs,
        derived={**dynamic, **outputs},
    )


def _emit_model(
    model: _Model,
    simulation: _Simulation,
    model_name: str,
    time_unit: str,
    run: MCSimRun,
    *,
    scenario_name: str,
    scenario_metrics: Sequence[str] = (),
    random_exclusions: frozenset[str] = frozenset(),
    allow_random: bool = True,
) -> str:
    model = _freeze_global_defaults(
        model, set(simulation.assignments) | set(model.initialize)
    )
    model = _lower_random_outputs(model, simulation, random_exclusions, allow_random)
    _validate_start_time(model, simulation)
    _validate_simulation_assignments(model, simulation)
    resets = _state_resets(model, simulation)
    numeric_time = time_unit if resets or model.arrays.components else None
    excluded = {*model.states, *model.inputs, *model.outputs}
    parameters = list(
        dict.fromkeys(
            [
                *(name for name in model.globals if name not in excluded),
                *(name for name in model.initialize if name not in excluded),
            ]
        )
    )
    suggested_method = run.method or run.integrator
    lines = [
        f"# Translated from MCSim; suggested SciPy method: {suggested_method}",
        f"model {model_name} {{",
        f"  time_unit = [{time_unit}]",
        # MCSim models carry no units, so dimensional checking is off.
        "  units = none",
    ]
    for name in parameters:
        base_expression = simulation.assignments.get(
            name, model.globals.get(name, [_synthetic_token("0")])
        )
        expression = _initialize_expression(
            name, model.initialize.get(name), base_expression
        )
        value = _expression(expression, model.derivatives, numeric_time=numeric_time)
        lines.append(f"  param {name} = {value}")
    derived = dict(model.derived)
    for name in model.inputs:
        input_expression = simulation.assignments.get(name, model.globals.get(name))
        if input_expression is None:
            input_expression = [_synthetic_token("0")]
        if input_expression and input_expression[0].text == "Events":
            # In 6.2.0 IFN_EVENTS resets the state but leaves dVal at zero,
            # including at a reset time (verified against a live MCSim oracle).
            input_expression = [_synthetic_token("0")]
        derived[name] = input_expression

    for name, expression in derived.items():
        if name in model.input_variants:
            variants = model.input_variants[name]
            values = [
                "0"
                if variant and variant[0].text == "Events"
                else _expression(
                    list(variant),
                    model.derivatives,
                    time_unit,
                    numeric_time=numeric_time,
                )
                for variant in variants
            ]
            value = (
                "select("
                + ", ".join(
                    [
                        *(
                            f"{model.input_selector} == {index} -> {item}"
                            for index, item in enumerate(values[:-1])
                        ),
                        f"otherwise -> {values[-1]}",
                    ]
                )
                + ")"
            )
        else:
            value = _expression(
                expression, model.derivatives, time_unit, numeric_time=numeric_time
            )
        lines.append(f"  let {name} = {value}")

    for state in model.states:
        base_initial = simulation.assignments.get(
            state, model.globals.get(state, [_synthetic_token("0")])
        )
        initial = _initialize_expression(
            state, model.initialize.get(state), base_initial
        )
        initial_value = _expression(
            initial, model.derivatives, numeric_time=numeric_time
        )
        lines.append(f"  state {state} [unitless] = {initial_value}")
    for state in model.states:
        derivative = _expression(
            model.derivatives[state], model.derivatives, numeric_time=numeric_time
        )
        if numeric_time is not None:
            # MCSim states and rates are numeric, without physical units.
            # Convert the numeric derivative to the chosen clock unit.
            derivative = f"({derivative}) / 1 [{time_unit}]"
        lines.append(f"  d({state})/dt = {derivative}")
    if resets:
        horizon = max(time for _, time in _report_points(simulation))
        end = _time_value(model.simulation_end or _format_number(horizon), time_unit)
        after_end = _time_value(
            _format_number(horizon + max(1.0, abs(horizon) * 1e-9)), time_unit
        )
        actions = {
            EventOperation.ADD: "add",
            EventOperation.MULTIPLY: "multiply",
            EventOperation.REPLACE: "set",
        }
        for index, reset in enumerate(resets):
            time = _time_value(_expression(reset.time, model.derivatives), time_unit)
            # MCSim applies resets at zero but stops before updating inputs at
            # the final report time. Move terminal/later resets out of the run;
            # retain the condition when event times are parameter dependent.
            time = (
                f"select(({time}) == 0 [{time_unit}] -> {time}, "
                f"({time}) < {end} -> {time}, otherwise -> {after_end})"
            )
            if reset.selector is not None:
                selector, group = reset.selector
                time = (
                    f"select({selector} == {group} -> {time}, otherwise -> {after_end})"
                )
            value = _expression(reset.value, model.derivatives)
            if index:
                lines.append("")
            lines.extend(
                [
                    f"  event {reset.name} {{",
                    f"    at = {time}",
                    f"    {actions[reset.operation]} {reset.target} = {value}",
                    "  }",
                ]
            )
    reports = _print_schedules(simulation)
    if not reports:
        raise _ImportError("MCSIM002", "simulation declares no Print or PrintStep")
    lines.extend(
        _trajectory_source(scenario_name, reports, time_unit, run, scenario_metrics)
    )
    return "\n".join(lines)


def _state_resets(model: _Model, simulation: _Simulation) -> list[_StateReset]:
    resets: list[_StateReset] = []
    assignments = {**model.globals, **simulation.assignments}
    for name, expression in assignments.items():
        if expression and expression[0].text == "Events" and name not in model.inputs:
            raise _ImportError(
                "MCSIM003",
                "Events must be assigned to a declared Input",
                expression[0].span,
            )
    # MCSim updates reset inputs in declaration order, not assignment order.
    for input_index, name in enumerate(model.inputs):
        if name in model.input_variants:
            assert model.input_selector is not None
            for group, expression_tokens in enumerate(model.input_variants[name]):
                variant_model = replace(model, input_variants={})
                variant_simulation = replace(
                    simulation,
                    assignments={
                        **simulation.assignments,
                        **{
                            input_name: [_synthetic_token("0")]
                            for input_name in model.inputs
                        },
                        name: list(expression_tokens),
                    },
                )
                for reset in _state_resets(variant_model, variant_simulation):
                    resets.append(
                        replace(
                            reset,
                            name=f"mcsim_reset_{input_index}_group{group}_{reset.name}",
                            selector=(model.input_selector, group),
                        )
                    )
            continue
        expression = assignments.get(name, [])
        if not expression or expression[0].text != "Events":
            continue
        arguments = _call_arguments(expression)
        if len(arguments) < 2:
            raise _ImportError(
                "MCSIM002",
                "Events needs a state, count, times, operations, and values",
                expression[0].span,
            )
        target = _argument_name(arguments[0])
        if target not in model.states:
            raise _ImportError(
                "MCSIM003",
                f"Events target {target!r} is not a declared State",
                arguments[0][0].span,
            )
        count_tokens = arguments[1]
        if len(count_tokens) != 1 or not count_tokens[0].text.isdecimal():
            raise _ImportError(
                "MCSIM003",
                "Events count must be a positive integer literal",
                expression[0].span,
            )
        count = int(count_tokens[0].text)
        if count <= 0 or len(arguments) != 2 + 3 * count or not all(arguments):
            raise _ImportError(
                "MCSIM002",
                "Events count does not match its times, operations, and values",
                expression[0].span,
            )
        forbidden = {*model.states, *model.inputs, *model.derived, "t"}
        previous_time: float | None = None
        for index in range(count):
            time = arguments[2 + index]
            value = arguments[2 + 2 * count + index]
            numeric_tokens = time
            if len(time) == 1 and time[0].text in assignments:
                parameter = time[0].text
                numeric_tokens = _initialize_expression(
                    parameter, model.initialize.get(parameter), assignments[parameter]
                )
            try:
                numeric_time = float(_number(numeric_tokens))
            except _ImportError:
                previous_time = None
            else:
                if numeric_time < 0 or (
                    previous_time is not None and numeric_time <= previous_time
                ):
                    raise _ImportError(
                        "MCSIM002",
                        "Events times must be nonnegative and strictly increasing",
                        time[0].span,
                    )
                previous_time = numeric_time
            if any(token.text in forbidden for token in [*time, *value]):
                raise _ImportError(
                    "MCSIM003",
                    "Events times and values must depend only on parameters",
                    expression[0].span,
                )
            try:
                operation = EventOperation(_argument_name(arguments[2 + count + index]))
            except ValueError as error:
                raise _ImportError(
                    "MCSIM003",
                    "Events operation must be Add, Multiply, or Replace",
                    expression[0].span,
                ) from error
            resets.append(
                _StateReset(
                    f"mcsim_reset_{input_index}_{index}",
                    target,
                    time,
                    operation,
                    value,
                )
            )
    return resets


def _validate_simulation_assignments(model: _Model, simulation: _Simulation) -> None:
    known = {*model.globals, *model.states, *model.inputs}
    for name, expression in simulation.assignments.items():
        if name in model.outputs:
            raise _ImportError("MCSIM003", f"Simulation cannot assign output {name!r}")
        if name not in known:
            raise _ImportError(
                "MCSIM003", f"Simulation assignment references unknown name {name!r}"
            )
        if (
            expression
            and expression[0].text
            in {"PerDose", "PerExp", "PerTransit", "NDoses", "Spikes", "Events"}
            and name not in model.inputs
        ):
            raise _ImportError(
                "MCSIM003", "MCSim forcing shortcuts may assign declared Inputs only"
            )


def _initialize_expression(
    name: str,
    initialize: list[_Token] | None,
    base: list[_Token],
) -> list[_Token]:
    if initialize is None:
        return base
    result: list[_Token] = []
    for token in initialize:
        if token.text == name:
            result.extend([_synthetic_token("("), *base, _synthetic_token(")")])
        else:
            result.append(token)
    return result


def _expression(
    tokens: list[_Token],
    derivatives: dict[str, list[_Token]],
    time_unit: str | None = None,
    *,
    numeric_time: str | None = None,
) -> str:
    if not tokens:
        return "0"
    if tokens[0].text in {"NDoses", "Spikes", "PerDose", "PerExp", "PerTransit"}:
        return _input_expression(tokens, derivatives, time_unit or "h")
    return _scalar_expression(tokens, derivatives, numeric_time=numeric_time)


def _scalar_expression(
    tokens: list[_Token],
    derivatives: dict[str, list[_Token]],
    *,
    numeric_time: str | None = None,
) -> str:
    depth = 0
    question_index: int | None = None
    comma_indexes: list[int] = []
    for index, token in enumerate(tokens):
        if token.text == "(":
            depth += 1
        elif token.text == ")":
            depth -= 1
        elif depth == 0 and token.text == ",":
            comma_indexes.append(index)
        elif depth == 0 and token.text == "?" and question_index is None:
            question_index = index
    if comma_indexes:
        boundaries = [-1, *comma_indexes, len(tokens)]
        return ", ".join(
            _scalar_expression(
                tokens[left + 1 : right], derivatives, numeric_time=numeric_time
            )
            for left, right in pairwise(boundaries)
        )
    if question_index is not None:
        nested = 0
        depth = 0
        colon_index: int | None = None
        for index in range(question_index + 1, len(tokens)):
            token = tokens[index]
            if token.text == "(":
                depth += 1
            elif token.text == ")":
                depth -= 1
            elif depth == 0 and token.text == "?":
                nested += 1
            elif depth == 0 and token.text == ":":
                if nested == 0:
                    colon_index = index
                    break
                nested -= 1
        if colon_index is None:
            raise _ImportError(
                "MCSIM002",
                "ternary expression is missing ':'",
                tokens[question_index].span,
            )
        condition_tokens = tokens[:question_index]
        if (
            not condition_tokens
            or colon_index == question_index + 1
            or colon_index == len(tokens) - 1
        ):
            raise _ImportError(
                "MCSIM002",
                "ternary expression has an empty branch",
                tokens[question_index].span,
            )
        condition = _scalar_expression(
            condition_tokens, derivatives, numeric_time=numeric_time
        )
        if not any(
            token.text in {"<", ">", "<=", ">=", "==", "!=", "<>"}
            for token in condition_tokens
        ):
            condition = f"({condition}) != 0"
        true_value = _scalar_expression(
            tokens[question_index + 1 : colon_index],
            derivatives,
            numeric_time=numeric_time,
        )
        false_value = _scalar_expression(
            tokens[colon_index + 1 :], derivatives, numeric_time=numeric_time
        )
        return f"select({condition} -> {true_value}, otherwise -> {false_value})"
    converted: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if (
            token.text.endswith("Random")
            and index + 1 < len(tokens)
            and tokens[index + 1].text == "("
        ):
            raise _ImportError(
                "MCSIM003",
                "random-generating model functions are not supported",
                token.span,
            )
        if token.text == "[":
            raise _ImportError(
                "MCSIM003", "array expressions are not supported", token.span
            )
        if (
            token.text == "dt"
            and index + 3 < len(tokens)
            and tokens[index + 1].text == "("
            and tokens[index + 3].text == ")"
        ):
            state = tokens[index + 2].text
            if state not in derivatives:
                raise _ImportError(
                    "MCSIM002", f"unknown derivative reference dt({state})"
                )
            derivative = _expression(
                derivatives[state], derivatives, numeric_time=numeric_time
            )
            converted.append(f"({derivative})")
            index += 4
            continue
        power_call = (
            token.text == "pow"
            and index + 1 < len(tokens)
            and tokens[index + 1].text == "("
        )
        if token.text == "(" or power_call:
            opening = index + 1 if power_call else index
            depth = 1
            end = opening + 1
            while end < len(tokens) and depth:
                if tokens[end].text == "(":
                    depth += 1
                elif tokens[end].text == ")":
                    depth -= 1
                end += 1
            if depth:
                raise _ImportError("MCSIM002", "unclosed parenthesis", token.span)
            inner = tokens[opening + 1 : end - 1]
            if power_call:
                arguments = _split_arguments(inner)
                if len(arguments) != 2 or not all(arguments) or inner[-1].text == ",":
                    raise _ImportError(
                        "MCSIM002", "pow expects exactly two arguments", token.span
                    )
                base = _scalar_expression(
                    arguments[0], derivatives, numeric_time=numeric_time
                )
                exponent = _scalar_expression(
                    arguments[1], derivatives, numeric_time=numeric_time
                )
                # Both operands and the result need grouping: function-call
                # precedence must survive unary signs and nested powers.
                converted.append(f"(({base}) ^ ({exponent}))")
            else:
                value = _scalar_expression(
                    inner, derivatives, numeric_time=numeric_time
                )
                converted.append(f"({value})")
            index = end
            continue
        if token.text == "t" and numeric_time is not None:
            converted.append(f"(t / 1 [{numeric_time}])")
        elif re.fullmatch(r"\d+\.(?:[eE][+-]?\d+)?", token.text):
            # C accepts `5.` and `5.e2`; the DSL requires a fractional digit.
            converted.append(token.text.replace(".", ".0", 1))
        else:
            converted.append(
                _FUNCTION_NAMES.get(
                    token.text, "!=" if token.text == "<>" else token.text
                )
            )
        index += 1
    return " ".join(converted)


def _input_expression(
    tokens: list[_Token], derivatives: dict[str, list[_Token]], time_unit: str
) -> str:
    name = tokens[0].text
    arguments = _call_arguments(tokens)
    if name in {"PerDose", "PerExp", "PerTransit"}:
        expected = 4 if name in {"PerDose", "PerExp"} else 5
        if len(arguments) != expected:
            raise _ImportError("MCSIM002", f"{name} expects {expected} arguments")
        values = [_expression(argument, derivatives) for argument in arguments]
        period_value = _optional_float(values[1])
        if period_value is not None and period_value <= 0:
            raise _ImportError("MCSIM003", f"{name} period must be positive")
        if name == "PerDose":
            exposure_value = _optional_float(values[3])
            if exposure_value is not None and exposure_value < 0:
                raise _ImportError("MCSIM003", "PerDose exposure must be nonnegative")
            if (
                period_value is not None
                and exposure_value is not None
                and exposure_value > period_value
            ):
                values[3] = values[1]
        elif name in {"PerExp", "PerTransit"}:
            rate_value = _optional_float(values[3])
            if rate_value is not None and rate_value <= 0:
                raise _ImportError("MCSIM003", f"{name} rate must be positive")
        if name == "PerTransit":
            count_value = _optional_float(values[4])
            if count_value is not None and count_value <= 0:
                raise _ImportError("MCSIM003", "PerTransit count must be positive")
        values[1] = _time_value(values[1], time_unit)
        values[2] = _time_value(values[2], time_unit)
        if name == "PerDose":
            values[3] = _time_value(values[3], time_unit)
        elif name == "PerExp":
            values[3] = _inverse_time_value(values[3], time_unit)
        else:
            values[3] = _inverse_time_value(values[3], time_unit)
            try:
                float(values[4])
            except ValueError:
                pass
            else:
                values[4] = f"{values[4]} [unitless]"
        magnitude, period, start = values[:3]
        if name == "PerDose":
            shape = f"pulse({magnitude}, duration = {values[3]})"
        elif name == "PerExp":
            shape = f"exponential({magnitude}, rate = {values[3]}, duration = {period})"
        else:
            shape = (
                f"transit({magnitude}, rate = {values[3]}, "
                f"compartments = {values[4]}, duration = {period})"
            )
        return f"repeat({shape}, every = {period}, start = {start})"
    if not arguments or len(arguments[0]) != 1:
        raise _ImportError("MCSIM002", f"invalid {name} schedule")
    try:
        count = int(arguments[0][0].text)
    except ValueError as error:
        raise _ImportError(
            "MCSIM003", f"{name} count must be an integer literal"
        ) from error
    if count < 1 or count > 10:
        raise _ImportError("MCSIM003", f"{name} supports 1 to 10 entries")
    if len(arguments) != 1 + 2 * count:
        raise _ImportError("MCSIM002", f"{name} count does not match its schedule")
    magnitudes = arguments[1 : 1 + count]
    times = arguments[1 + count :]
    events = []
    previous_magnitude: str | None = None
    for time_tokens, magnitude_tokens in zip(times, magnitudes, strict=True):
        time_value = _expression(time_tokens, derivatives)
        magnitude_value = _expression(magnitude_tokens, derivatives)
        at = _time_value(time_value, time_unit)
        if name == "Spikes":
            events.append(f"impulse({magnitude_value}, time = {at})")
        else:
            change = (
                magnitude_value
                if previous_magnitude is None
                else f"({magnitude_value}) - ({previous_magnitude})"
            )
            events.append(f"step({change}, start = {at})")
            previous_magnitude = magnitude_value
    return f"sequence({', '.join(events)})"


def _optional_float(expression: str) -> float | None:
    try:
        return float(expression)
    except ValueError:
        return None


def _time_value(expression: str, time_unit: str) -> str:
    try:
        float(expression)
    except ValueError:
        return f"({expression}) * 1 [{time_unit}]"
    return f"{expression} [{time_unit}]"


def _inverse_time_value(expression: str, time_unit: str) -> str:
    try:
        float(expression)
    except ValueError:
        return f"({expression}) / 1 [{time_unit}]"
    return f"{expression} [1/{time_unit}]"


@dataclass(frozen=True, slots=True)
class _PrintSchedule:
    times: tuple[str, ...] = ()
    regular: tuple[str, str] | None = None

    def scenario_syntax(self, unit: str) -> str:
        if self.regular is None:
            return f"[{unit}]({', '.join(self.times)})"
        every, end = self.regular
        return f"every {every} [{unit}] until {end} [{unit}]"

    def sample_times(self) -> Iterable[float]:
        if self.regular is None:
            return map(float, self.times)
        interval, end = map(float, self.regular)
        ratio = end / interval
        count = math.floor(ratio + 1e-12 * max(1.0, abs(ratio)))
        return (index * interval for index in range(count + 1))


def _print_schedules(simulation: _Simulation) -> list[tuple[list[str], _PrintSchedule]]:
    reports: list[tuple[list[str], _PrintSchedule]] = []
    for kind, arguments in simulation.reports:
        if kind == "PrintStep":
            if len(arguments) < 4:
                raise _ImportError(
                    "MCSIM002", "PrintStep requires outputs, start, end, step"
                )
            names = [_argument_name(value) for value in arguments[:-3]]
            start, end, step = (float(_number(value)) for value in arguments[-3:])
            if step <= 0 or end < start:
                raise _ImportError(
                    "MCSIM002", "PrintStep requires positive step and end >= start"
                )
            intervals = (end - start) / step
            if start == 0 and math.isclose(intervals, round(intervals)):
                schedule = _PrintSchedule(
                    regular=(_format_number(step), _format_number(end))
                )
            else:
                times = _expanded_times(start, end, step)
                schedule = _PrintSchedule(times=tuple(map(_format_number, times)))
        else:
            first_time = next(
                (index for index, value in enumerate(arguments) if _is_number(value)),
                None,
            )
            if first_time is None or first_time == 0:
                raise _ImportError(
                    "MCSIM003", "Print output/time separation is ambiguous"
                )
            names = [_argument_name(value) for value in arguments[:first_time]]
            schedule = _PrintSchedule(
                times=tuple(_number(value) for value in arguments[first_time:])
            )
        reports.append((names, schedule))
    return reports


def _trajectory_source(
    scenario_name: str,
    reports: list[tuple[list[str], _PrintSchedule]],
    unit: str,
    run: MCSimRun,
    metrics: Sequence[str],
) -> list[str]:
    by_output: dict[str, dict[_PrintSchedule, None]] = {}
    for names, schedule in reports:
        for name in names:
            by_output.setdefault(name, {})[schedule] = None
    resolved: dict[str, _PrintSchedule] = {}
    for name, schedules in by_output.items():
        if len(schedules) == 1:
            resolved[name] = next(iter(schedules))
        else:
            times = sorted({time for grid in schedules for time in grid.sample_times()})
            resolved[name] = _PrintSchedule(times=tuple(map(repr, times)))
    lines = [*(f"  output {name}" for name in resolved), "}", ""]
    lines.append(f"scenario {scenario_name} for {run.model} {{")
    shared = next(iter(resolved.values()))
    if all(schedule == shared for schedule in resolved.values()):
        lines.extend(
            [
                f"  times = {shared.scenario_syntax(unit)}",
                f"  report {', '.join(resolved)}",
            ]
        )
    else:
        lines.extend(
            f"  report {name} {{ times = {schedule.scenario_syntax(unit)} }}"
            for name, schedule in resolved.items()
        )
    lines.extend(_scenario_integration(run))
    if metrics:
        lines.extend(["  metrics {", *(f"    {metric}" for metric in metrics), "  }"])
    lines.append("}")
    return lines


def _scenario_integration(run: MCSimRun) -> list[str]:
    options = [
        f"method = {run.method or 'LSODA'}",
        *(
            f"{option} = {value!r}"
            for option, value in (
                ("rtol", run.rtol),
                ("atol", run.atol),
                ("fixed_step", run.fixed_step),
            )
            if value is not None
        ),
    ]
    return [
        "  integration = scipy(",
        *(f"    {option}," for option in options[:-1]),
        f"    {options[-1]}",
        "  )",
    ]


def _run_config(
    model_name: str, statement: list[_Token] | None
) -> tuple[MCSimRun, Diagnostic | None]:
    if statement is None:
        return MCSimRun(
            model_name, "Lsodes", method="LSODA", rtol=1e-5, atol=1e-7
        ), None
    arguments = _call_arguments(statement)
    if not arguments:
        raise _ImportError("MCSIM002", "Integrate requires an algorithm")
    algorithm = _argument_name(arguments[0])
    if algorithm.lower() == "euler":
        if len(arguments) != 2:
            raise _ImportError("MCSIM002", "Integrate(Euler, step) expects 2 arguments")
        step = float(_number(arguments[1]))
        return MCSimRun(model_name, algorithm, fixed_step=step), None
    if algorithm.lower() == "lsodes":
        if len(arguments) < 3:
            raise _ImportError("MCSIM002", "Integrate(Lsodes, ...) needs tolerances")
        user_jacobian = len(arguments) > 3 and int(float(_number(arguments[3]))) == 2
        rtol = float(_number(arguments[1])) if len(arguments) > 1 else None
        atol = float(_number(arguments[2])) if len(arguments) > 2 else None
        return MCSimRun(model_name, algorithm, "LSODA", rtol, atol), Diagnostic(
            "MCSIM102",
            DiagnosticSeverity.WARNING,
            "MCSim LSODES is approximated by SciPy LSODA; algorithms are not identical"
            + (
                "; the requested user Jacobian is replaced by numerical differentiation"
                if user_jacobian
                else ""
            ),
        )
    if algorithm.lower() == "cvodes":
        if len(arguments) < 3:
            raise _ImportError("MCSIM002", "Integrate(Cvodes, ...) needs tolerances")
        rtol = float(_number(arguments[1]))
        atol = float(_number(arguments[2]))
        return MCSimRun(model_name, algorithm, "BDF", rtol, atol), Diagnostic(
            "MCSIM102",
            DiagnosticSeverity.WARNING,
            "MCSim's stiff integrator is approximated by SciPy BDF; "
            "algorithms are not identical",
        )
    raise _ImportError("MCSIM003", f"unsupported MCSim integrator {algorithm!r}")


def _integration_expression(run: MCSimRun) -> str:
    if run.fixed_step is not None:
        return f"scipy(fixed_step = {_format_number(run.fixed_step)})"
    options = [f"method = {run.method or 'LSODA'}"]
    if run.rtol is not None:
        options.append(f"rtol = {_format_number(run.rtol)}")
    if run.atol is not None:
        options.append(f"atol = {_format_number(run.atol)}")
    return f"scipy({', '.join(options)})"


def _validate_start_time(model: _Model, simulation: _Simulation) -> None:
    if simulation.start_time is None:
        return
    expression = simulation.start_time
    if len(expression) == 1 and expression[0].text in simulation.assignments:
        expression = simulation.assignments[expression[0].text]
    elif len(expression) == 1 and expression[0].text in model.globals:
        expression = model.globals[expression[0].text]
    if not _is_number(expression) or float(_number(expression)) != 0:
        raise _ImportError("MCSIM003", "only StartTime(0) is supported")


def _argument_name(tokens: list[_Token]) -> str:
    if len(tokens) != 1 or not re.fullmatch(r"[A-Za-z_]\w*", tokens[0].text):
        span = tokens[0].span if tokens else None
        raise _ImportError("MCSIM003", "expected a scalar identifier", span)
    return tokens[0].text


def _is_number(tokens: list[_Token]) -> bool:
    try:
        _number(tokens)
    except (ValueError, _ImportError):
        return False
    return True


def _number(tokens: list[_Token]) -> str:
    text = "".join(token.text for token in tokens)
    try:
        value = float(text)
    except ValueError as error:
        raise _ImportError(
            "MCSIM002", f"expected a numeric value, got {text!r}"
        ) from error
    if not math.isfinite(value):
        raise _ImportError("MCSIM002", f"numeric value must be finite, got {text!r}")
    return text


def _expanded_times(start: float, end: float, step: float) -> list[float]:
    if step <= 0 or end < start:
        raise _ImportError(
            "MCSIM002", "PrintStep requires positive step and end >= start"
        )
    values: list[float] = []
    current = start
    while current < end:
        values.append(current)
        current += min(step, end - current)
    values.append(end)
    return values


def _format_number(value: float) -> str:
    return f"{value:.15g}"


def _identifier(value: str) -> str:
    normalized = re.sub(r"\W+", "_", value).strip("_")
    if not normalized or normalized[0].isdigit():
        normalized = f"Model_{normalized}"
    return normalized


def _synthetic_token(text: str) -> _Token:
    return _Token(
        text,
        _source_span("<generated>", 0, 1, 1, len(text)),
    )


def _validate_dsl(dsl: str, diagnostics: list[Diagnostic]) -> None:
    source = SourceFile("<mcsim-translation>", dsl)
    lexed = lex(source)
    if lexed.value is None:
        diagnostics.extend(lexed.diagnostics)
        return
    parsed = parse_tokens(lexed.value)
    if parsed.value is None:
        diagnostics.extend(parsed.diagnostics)
        return
    resolution_diagnostics: list[Diagnostic] = []
    resolved = resolve_document(
        parsed.value, Path.cwd(), diagnostics=resolution_diagnostics
    )
    diagnostics.extend(resolution_diagnostics)
    if any(
        item.severity is DiagnosticSeverity.ERROR for item in resolution_diagnostics
    ):
        return
    checked = check_document(resolved)
    built = build_program_ir(resolved) if checked.ok else None
    generated_diagnostics = [
        *parsed.diagnostics,
        *lexed.diagnostics,
        *resolution_diagnostics,
        *(checked.diagnostics if checked is not None else ()),
        *(built.diagnostics if built is not None else ()),
    ]
    errors = [
        item
        for item in generated_diagnostics
        if item.severity is DiagnosticSeverity.ERROR
    ]
    if errors:
        diagnostics.append(
            Diagnostic(
                "MCSIM005",
                DiagnosticSeverity.ERROR,
                "translated DSL did not pass Kinedym validation: "
                + "; ".join(item.message for item in errors[:3]),
            )
        )
