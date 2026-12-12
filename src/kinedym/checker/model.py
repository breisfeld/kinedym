"""Semantic model checker.

Diagnostic codes emitted here are `CHECKNNN`. Most codes map one-to-one to a
single error condition, but two are intentionally shared across contexts
because they denote a single error *class* rather than a single call site:

* ``CHECK004`` — duplicate declaration of a name. Raised for any tier
  (parameter / derived value / flow / state / function) so a name collision
  reads the same regardless of where the clash occurs.
* ``CHECK005`` — reference to an undeclared name. Raised for unresolved names
  in expression right-hand sides, explicit derivative targets/dependencies,
  events references, and sensitivity parameters.

The grouping is deliberate: both codes describe one semantic category applied
uniformly, and the human-readable message already states the specific context.
Splitting them would fragment a coherent category without adding signal a
caller can act on differently.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from math import isfinite

from kinedym.checker.dependencies import expression_dependencies, topological_sort
from kinedym.checker.units import (
    DimensionChecker,
    DimensionStatus,
    required_units,
    unit_text_from_expression,
)
from kinedym.diagnostics import (
    Diagnostic,
    DiagnosticSeverity,
    FixApplicability,
    RelatedLocation,
    SuggestedFix,
)
from kinedym.distributions import (
    FORWARD_DISTRIBUTIONS,
    distribution_argument_unit,
    lognormal_keyword_error,
)
from kinedym.dsl_syntax import (
    ANALYSIS_TASK_KEYWORDS,
    BLOCK_CHILD_KEYWORDS,
    MODEL_BLOCK_KEYWORDS,
    MODEL_SECTION_REPLACEMENTS,
    MODEL_SETTINGS,
    MORRIS_CONFIRMATION_KEYWORDS,
    RESERVED_DECLARATION_KEYWORDS,
    STATEMENT_KEYWORDS,
    TOP_LEVEL_BLOCK_KEYWORDS,
)
from kinedym.expression_substitution import resolve_readout_names
from kinedym.forcing import FORCING_NAMES
from kinedym.ir import (
    BinaryOperator,
    BinaryOpIR,
    ErrorModelKind,
    EstimationIntegrationIR,
    ExportFormat,
    ExpressionIR,
    FunctionCallIR,
    NameIR,
    NumberIR,
    OutputScheduleIR,
    ParameterIR,
    PlotKind,
    SensitivityMethod,
    UnaryOperator,
    UnaryOpIR,
)
from kinedym.lexer import Token, TokenKind
from kinedym.math_builtins import MATH_BUILTIN_NAMES, MATH_BUILTINS, conversion_target
from kinedym.morris_confirmation_syntax import read_morris_confirmation
from kinedym.parser import BlockNode, DocumentNode, StatementNode
from kinedym.parser.analysis_declarations import (
    SensitivityDesignSyntax,
    lower_estimation_declarations,
    read_sensitivity_design,
)
from kinedym.parser.data_mapping import (
    DataSourceDeclaration,
    parse_data_source,
    parse_parameter_source,
)
from kinedym.parser.error_model import parse_error_declaration
from kinedym.parser.event import parse_event_operation
from kinedym.parser.event_dose_import import parse_event_dose_import
from kinedym.parser.execution import (
    SCENARIO_STEP_OPTIONS,
    is_integration_declaration,
    parse_call_statement,
    read_scenario_integration,
)
from kinedym.parser.expressions import (
    exact_seed_literal,
    parse_expression,
    parse_forward_seed,
)
from kinedym.parser.forward_numerics import (
    is_metric_grid_declaration,
    read_forward_numerics,
    read_metric_grid,
)
from kinedym.parser.hierarchy import HierarchyDeclaration, read_hierarchy
from kinedym.parser.input_schedule import parse_input_schedule
from kinedym.parser.likelihood import likelihood_statements
from kinedym.parser.model_declarations import lower_model_declarations
from kinedym.parser.noise import parse_noise_declaration
from kinedym.parser.output_schedule import parse_metric_times
from kinedym.parser.prior import parse_prior_declaration
from kinedym.parser.scenario_reports import (
    has_model_output_schedule,
    has_scenario_reports,
    is_scenario_report,
    metric_times_statement,
    parse_model_output_schedule,
    parse_scenario_reports,
)
from kinedym.parser.statement_patterns import (
    LEADING_ARITHMETIC_OPERATORS,
    assigned_names,
    assignment_declared_unit,
    assignment_equals_index,
    assignment_rhs_tokens,
    compartment_volume_statement,
    first_unit_text,
    first_unit_token,
    header_model_name,
    is_derivative_replacement,
    metric_declared_unit,
    metric_expression_tokens,
    metric_function_tokens,
    parse_compartment_volume,
    parse_derivative_statement,
    parse_init_statement,
    parse_named_assignment,
    root_reset_target,
    sensitivity_interval_tokens,
)
from kinedym.pk_metrics import (
    METRIC_FUNCTION_NAMES,
    METRIC_FUNCTIONS,
    metric_result_unit,
)
from kinedym.prior_expressions import PriorExpressionContext
from kinedym.results import CheckResult
from kinedym.sensitivity_group_syntax import read_sensitivity_groups
from kinedym.sensitivity_options import (
    MorrisDesignSettings,
    SensitivityUncertaintySettings,
)
from kinedym.sobol_replication_syntax import read_sobol_replication
from kinedym.source import SourceSpan
from kinedym.task_options import is_integer_at_least
from kinedym.units import (
    Unit,
    UnitError,
    UnitSystem,
    default_unit_system,
    display_unit_text,
)


def _sensitivity_interval_bounds(
    tokens: tuple[Token, ...],
) -> tuple[ExpressionIR, ExpressionIR] | None:
    """Parse the canonical sensitivity interval form `[lower, upper]`."""
    bounds = sensitivity_interval_tokens(tokens)
    if bounds is None:
        return None
    lower = parse_expression(bounds[0]).value
    upper = parse_expression(bounds[1]).value
    if lower is None or upper is None:
        return None
    return lower, upper


def _uniform_interval_text(
    tokens: tuple[Token, ...],
) -> tuple[str, SourceSpan] | None:
    """Rewrite `uniform(lower, upper)` as `[lower, upper]` when exact.

    Only bounds that are a name or a signed number with an optional unit are
    rewritten, since the checker has tokens rather than source text.
    """
    tokens = tuple(token for token in tokens if token.kind is not TokenKind.NEWLINE)
    if (
        len(tokens) < 4
        or tokens[0].text != "uniform"
        or tokens[1].kind is not TokenKind.LPAREN
        or tokens[-1].kind is not TokenKind.RPAREN
    ):
        return None
    inner = tokens[2:-1]
    commas = [i for i, token in enumerate(inner) if token.kind is TokenKind.COMMA]
    if len(commas) != 1:
        return None
    bounds: list[str] = []
    for bound in (inner[: commas[0]], inner[commas[0] + 1 :]):
        kinds = tuple(token.kind for token in bound)
        if kinds == (TokenKind.IDENT,):
            bounds.append(bound[0].text)
            continue
        sign = "-" if kinds[:1] == (TokenKind.MINUS,) else ""
        rest = bound[len(sign) :]
        if not rest or rest[0].kind is not TokenKind.NUMBER or len(rest) > 2:
            return None
        if len(rest) == 2 and rest[1].kind is not TokenKind.UNIT:
            return None
        bounds.append(sign + " ".join(token.text for token in rest))
    span = SourceSpan(
        tokens[0].span.filename, tokens[0].span.start, tokens[-1].span.end
    )
    return f"[{bounds[0]}, {bounds[1]}]", span


def _function_parameter_names(header: tuple[Token, ...]) -> tuple[str, ...]:
    """Extract parameter names from a function block header.

    ``function f(a, b)`` → ``('a', 'b')``.
    """
    texts = [token.text for token in header if token.text.strip()]
    if len(texts) < 4 or texts[2] != "(" or texts[-1] != ")":
        return ()
    return tuple(text for text in texts[3:-1] if text != ",")


_CONTEXTUAL_RESERVED_NAMES = frozenset(
    {"and", "or", "not", "otherwise", "every", "until", "at"}
)


@dataclass(slots=True)
class _ModelSymbols:
    compartments: dict[str, BlockNode] = field(default_factory=dict)
    parameters: dict[str, StatementNode] = field(default_factory=dict)
    derived: dict[str, StatementNode] = field(default_factory=dict)
    events: dict[str, BlockNode] = field(default_factory=dict)
    state_units: dict[str, Unit] = field(default_factory=dict)
    state_unit_spans: dict[str, SourceSpan] = field(default_factory=dict)
    value_units: dict[str, Unit] = field(default_factory=dict)
    # Keyed by "<compartment>.volume".
    volume_units: dict[str, Unit] = field(default_factory=dict)
    # Derived value names that resolve to a boolean (a comparison or an
    # and/or/not), so a `select` condition (or an and/or/not operand) can
    # reference the alias by name without being re-inferred as a plain number.
    boolean_values: set[str] = field(default_factory=set)
    missing_state_units: set[str] = field(default_factory=set)
    has_root_events: bool = False
    report_aliases: dict[str, ExpressionIR] = field(default_factory=dict)
    time_unit: Unit | None = None
    #: False when the model declares `units = none`: dimensions are not
    #: checked and declarations need no units.
    checks_units: bool = True

    @property
    def event_targets(self) -> set[str]:
        return set(self.compartments) | set(self.state_units)


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
# Reported separately by CHECK016 with a reason specific to each name.
_RESERVED_STATEMENT_NAMES = frozenset(
    {"time", "t", "every", "until", "at", "and", "or", "not", "otherwise"}
)
# Functions callable in model expressions. Distribution, sampler, metric, and
# plot names are valid only in their own task contexts, so `beta` or `clearance`
# remain usable as model names.
EXPRESSION_FUNCTION_NAMES = (
    MATH_BUILTIN_NAMES
    | FORCING_NAMES
    | frozenset({"select", "piecewise", "convert", "min", "max"})
)


def declared_name_problem(name: str) -> tuple[str, str] | None:
    """Return a diagnostic code and reason when a declared name breaks the rules.

    Names are case-sensitive ASCII identifiers: a letter or underscore followed by
    letters, digits, or underscores. They must not reuse a DSL keyword or the name
    of a function callable in model expressions.
    """
    if not _IDENTIFIER.match(name):
        if not name.isascii():
            return "CHECK116", "must use only ASCII letters, digits, and underscores"
        return (
            "CHECK116",
            "must start with a letter or underscore and contain only letters, "
            "digits, and underscores",
        )
    if name in RESERVED_DECLARATION_KEYWORDS:
        return "CHECK016", "is a DSL keyword; choose another name"
    if name in EXPRESSION_FUNCTION_NAMES:
        return "CHECK016", "is a built-in function name; choose another name"
    return None


def check_document(document: DocumentNode) -> CheckResult[DocumentNode]:
    checker = _ModelChecker()
    document = lower_model_declarations(
        document, checker.diagnostics, checker.invalid_names
    )
    document = lower_estimation_declarations(document, checker.diagnostics)
    checker.check(document)
    return CheckResult(
        value=document,
        diagnostics=_without_cascades(checker.diagnostics, checker.invalid_names),
    )


_CASCADE_NAME = re.compile(
    r"unknown name '(?P<unknown>[^']+)'|target '(?P<target>[^']+)' has no initial state"
)
_UNUSED_CODES = frozenset({"CHECK023", "CHECK024"})


def _without_cascades(
    diagnostics: list[Diagnostic], invalid_names: set[str]
) -> tuple[Diagnostic, ...]:
    """Report each mistake once.

    A name whose declaration already failed is not also reported as unknown,
    and unused-name warnings wait until the source has no errors, since an
    error often hides the use (a typo makes the intended name look unused).
    """
    kept: list[Diagnostic] = []
    for item in diagnostics:
        if item.code == "CHECK005":
            match = _CASCADE_NAME.search(item.message)
            if match is not None and (match["unknown"] or match["target"]) in (
                invalid_names
            ):
                continue
        kept.append(item)
    # Keep the diagnostic that knows what was allowed at the call site.
    generic_codes = {
        "CHECK030": "CHECK021",
        "CHECK032": "CHECK021",
        "CHECK040": "CHECK021",
        "UNIT004": "CHECK052",
    }
    redundant = {
        (generic_codes[item.code], item.span)
        for item in kept
        if item.code in generic_codes
    }
    kept = [item for item in kept if (item.code, item.span) not in redundant]
    if any(item.severity is DiagnosticSeverity.ERROR for item in kept):
        kept = [item for item in kept if item.code not in _UNUSED_CODES]
    return tuple(kept)


def model_observable_names(document: DocumentNode) -> dict[str, frozenset[str]]:
    """Index the names accepted by observation mappings for each model."""
    checker = _ModelChecker()
    lowered = lower_model_declarations(document, checker.diagnostics)
    result: dict[str, frozenset[str]] = {}
    for model in lowered.body:
        if isinstance(model, BlockNode) and model.kind == "model" and model.name:
            symbols = _ModelSymbols()
            checker._collect_model_symbols(model, symbols)
            result[model.name] = checker._observable_names(symbols)
    return result


def infer_model_dimension_environment(
    model: BlockNode, unit_system: UnitSystem
) -> dict[str, Unit]:
    """Compute the same per-name unit environment (parameter/derived/state/
    compartment units) the checker uses to validate a model's expressions.

    This is reused by the compiler to resolve `convert(x, [unit])` scale
    factors: rather than re-deriving unit inference independently (which
    would drift out of sync with the checker, see the checker/compiler
    duplication noted in the 2026-09-02 review), it runs the exact same
    symbol-collection and dimension-inference steps `_check_model` performs
    and returns the resulting environment.
    """
    symbols = _ModelSymbols()
    checker = _ModelChecker(unit_system)
    checker._collect_model_symbols(model, symbols)
    checker._infer_derived_units(symbols)
    return _dimension_symbols(symbols, unit_system)


class _ModelChecker:
    def __init__(self, unit_system: UnitSystem | None = None) -> None:
        self.diagnostics: list[Diagnostic] = []
        #: Names whose declaration failed or sits in an unrecognized block; the
        #: primary error is already reported, so later uses are not "unknown".
        self.invalid_names: set[str] = set()
        self.unit_system = (
            unit_system if unit_system is not None else default_unit_system()
        )

    def check(self, document: DocumentNode) -> None:
        for item in document.body:
            if (
                isinstance(item, BlockNode)
                and item.kind not in TOP_LEVEL_BLOCK_KEYWORDS
            ):
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK091",
                        severity=DiagnosticSeverity.ERROR,
                        message=f"unknown top-level block '{item.header_text}'",
                        span=item.span,
                        suggested_fixes=_target_suggestion(
                            item.kind, TOP_LEVEL_BLOCK_KEYWORDS
                        ),
                    )
                )
            elif isinstance(item, BlockNode) and item.kind != item.kind.lower():
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK094",
                        severity=DiagnosticSeverity.WARNING,
                        message=(
                            f"block name '{item.kind}' should be lowercase; "
                            f"use '{item.kind.lower()}'"
                        ),
                        span=item.span,
                        suggested_fixes=(
                            SuggestedFix(
                                message=(
                                    f"use lowercase block name '{item.kind.lower()}'"
                                ),
                                replacement=item.kind.lower(),
                                span=item.span,
                            ),
                        ),
                    )
                )

        # Sensitivity tasks reference model parameters and
        # parameters/derived values/states (`metrics`) from outside the
        # model itself; collected up front so a parameter used only by a
        # sensitivity task isn't flagged as unused below.
        sensitivity_used_names: dict[str, set[str]] = {}
        scenario_used_names: dict[str, set[str]] = {}
        montecarlo_used_names: dict[str, set[str]] = {}
        ensemble_used_names: dict[str, set[str]] = {}
        estimation_used_names: dict[str, set[str]] = {}
        for item in document.body:
            if isinstance(item, BlockNode) and item.kind == "sensitivity":
                target_model = header_model_name(item)
                if target_model is not None:
                    sensitivity_used_names.setdefault(target_model, set()).update(
                        _sensitivity_referenced_names(item)
                    )
            if isinstance(item, BlockNode) and item.kind == "montecarlo":
                target_model = header_model_name(item)
                if target_model is not None:
                    montecarlo_used_names.setdefault(target_model, set()).update(
                        _montecarlo_referenced_names(item)
                    )
            if isinstance(item, BlockNode) and item.kind == "ensemble":
                target_model = header_model_name(item)
                if target_model is not None:
                    ensemble_used_names.setdefault(target_model, set()).update(
                        _montecarlo_referenced_names(item)
                    )
        self._check_document_functions(document)
        self._check_document_names(document)

        model_symbols: dict[str, _ModelSymbols] = {}
        checked_models: list[tuple[BlockNode, _ModelSymbols]] = []
        top_level_names: dict[tuple[str, str], BlockNode] = {}
        for item in document.body:
            if (
                isinstance(item, BlockNode)
                and (item.kind == "model" or item.kind in ANALYSIS_TASK_KEYWORDS)
                and item.name is not None
            ):
                key = (item.kind, item.name)
                if key in top_level_names:
                    self._duplicate_name(item.name, item.kind, item)
                else:
                    top_level_names[key] = item
            if isinstance(item, BlockNode) and item.kind == "model":
                symbols = _ModelSymbols()
                self._collect_model_symbols(item, symbols)
                if item.name is not None and item.name not in model_symbols:
                    model_symbols[item.name] = symbols
                self._check_model(item, symbols)
                checked_models.append((item, symbols))
        for item in document.body:
            if (
                isinstance(item, BlockNode)
                and item.kind in ANALYSIS_TASK_KEYWORDS - {"scenario"}
                and header_model_name(item) is not None
            ):
                self._check_task_child_blocks(item)
            if (
                isinstance(item, BlockNode)
                and item.kind in {"scenario", "sensitivity", "montecarlo", "ensemble"}
                and (item.kind != "scenario" or not has_scenario_reports(item))
                and (target := header_model_name(item)) is not None
                and (task_symbols := model_symbols.get(target)) is not None
            ):
                references = self._check_metric_times(item, task_symbols)
                if item.kind != "scenario":
                    self._check_forward_numerics(item, task_symbols)
                scenario_used_names.setdefault(target, set()).update(references)
            if isinstance(item, BlockNode) and item.kind in {
                "montecarlo",
                "scenario",
                "ensemble",
                "estimation",
            }:
                read_morris_confirmation(item, self.diagnostics)
            if isinstance(item, BlockNode) and item.kind in {"montecarlo", "ensemble"}:
                seed = _find_property_statement(item, "seed")
                if seed is not None:
                    self._check_forward_seed(seed)
            if isinstance(item, BlockNode) and item.kind == "sensitivity":
                self._check_sensitivity_task(item, model_symbols)
            if isinstance(item, BlockNode) and item.kind == "montecarlo":
                self._check_montecarlo_task(item, model_symbols)
            if isinstance(item, BlockNode) and item.kind == "scenario":
                self._check_scenario_task(item, model_symbols, scenario_used_names)
            if isinstance(item, BlockNode) and item.kind == "ensemble":
                self._check_ensemble_task(item, model_symbols)
            if isinstance(item, BlockNode) and item.kind == "estimation":
                self._check_estimation_task(item, model_symbols, estimation_used_names)

        for model, symbols in checked_models:
            name = model.name or ""
            task_references = (
                sensitivity_used_names.get(name, set())
                | scenario_used_names.get(name, set())
                | montecarlo_used_names.get(name, set())
                | ensemble_used_names.get(name, set())
                | estimation_used_names.get(name, set())
            )
            self._check_unused_declarations(model, symbols, task_references)

    # -- Function declaration and call validation ---------------------------

    _BUILTIN_FUNCTIONS = (
        frozenset(
            {
                "convert",
                "max",
                "min",
                "select",
                "spikes",
                "piecewise",
                "nuts",
                "hmc",
                "random_hmc",
                "random_walk",
                "demetropolisz",
                "import",
                "normal",
                "lognormal",
                "proportional",
                "combined",
                "binomial",
                "bernoulli",
                "poisson",
                "time_series",
                "facet_time_series",
                "monte_carlo_interval",
                "scipy",
                "cvodes",
                "lsoda",
            }
        )
        | MATH_BUILTIN_NAMES
        | FORCING_NAMES
        | FORWARD_DISTRIBUTIONS.keys()
    )

    def _check_document_functions(self, document: DocumentNode) -> None:
        """Validate function declarations and calls across the entire document.

        This catches:
        - Duplicate function declarations (CHECK004)
        - Calls to unknown functions (CHECK021)
        - Invalid builtin argument counts/types (CHECK052)
        - Recursive function call cycles (CHECK019)
        - Wrong argument count/type for user-declared functions (CHECK020)
        """
        # Collect function declarations: name -> (parameter_count, span)
        functions: dict[str, tuple[int, SourceSpan | None]] = {}
        for item in document.body:
            if isinstance(item, BlockNode) and item.kind == "function":
                name = item.name
                if name is None:
                    continue
                parameters = _function_parameter_names(item.header)
                self._check_duplicate_function_parameters(parameters, item)
                self._check_reserved_function_parameters(parameters, item)
                if name in functions:
                    self.diagnostics.append(
                        Diagnostic(
                            code="CHECK004",
                            severity=DiagnosticSeverity.ERROR,
                            message=f"duplicate function declaration '{name}'",
                            span=item.span,
                        )
                    )
                    continue
                functions[name] = (len(parameters), item.span)
            elif (
                isinstance(item, StatementNode)
                and item.tokens
                and item.tokens[0].text == "function"
            ):
                # Top-level function declaration: function name(params) = expr
                tokens = item.tokens
                # Extract function name (second token)
                if len(tokens) < 4 or tokens[1].kind is not TokenKind.IDENT:
                    continue
                name = tokens[1].text
                # Extract parameter names from (param1, param2, ...)
                paren_start = 2
                if paren_start >= len(tokens) or tokens[paren_start].text != "(":
                    continue
                params = []
                i = paren_start + 1
                while i < len(tokens) and tokens[i].text != ")":
                    if tokens[i].text.strip() and tokens[i].text != ",":
                        params.append(tokens[i].text)
                    i += 1
                self._check_duplicate_function_parameters(tuple(params), item)
                self._check_reserved_function_parameters(tuple(params), item)
                if name in functions:
                    self.diagnostics.append(
                        Diagnostic(
                            code="CHECK004",
                            severity=DiagnosticSeverity.ERROR,
                            message=f"duplicate function declaration '{name}'",
                            span=item.span,
                        )
                    )
                    continue
                functions[name] = (len(params), item.span)

        # Walk all expressions in the document and validate function calls.
        # Function declaration statements get special treatment: their body
        # expression is checked with the function name on the call stack so
        # that self-references are detected as recursive cycles.
        function_decl_names: set[str] = set(functions)
        for item in document.body:
            if isinstance(item, BlockNode):
                self._check_block_function_calls(item, functions)
            elif isinstance(item, StatementNode):
                if (
                    item.tokens
                    and item.tokens[0].text == "function"
                    and len(item.tokens) >= 2
                    and item.tokens[1].text in function_decl_names
                ):
                    # Parse the body expression (after '=') with the function
                    # name on the call stack so self-recursion is detected.
                    body_tokens: tuple[Token, ...] = ()
                    for i, token in enumerate(item.tokens):
                        if token.text == "=" and i > 0:
                            body_tokens = item.tokens[i + 1 :]
                            break
                    if body_tokens:
                        expr_result = parse_expression(body_tokens)
                        if expr_result.value is not None:
                            self._check_expression_function_calls(
                                expr_result.value,
                                functions,
                                {item.tokens[1].text},
                                item.span,
                            )
                else:
                    self._check_statement_function_calls(item, functions)

    def _check_duplicate_function_parameters(
        self,
        parameters: tuple[str, ...],
        node: BlockNode | StatementNode,
    ) -> None:
        seen: set[str] = set()
        for parameter in parameters:
            if parameter in seen:
                self._duplicate_name(parameter, "function parameter", node)
            seen.add(parameter)

    def _check_reserved_function_parameters(
        self,
        parameters: tuple[str, ...],
        node: BlockNode | StatementNode,
    ) -> None:
        for parameter in parameters:
            if parameter in _CONTEXTUAL_RESERVED_NAMES:
                self._problem(
                    "CHECK016",
                    f"function parameter '{parameter}' is reserved in expressions",
                    node.span,
                )
            else:
                self._check_name_rules("function parameter", parameter, node.span)

    def _check_name_rules(self, label: str, name: str, span: SourceSpan | None) -> None:
        problem = declared_name_problem(name)
        if problem is not None:
            code, reason = problem
            self._problem(code, f"{label} name {name!r} {reason}", span)

    def _check_document_names(self, document: DocumentNode) -> None:
        """Apply the declared-name rules to models, tasks, and functions."""
        labels = {
            "model": "model",
            "function": "function",
            "scenario": "scenario",
            "montecarlo": "Monte Carlo task",
            "ensemble": "ensemble task",
            "sensitivity": "sensitivity task",
            "estimation": "estimation task",
        }
        for item in document.body:
            if isinstance(item, BlockNode):
                label = labels.get(item.kind)
                if label is not None and item.name is not None:
                    self._check_name_rules(label, item.name, item.span)
            elif (
                item.tokens
                and item.tokens[0].text == "function"
                and len(item.tokens) > 1
                and item.tokens[1].kind is TokenKind.IDENT
            ):
                self._check_name_rules("function", item.tokens[1].text, item.span)

    def _check_block_function_calls(
        self,
        block: BlockNode,
        functions: dict[str, tuple[int, SourceSpan | None]],
    ) -> None:
        """Recursively check all function calls in a block and its sub-blocks."""
        if block.kind == "hierarchical":
            # Conditional scope functions have their own validated vocabulary.
            return
        for child in block.body:
            if block.kind == "scenario" and is_metric_grid_declaration(child):
                continue
            if (
                block.kind in {"sensitivity", "montecarlo", "ensemble"}
                and isinstance(child, StatementNode)
                and child.tokens
                and child.tokens[0].text in {"integration", "metric_grid"}
            ):
                # These calls use the forward task's literal settings schema.
                continue
            if (
                isinstance(child, StatementNode)
                and child.tokens
                and child.tokens[0].text == "integration"
            ):
                if block.kind == "estimation":
                    # The estimation schema validates its tolerance constructors.
                    continue
                if block.kind == "scenario":
                    call = parse_call_statement(child)
                    if call is not None:
                        for name, option in call.named_arguments.items():
                            if (
                                name == "atol"
                                and isinstance(option, FunctionCallIR)
                                and option.name in {"vector", "tolerances"}
                            ):
                                continue
                            self._check_expression_function_calls(
                                option, functions, set(), option.span or child.span
                            )
                    continue
            if isinstance(child, BlockNode):
                self._check_block_function_calls(child, functions)
            elif isinstance(child, StatementNode):
                if block.kind == "likelihood":
                    from kinedym.sampled_noise import sampled_noise

                    noise = parse_noise_declaration(child)
                    if noise is not None and noise.value is not None:
                        try:
                            linked = sampled_noise(noise.value)
                        except ValueError as error:
                            self._problem("CHECK051", str(error), child.span)
                            continue
                        if linked is not None:
                            continue
                self._check_statement_function_calls(child, functions)

    def _check_statement_function_calls(
        self,
        statement: StatementNode,
        functions: dict[str, tuple[int, SourceSpan | None]],
    ) -> None:
        """Parse the expression in a statement and validate any function calls."""
        # Skip statements that don't contain expressions (e.g., bare keywords)
        if not statement.tokens:
            return
        first_text = statement.tokens[0].text
        # Skip derivative statements: d(x)/dt = ...
        if (
            first_text == "d"
            and len(statement.tokens) > 1
            and statement.tokens[1].text == "("
        ):
            return
        # Statements like "return", "target = x", etc. have expressions;
        # skip pure structural tokens that can't contain function calls
        if first_text in {"return"} and len(statement.tokens) < 2:
            return
        # For assignment-like statements, skip past "name =" to get the expression
        tokens = statement.tokens
        # Try to find the expression portion — after '=' or ':' or the whole thing
        expression_tokens = tokens
        for i, token in enumerate(tokens):
            if token.text in ("=", ":") and i > 0:
                expression_tokens = tokens[i + 1 :]
                break
        if not expression_tokens:
            return
        expression_result = parse_expression(expression_tokens)
        if expression_result.value is None:
            return
        self._check_expression_function_calls(
            expression_result.value, functions, set(), statement.span
        )

    def _check_expression_function_calls(
        self,
        expression: ExpressionIR,
        functions: dict[str, tuple[int, SourceSpan | None]],
        call_stack: set[str],
        span: SourceSpan | None,
    ) -> None:
        """Recursively validate function calls in an expression."""
        if isinstance(expression, UnaryOpIR):
            self._check_expression_function_calls(
                expression.operand, functions, call_stack, span
            )
            return
        if isinstance(expression, BinaryOpIR):
            self._check_expression_function_calls(
                expression.left, functions, call_stack, span
            )
            self._check_expression_function_calls(
                expression.right, functions, call_stack, span
            )
            return
        if not isinstance(expression, FunctionCallIR):
            return
        # Validate arguments first (depth-first)
        for argument in expression.arguments:
            self._check_expression_function_calls(argument, functions, call_stack, span)
        for argument in expression.named_arguments.values():
            self._check_expression_function_calls(argument, functions, call_stack, span)
        name = expression.name
        if name in functions:
            # User-declared function: check for recursion and argument count
            param_count, _func_span = functions[name]
            if name in call_stack:
                cycle_path = " -> ".join((*sorted(call_stack), name))
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK019",
                        severity=DiagnosticSeverity.ERROR,
                        message=f"function call cycle detected: {cycle_path}",
                        span=expression.span,
                    )
                )
                return
            arg_count = len(expression.arguments) + len(expression.named_arguments)
            if arg_count != param_count:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK020",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"call to function '{name}' expects {param_count} "
                            f"argument(s), got {arg_count}"
                        ),
                        span=expression.span,
                    )
                )
            return
        if name not in self._BUILTIN_FUNCTIONS and name not in METRIC_FUNCTION_NAMES:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK021",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"call to unknown function '{name}'",
                    span=expression.span,
                )
            )
            return
        # Validate builtin argument counts
        self._check_builtin_call_arguments(expression)

    def _check_builtin_call_arguments(self, expression: FunctionCallIR) -> None:
        """Validate argument counts/types for builtin functions."""
        name = expression.name
        arg_count = len(expression.arguments)
        if name in {"max", "min"}:
            if arg_count < 1:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK052",
                        severity=DiagnosticSeverity.ERROR,
                        message=f"builtin '{name}' expects at least 1 argument",
                        span=expression.span,
                    )
                )
        elif name == "convert":
            if conversion_target(expression) is None:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK052",
                        severity=DiagnosticSeverity.ERROR,
                        message="expected `convert(value, [unit])`",
                        span=expression.span,
                    )
                )
        elif name in FORCING_NAMES:
            self._check_forcing_call_arguments(expression)
        elif name in MATH_BUILTINS:
            builtin = MATH_BUILTINS[name]
            if expression.named_arguments:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK052",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"builtin function '{name}' does not take named arguments"
                        ),
                        span=expression.span,
                    )
                )
            elif arg_count not in builtin.arities:
                expected = " or ".join(str(c) for c in builtin.arities)
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK052",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"builtin function '{name}' expects {expected} "
                            f"argument(s), got {arg_count}"
                        ),
                        span=expression.span,
                    )
                )

    def _check_forcing_call_arguments(self, expression: FunctionCallIR) -> None:
        """Validate argument patterns for forcing-construct calls."""
        name = expression.name
        positional = len(expression.arguments)
        named = set(expression.named_arguments)
        valid = False
        if name == "pulse":
            valid = (
                positional == 1
                and "duration" in named
                and named <= {"start", "duration"}
            )
        elif name == "step":
            valid = positional == 1 and named <= {"start"}
        elif name in {"marker", "impulse"}:
            valid = positional == 1 and named == {"time"}
        elif name == "exponential":
            valid = (
                positional == 1
                and "rate" in named
                and named <= {"start", "rate", "duration"}
            )
        elif name == "transit":
            valid = (
                positional == 1
                and {"rate", "compartments"} <= named
                and named <= {"start", "rate", "compartments", "duration"}
            )
        elif name == "sequence":
            valid = (
                positional > 0
                and not named
                and all(
                    isinstance(child, FunctionCallIR) and child.name in FORCING_NAMES
                    for child in expression.arguments
                )
            )
        elif name == "repeat":
            valid = (
                positional == 1
                and isinstance(expression.arguments[0], FunctionCallIR)
                and expression.arguments[0].name in FORCING_NAMES
                and "every" in named
                and named <= {"every", "start", "count"}
            )
        if not valid:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK052",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"invalid arguments for forcing construct '{name}'",
                    span=expression.span,
                )
            )

    def _check_model(self, model: BlockNode, symbols: _ModelSymbols) -> None:
        first_diagnostic = len(self.diagnostics)
        self._check_model_body(model, symbols)
        if not symbols.checks_units:
            # `units = none`: keep malformed-unit errors, drop dimension checks.
            self.diagnostics[first_diagnostic:] = [
                item
                for item in self.diagnostics[first_diagnostic:]
                if item.code not in _DIMENSION_CODES
            ]

    def _check_model_body(self, model: BlockNode, symbols: _ModelSymbols) -> None:
        self._check_cross_tier_duplicate_names(symbols)
        property_blocks = {
            "compartments",
            "events",
            "root_events",
            "discrete",
            "outputs",
        }
        for block in model.body:
            if not isinstance(block, BlockNode) or block.kind not in property_blocks:
                continue
            self._check_duplicate_properties(block)
            for child in block.body:
                if isinstance(child, BlockNode):
                    self._check_duplicate_properties(child)
        self._check_duplicate_child_blocks(
            model,
            {
                "parameters",
                "derived",
                "compartments",
                "events",
                "dynamics",
                "outputs",
                "discrete",
                "root_events",
                "generated dynamics",
            },
        )
        self._check_parameter_dependencies(symbols)
        self._check_derived_dependencies(symbols)
        self._infer_derived_units(symbols)
        self._check_assignment_units(symbols)
        self._check_initial_value_dimensions(model, symbols)
        self._check_complete_balances(model, symbols)
        self._check_events(symbols)
        self._check_discrete(model, symbols)
        self._check_root_events(model, symbols)
        self._check_explicit_derivative_references(model, symbols)
        self._check_explicit_derivative_dimensions(model, symbols)
        self._check_outputs(model, symbols)
        self._check_duplicate_states(model)
        self._check_state_compartment_references(model, symbols)
        self._check_compartment_dimensions(model, symbols)
        self._check_reserved_names(model, symbols)
        self._check_declared_name_rules(model, symbols)
        if symbols.checks_units:
            self._check_declaration_units(model, symbols)

    def _check_declaration_units(
        self, model: BlockNode, symbols: _ModelSymbols
    ) -> None:
        """Require a unit on literal-valued declarations (CHECK117).

        A bare number has no dimension, and every expression that uses it
        inherits that gap, so dimensional checking silently stops there.
        Expression-valued declarations infer their unit and need none.
        """
        literals: dict[str, tuple[str, tuple[Token, ...]]] = {}
        for keyword, declarations in (
            ("param", symbols.parameters),
            ("let", symbols.derived),
        ):
            for name, statement in declarations.items():
                rhs = tuple(
                    token
                    for token in assignment_rhs_tokens(statement)
                    if token.kind is not TokenKind.NEWLINE
                )
                if assignment_declared_unit(statement) is not None or not rhs:
                    continue
                if any(token.kind is TokenKind.UNIT for token in rhs):
                    continue
                expression = parse_expression(rhs).value
                if expression is None or _numeric_literal(expression) is None:
                    continue
                literals[name] = (keyword, rhs)
        if not literals:
            return
        needed = self._units_required_by_use(model, symbols)
        for name, (keyword, rhs) in literals.items():
            literal = "".join(token.text for token in rhs)
            span = SourceSpan(rhs[0].span.filename, rhs[0].span.start, rhs[-1].span.end)
            unit = needed.get(name)
            fixes: tuple[SuggestedFix, ...] = ()
            hint = f"write `{literal} [unitless]` if it is a pure number"
            if unit is not None:
                text = display_unit_text(unit)
                fixes = (
                    SuggestedFix(
                        f"Its use requires [{text}].",
                        f"{literal} [{text}]",
                        span,
                        FixApplicability.MACHINE_APPLICABLE,
                    ),
                )
                hint = f"its use requires `{literal} [{text}]`"
            self.diagnostics.append(
                Diagnostic(
                    "CHECK117",
                    DiagnosticSeverity.ERROR,
                    f"`{keyword} {name}` has no unit, so expressions that use it "
                    f"are not dimension-checked; {hint}",
                    span,
                    suggested_fixes=fixes,
                )
            )

    def _units_required_by_use(
        self, model: BlockNode, symbols: _ModelSymbols
    ) -> dict[str, Unit]:
        """Units that names of unknown dimension need, judged by how they are used.

        Balances fix the unit of their right-hand side (state per time) and
        event values the unit of their target. An expression-valued name that
        gets a required unit passes it on to its own definition.
        """
        unit_system = self.unit_system
        time_unit = symbols.time_unit or unit_system.parse("h")
        # (expression, the unit it must have) -- or the name it defines, whose
        # unit may only become known while solving.
        uses: list[tuple[ExpressionIR, Unit | NameIR]] = []
        for block in model.body:
            if not isinstance(block, BlockNode) or block.kind != "dynamics":
                continue
            for statement in block.body:
                if not isinstance(statement, StatementNode):
                    continue
                parsed = parse_derivative_statement(statement)
                state_unit = (
                    None if parsed is None else symbols.state_units.get(parsed[0])
                )
                if parsed is None or state_unit is None:
                    continue
                expression = parse_expression(parsed[2]).value
                if expression is not None:
                    uses.append((expression, unit_system.divide(state_unit, time_unit)))
        for event in symbols.events.values():
            props = _block_properties(event)
            target, value = props.get("target"), _event_property_tokens(event, "value")
            if target is None or value is None:
                continue
            target_unit = symbols.state_units.get(target) or symbols.state_units.get(
                f"{target}.amount"
            )
            expression = parse_expression(value).value
            if target_unit is not None and expression is not None:
                uses.append((expression, target_unit))
        definitions = {**symbols.parameters, **symbols.derived}
        for name, statement in definitions.items():
            definition = parse_expression(assignment_rhs_tokens(statement)).value
            if definition is not None:
                uses.append((definition, NameIR((name,))))
        known = _dimension_symbols(symbols, unit_system)
        needed: dict[str, Unit] = {}
        # Each solved name is assumed to carry its unit, which can make the
        # next use solvable (`-ke * x * F` once `F` is known). A name's
        # definition must have the unit the name was found to need.
        while True:
            checker = DimensionChecker(
                {**known, **needed}, unit_system, boolean_symbols=symbols.boolean_values
            )
            solved: dict[str, Unit] = {}
            for expression, expected in uses:
                if isinstance(expected, NameIR):
                    unit = needed.get(expected.parts[0])
                    if unit is None:
                        continue
                    expected = unit
                for name, unit in required_units(expression, expected, checker).items():
                    if name not in needed and name not in known:
                        solved.setdefault(name, unit)
            if not solved:
                return needed
            needed.update(solved)

    def _check_discrete(self, model: BlockNode, symbols: _ModelSymbols) -> None:
        blocks = [
            item
            for item in model.body
            if isinstance(item, BlockNode) and item.kind == "discrete"
        ]
        if len(blocks) > 1:
            self._problem(
                "CHECK087",
                "a model may declare only one discrete block",
                blocks[1].span,
            )
        if not blocks:
            return
        block = blocks[0]
        if symbols.events:
            self._problem(
                "CHECK087",
                "discrete models do not yet support events or timed state events",
                block.span,
            )
        every_statement = _find_property_statement(block, "every")
        if every_statement is None:
            self._problem(
                "CHECK087", "discrete block requires `every = <duration>`", block.span
            )
            return
        every = parse_expression(every_statement.tokens[2:]).value
        checker = DimensionChecker(
            _dimension_symbols(symbols, self.unit_system), self.unit_system
        )
        if every is not None:
            result = checker.infer(every)
            self.diagnostics.extend(result.diagnostics)
            self.diagnostics.extend(
                checker.require_compatible(
                    result.unit,
                    symbols.time_unit or self.unit_system.parse("h"),
                    span_message="discrete interval must have time dimension",
                    span_expression=every,
                )
            )
            value = _fold_constant(every, _constant_environment(symbols.parameters))
            if value is not None and (not isfinite(value) or value <= 0):
                self._problem(
                    "CHECK087",
                    "discrete interval must be finite and positive",
                    every_statement.span,
                )
        known = _known_expression_names(symbols, self.unit_system)
        seen: set[str] = set()
        updates = 0
        for item in block.body:
            if not isinstance(item, StatementNode):
                self._problem("CHECK087", "unexpected block inside discrete", item.span)
                continue
            tokens = tuple(token for token in item.tokens if token.text.strip())
            if tokens and tokens[0].text == "every":
                if item is not every_statement:
                    self._problem(
                        "CHECK087",
                        "declare the discrete interval once using `every = duration`",
                        item.span,
                    )
                continue
            if len(tokens) < 4 or tokens[0].text != "next" or tokens[2].text != "=":
                self._problem(
                    "CHECK087",
                    "discrete entries must use `next <state> = <expression>`",
                    item.span,
                )
                continue
            updates += 1
            target = tokens[1].text
            if target not in symbols.state_units:
                self._problem(
                    "CHECK005",
                    f"discrete target '{target}' is not a model state",
                    item.span,
                )
            if target in seen:
                self._problem(
                    "CHECK087", f"duplicate discrete target '{target}'", item.span
                )
            seen.add(target)
            expression = parse_expression(tokens[3:]).value
            if expression is None:
                continue
            self._check_expression_unknown_names(
                expression, known, "discrete update", item.span
            )
            result = checker.infer(expression)
            self.diagnostics.extend(result.diagnostics)
            target_unit = symbols.state_units.get(target)
            if target_unit is not None:
                self.diagnostics.extend(
                    checker.require_compatible(
                        result.unit,
                        target_unit,
                        span_message=(
                            f"discrete update for '{target}' has wrong dimension"
                        ),
                        span_expression=expression,
                    )
                )
        if updates == 0:
            self._problem("CHECK087", "discrete block requires an update", block.span)

    def _check_root_events(self, model: BlockNode, symbols: _ModelSymbols) -> None:
        containers = [
            item
            for item in model.body
            if isinstance(item, BlockNode) and item.kind == "root_events"
        ]
        if not containers:
            return
        symbols.has_root_events = True
        known = _known_expression_names(symbols, self.unit_system)
        checker = DimensionChecker(
            _dimension_symbols(symbols, self.unit_system), self.unit_system
        )
        for container in containers:
            for event in container.body:
                if not isinstance(event, BlockNode) or event.kind != "root":
                    self._problem(
                        "CHECK088",
                        "root_events may contain only root blocks",
                        event.span,
                    )
                    continue
                self._check_root_properties(
                    event, {"condition", "direction", "terminal"}
                )
                properties = _block_properties(event)
                if properties.get("terminal", "false") not in {"true", "false"}:
                    terminal = _find_property_statement(event, "terminal")
                    self._problem(
                        "CHECK088",
                        "root terminal must be true or false",
                        event.span if terminal is None else terminal.span,
                    )
                condition_statement = _find_property_statement(event, "condition")
                if condition_statement is None:
                    self._problem(
                        "CHECK088", "root event requires a condition", event.span
                    )
                    continue
                condition = parse_expression(condition_statement.tokens[2:]).value
                if condition is not None:
                    self._check_expression_unknown_names(
                        condition, known, "root condition", condition_statement.span
                    )
                    inferred = checker.infer(condition)
                    self.diagnostics.extend(inferred.diagnostics)
                    if inferred.is_boolean:
                        self._problem(
                            "CHECK088",
                            "root condition must be a continuous numeric expression",
                            condition_statement.span,
                        )
                if properties.get("direction", "any") not in {
                    "any",
                    "rising",
                    "falling",
                }:
                    direction = _find_property_statement(event, "direction")
                    self._problem(
                        "CHECK088",
                        "root direction must be any, rising, or falling",
                        event.span if direction is None else direction.span,
                    )
                reset_blocks = [
                    item
                    for item in event.body
                    if isinstance(item, BlockNode) and item.kind == "reset"
                ]
                if properties.get("terminal") != "true" and not reset_blocks:
                    self._problem(
                        "CHECK088",
                        "root event requires a reset or terminal = true",
                        event.span,
                    )
                seen: set[str] = set()
                for reset in reset_blocks:
                    self._check_root_properties(reset, {"operation", "value"})
                    target = root_reset_target(reset)
                    if target is None:
                        self._problem(
                            "CHECK088",
                            "root reset requires a state name, optionally dotted",
                            reset.span,
                        )
                        continue
                    if target not in symbols.state_units:
                        self._problem(
                            "CHECK005",
                            f"root reset target '{target}' is not a state",
                            reset.span,
                        )
                        continue
                    if target in seen:
                        self._problem(
                            "CHECK088", f"duplicate root reset '{target}'", reset.span
                        )
                    seen.add(target)
                    reset_properties = _block_properties(reset)
                    operation = reset_properties.get("operation", "Replace")
                    if operation not in {"Add", "Multiply", "Replace"}:
                        self._problem(
                            "CHECK088", "invalid root reset operation", reset.span
                        )
                    value_statement = _find_property_statement(reset, "value")
                    if value_statement is None:
                        self._problem(
                            "CHECK088", "root reset requires a value", reset.span
                        )
                        continue
                    value = parse_expression(value_statement.tokens[2:]).value
                    if value is None:
                        continue
                    self._check_expression_unknown_names(
                        value, known, "root reset", value_statement.span
                    )
                    inferred = checker.infer(value)
                    self.diagnostics.extend(inferred.diagnostics)
                    expected = (
                        self.unit_system.parse("unitless")
                        if operation == "Multiply"
                        else symbols.state_units[target]
                    )
                    self.diagnostics.extend(
                        checker.require_compatible(
                            inferred.unit,
                            expected,
                            span_message=(
                                f"root reset '{target}' value has wrong dimension"
                            ),
                            span_expression=value,
                        )
                    )

    def _check_root_properties(self, block: BlockNode, allowed: set[str]) -> None:
        seen: set[str] = set()
        for item in block.body:
            if isinstance(item, BlockNode):
                if block.kind != "root" or item.kind != "reset":
                    self._problem(
                        "CHECK088",
                        f"unexpected block {item.kind!r} in {block.kind}",
                        item.span,
                    )
                continue
            assignment = parse_named_assignment(item)
            if assignment is None or assignment[0] not in allowed:
                self._problem(
                    "CHECK088", f"unknown property in {block.kind}", item.span
                )
            elif assignment[0] in seen:
                self._problem(
                    "CHECK088",
                    f"duplicate {block.kind} property {assignment[0]!r}",
                    item.span,
                )
            else:
                seen.add(assignment[0])

    def _collect_model_symbols(
        self,
        model: BlockNode,
        symbols: _ModelSymbols,
    ) -> None:
        self._collect_model_time_unit(model, symbols)
        self._collect_model_units_setting(model, symbols)
        model_block_headers = MODEL_BLOCK_KEYWORDS | {
            "compartment",
            "event",
        }
        semantic_blocks = (
            MODEL_BLOCK_KEYWORDS
            | MODEL_SECTION_REPLACEMENTS.keys()
            | {"events", "generated", "root_events"}
        )
        for item in model.body:
            if not isinstance(item, BlockNode):
                if not item.tokens or item.tokens[0].text not in MODEL_SETTINGS:
                    self._problem(
                        "CHECK114",
                        "expected a declaration (`param`, `state`, `let`, `output`, "
                        "`d(x)/dt = ...`), a block, `time_unit = [unit]`, or "
                        "`units = none` in `model`",
                        item.span,
                    )
                continue
            if item.kind != item.kind.lower():
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK094",
                        severity=DiagnosticSeverity.WARNING,
                        message=(
                            f"block name '{item.kind}' should be lowercase; "
                            f"use '{item.kind.lower()}'"
                        ),
                        span=item.span,
                    )
                )
            if item.kind not in semantic_blocks:
                self.invalid_names.update(assigned_names(item))
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK091",
                        severity=DiagnosticSeverity.ERROR,
                        message=f"unknown block '{item.header_text}' inside model",
                        span=_block_header_span(item),
                        suggested_fixes=_target_suggestion(
                            item.kind, model_block_headers
                        ),
                    )
                )
                continue
            match item.kind:
                case "parameters":
                    self._collect_assignments(item, symbols.parameters, "parameter")
                    self._collect_assignment_units(item, symbols)
                case "derived":
                    self._collect_assignments(item, symbols.derived, "derived value")
                    self._collect_assignment_units(item, symbols)
                case "compartments":
                    self._collect_named_blocks(
                        item, symbols.compartments, "compartment"
                    )
                    self._collect_compartment_volume_units(item, symbols)
                    self._collect_compartment_state_units(item, symbols)
                case "events":
                    self._collect_event_blocks(item, symbols)
                case "dynamics":
                    self._collect_state_units(item, symbols)
                case "outputs" | "discrete" | "root_events":
                    pass  # Handled in _check_model and _check_* methods

    def _collect_model_units_setting(
        self, model: BlockNode, symbols: _ModelSymbols
    ) -> None:
        declarations = [
            item
            for item in model.body
            if isinstance(item, StatementNode)
            and item.tokens
            and item.tokens[0].text == "units"
        ]
        for statement in declarations[1:]:
            self._problem(
                "CHECK089", "a model may declare `units` only once", statement.span
            )
        if not declarations:
            return
        texts = [token.text for token in declarations[0].tokens]
        if texts != ["units", "=", "none"]:
            self._problem(
                "CHECK089",
                "the only model units setting is `units = none`, which turns off "
                "dimensional checking for the model",
                declarations[0].span,
            )
            return
        symbols.checks_units = False

    def _collect_model_time_unit(
        self, model: BlockNode, symbols: _ModelSymbols
    ) -> None:
        declarations = [
            item
            for item in model.body
            if isinstance(item, StatementNode)
            and item.tokens
            and item.tokens[0].text == "time_unit"
        ]
        symbols.time_unit = self.unit_system.parse("h")
        if not declarations:
            return
        if len(declarations) > 1:
            self._problem(
                "CHECK089",
                "a model may declare only one time_unit",
                declarations[1].span,
            )
        statement = declarations[0]
        tokens = tuple(token for token in statement.tokens if token.text.strip())
        if len(tokens) != 3 or tokens[1].kind is not TokenKind.EQUAL:
            self._problem(
                "CHECK089", "write the model clock as `time_unit = [h]`", statement.span
            )
            return
        token = tokens[2]
        unit_text = first_unit_text(statement)
        if unit_text is None:
            self.diagnostics.append(
                Diagnostic(
                    "CHECK089",
                    DiagnosticSeverity.ERROR,
                    "a model clock requires brackets around the unit",
                    token.span,
                    suggested_fixes=(
                        SuggestedFix(
                            "Put brackets around the time unit.",
                            f"[{token.text}]",
                            token.span,
                            FixApplicability.MACHINE_APPLICABLE,
                        ),
                    )
                    if token.kind is TokenKind.IDENT
                    else (),
                )
            )
            return
        try:
            unit = self.unit_system.parse(unit_text)
        except UnitError as error:
            self._problem("UNIT001", str(error), token.span)
            return
        if not self.unit_system.compatible(unit, self.unit_system.parse("s")):
            self._problem(
                "UNIT002",
                f"model time_unit [{unit_text}] is not a time dimension",
                token.span,
            )
            return
        symbols.time_unit = unit

    def _collect_assignments(
        self,
        block: BlockNode,
        target: dict[str, StatementNode],
        label: str,
    ) -> None:
        for item in block.body:
            if (
                not isinstance(item, StatementNode)
                or assignment_equals_index(item) is None
            ):
                self._problem(
                    "CHECK114",
                    f"expected `name = expression` or `name [unit] = expression` "
                    f"in `{block.kind}`",
                    item.span,
                )
                continue
            name = item.tokens[0].text
            if name in target:
                self._duplicate_name(name, label, item)
                continue
            target[name] = item

    def _check_cross_tier_duplicate_names(self, symbols: _ModelSymbols) -> None:
        # The assignment collector checks duplicates within each tier.
        # Parameters and derived values also share the model namespace.
        tiers: tuple[tuple[str, dict[str, StatementNode]], ...] = (
            ("parameter", symbols.parameters),
            ("derived value", symbols.derived),
        )
        seen: set[str] = set()
        for label, declarations in tiers:
            for name, statement in declarations.items():
                if name in seen:
                    self._duplicate_name(name, label, statement)
                else:
                    seen.add(name)

    def _collect_named_blocks(
        self,
        block: BlockNode,
        target: dict[str, BlockNode],
        label: str,
    ) -> None:
        for item in block.body:
            if not isinstance(item, BlockNode):
                continue
            name = item.header[0].text
            if name in target:
                self._duplicate_name(name, label, item)
                continue
            target[name] = item

    def _collect_event_blocks(
        self,
        events: BlockNode,
        symbols: _ModelSymbols,
    ) -> None:
        for item in events.body:
            if not isinstance(item, BlockNode) or item.kind != "event":
                self._problem(
                    "CHECK114", "expected an `event` block in `events`", item.span
                )
                continue
            if item.name is None:
                continue
            if item.name in symbols.events:
                self._duplicate_name(item.name, "event", item)
                continue
            symbols.events[item.name] = item
        # Also collect unnamed events for validation
        for item in events.body:
            if not isinstance(item, BlockNode) or item.kind != "event":
                continue
            if item.name is not None:
                continue
            # Use a generated name for unnamed events
            name = f"_unnamed_event_{id(item)}"
            symbols.events[name] = item

    def _check_complete_balances(
        self, model: BlockNode, symbols: _ModelSymbols
    ) -> None:
        balances: dict[str, StatementNode] = {}
        discrete = any(
            isinstance(b, BlockNode) and b.kind == "discrete" for b in model.body
        )
        for block in model.body:
            if not isinstance(block, BlockNode):
                continue
            if block.header_text.startswith("generated "):
                self._problem(
                    "CHECK106",
                    "generated model blocks have been removed; declare compartments "
                    "and states, then write complete balances using `=` "
                    "and named rates",
                    block.span,
                )
            if block.kind != "dynamics":
                continue
            for statement in block.body:
                if isinstance(statement, BlockNode):
                    self._problem(
                        "CHECK106",
                        "derivative replacement blocks have been removed; "
                        "write one complete balance using `=`",
                        statement.span,
                    )
                    continue
                parsed = parse_derivative_statement(statement)
                if parsed is None:
                    if parse_init_statement(statement) is not None:
                        continue
                    if (
                        statement.tokens
                        and statement.tokens[0].kind in LEADING_ARITHMETIC_OPERATORS
                    ):
                        self._problem(
                            "CHECK107",
                            "a leading operator starts a new dynamics statement; "
                            "put the operator before the newline or wrap the "
                            "complete balance in parentheses",
                            statement.span,
                        )
                    else:
                        self._problem(
                            "CHECK114",
                            "expected `init state = value [unit]` or "
                            "`d(state)/dt = expression` in `dynamics`",
                            statement.span,
                        )
                    continue
                target, operator, _ = parsed
                if operator is not TokenKind.EQUAL or is_derivative_replacement(
                    statement
                ):
                    self._problem(
                        "CHECK106",
                        "each state requires one complete balance using `=`; "
                        "`+=`, `-=`, and derivative replacement are not supported",
                        statement.span,
                    )
                if target in balances:
                    self._problem(
                        "CHECK013",
                        f"duplicate balance for {target!r}; "
                        "combine all terms in one `=` equation",
                        statement.span,
                    )
                balances[target] = statement
        if discrete:
            return
        for state in symbols.state_units:
            if state not in balances:
                self._problem(
                    "CHECK107",
                    f"state {state!r} requires a complete `d({state})/dt = ...` "
                    "balance; use a zero rate for event-only or constant states",
                    symbols.state_unit_spans.get(state, _block_header_span(model)),
                )

    def _check_events(self, symbols: _ModelSymbols) -> None:
        known_names = _known_expression_names(symbols, self.unit_system)
        for event in symbols.events.values():
            properties = _block_properties(event)
            target = properties.get("target")
            self._check_event_shape(event, symbols)
            if target is not None and target not in symbols.event_targets:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK001",
                        severity=DiagnosticSeverity.ERROR,
                        message=f"event target '{target}' is not declared",
                        span=event.span,
                        suggested_fixes=_target_suggestion(
                            target, symbols.event_targets
                        ),
                    )
                )
            repeat = properties.get("repeat")
            if repeat is not None and "for" not in repeat and "until" not in repeat:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK002",
                        severity=DiagnosticSeverity.ERROR,
                        message="repeated event schedule is not bounded",
                        span=event.span,
                        suggested_fixes=(
                            SuggestedFix(
                                message="Add `for <n> occurrences` or `until <time>`."
                            ),
                        ),
                    )
                )
            self._check_events_interval(event)
            self._check_events_expressions(event, known_names, symbols)
            self._check_events_dimensions(event, symbols)
            self._check_event_operation_and_units(event, symbols)
            self._check_events_schedule(event, symbols, known_names)

    def _problem(self, code: str, message: str, span: SourceSpan | None) -> None:
        self.diagnostics.append(
            Diagnostic(code, DiagnosticSeverity.ERROR, message, span)
        )

    def _check_integer(
        self,
        expression: ExpressionIR | None,
        label: str,
        span: SourceSpan | None,
        minimum: int = 1,
    ) -> None:
        if (
            not isinstance(expression, NumberIR)
            or expression.unit is not None
            or not is_integer_at_least(expression.value, minimum)
        ):
            self._problem(
                "CHECK082", f"{label} must be a finite integer >= {minimum}", span
            )

    def _check_forward_seed(self, statement: StatementNode) -> None:
        tokens = statement.tokens[2:]
        expression = parse_expression(tokens).value
        if (
            isinstance(expression, NumberIR)
            and expression.unit is None
            and is_integer_at_least(expression.value, 0)
            and parse_forward_seed(tokens) is None
        ):
            self._problem(
                "CHECK082",
                "seed must be a nonnegative integer exactly representable as binary64 "
                "and within the signed 64-bit range",
                statement.span,
            )
        else:
            self._check_integer(expression, "seed", statement.span, 0)

    def _check_event_shape(self, event: BlockNode, symbols: _ModelSymbols) -> None:
        properties = {
            "target",
            "value",
            "operation",
            "input",
            "time",
            "start",
            "repeat",
        }
        invalid_property = False
        for item in event.body:
            if isinstance(item, BlockNode):
                if item.kind != "at":
                    invalid_property = True
                    self._problem(
                        "CHECK114",
                        f"unexpected block `{item.kind}` inside an event",
                        _block_header_span(item),
                    )
                continue
            if (
                len(item.tokens) < 3
                or item.tokens[1].kind is not TokenKind.EQUAL
                or item.tokens[0].text not in properties
            ):
                invalid_property = True
                key = item.tokens[0]
                if key.kind is TokenKind.IDENT and key.text not in properties:
                    best = _EVENT_PROPERTY_SYNONYMS.get(key.text) or _closest(
                        key.text, properties
                    )
                    self.diagnostics.append(
                        Diagnostic(
                            "CHECK114",
                            DiagnosticSeverity.ERROR,
                            f"unknown event property '{key.text}'; expected one "
                            f"of {', '.join(sorted(properties))}",
                            key.span,
                            suggested_fixes=()
                            if best is None
                            else (
                                SuggestedFix(f"Did you mean '{best}'?", best, key.span),
                            ),
                        )
                    )
                    continue
                self._problem(
                    "CHECK114",
                    "expected an event property assignment such as `time = 0 [h]` "
                    "or `value = 100 [mg]`",
                    item.span,
                )
        props = _block_properties(event)
        target = props.get("target")
        dose_import_block = _first_child_block(event, "at")
        # A malformed property was probably the missing one; reporting it
        # again as "missing" would only repeat the error above.
        if not invalid_property and (
            target is None
            or (
                "value" not in props
                and "input" not in props
                and dose_import_block is None
            )
        ):
            self._problem(
                "CHECK080",
                "an event requires a target and a value or input schedule",
                _block_header_span(event),
            )
        if dose_import_block is not None:
            self._check_event_dose_import(dose_import_block, props)
        if (
            target in symbols.compartments
            and f"{target}.amount" not in symbols.state_units
        ):
            self._problem(
                "CHECK080",
                f"event target '{target}' has no state",
                event.span,
            )
        schedule = _find_property_statement(event, "input")
        if schedule is not None:
            expr = parse_expression(schedule.tokens[2:]).value
            if not isinstance(expr, FunctionCallIR) or expr.name != "spikes":
                self._problem(
                    "CHECK080",
                    "expected time-to-value rows for a scheduled action",
                    schedule.span,
                )
        repeat = _find_property_statement(event, "repeat")
        if repeat is not None:
            tokens = repeat.tokens
            for i, token in enumerate(tokens):
                if token.text == "for":
                    end = -1 if tokens[-1].text == "occurrences" else len(tokens)
                    result = parse_expression(tokens[i + 1 : end])
                    self._check_integer(result.value, "repeat count", repeat.span)

    def _check_event_dose_import(self, block: BlockNode, props: dict[str, str]) -> None:
        """Validate ``at = import(...) { col_mapping {...} }``.

        A ragged, per-individual, data-driven dose schedule is mutually
        exclusive with every expression-based schedule property -- both
        describe how the event's (time, value) pairs are determined.
        """
        conflicting = sorted({"value", "input", "time", "start", "repeat"} & set(props))
        if conflicting:
            self._problem(
                "CHECK110",
                "at = import(...) cannot combine with " + ", ".join(conflicting),
                block.span,
            )
        declaration = parse_event_dose_import(block)
        if (
            declaration is None
            or not declaration.path
            or not declaration.time_column
            or not declaration.value_column
        ):
            self._problem(
                "CHECK110",
                "at = import(...) requires a path and time=/value= columns",
                block.span,
            )
        elif not any(
            mapping.name == "individual" for mapping in declaration.level_mappings
        ):
            self._problem(
                "CHECK110",
                'at = import(...) requires col_mapping { individual = "..." }',
                block.span,
            )

    def _check_event_operation_and_units(
        self, event: BlockNode, symbols: _ModelSymbols
    ) -> None:
        properties = _block_properties(event)
        operation = properties.get("operation", "Add")
        parsed_operation = parse_event_operation(operation)
        if parsed_operation is None:
            self._problem(
                "CHECK085",
                "event operation must be Add, Multiply, or Replace",
                event.span,
            )
            return
        operation = parsed_operation.value
        if operation != "Add" and "input" in properties:
            self._problem(
                "CHECK085",
                f"{operation} is only supported for instantaneous value events",
                event.span,
            )
        value_statement = _find_property_statement(event, "value")
        target = properties.get("target")
        if value_statement is None or target is None:
            return
        expression = parse_expression(value_statement.tokens[2:]).value
        if expression is None:
            return
        target_unit = symbols.state_units.get(target) or symbols.state_units.get(
            f"{target}.amount"
        )
        if target_unit is None:
            return
        expected = (
            self.unit_system.parse("unitless")
            if operation == "Multiply"
            else target_unit
        )
        checker = DimensionChecker(
            _dimension_symbols(symbols, self.unit_system),
            self.unit_system,
            boolean_symbols=symbols.boolean_values,
        )
        self._require_schedule_dimension(
            checker,
            expression,
            expected,
            f"{operation} event value",
            value_statement.span,
        )

    def _check_events_expressions(
        self,
        event: BlockNode,
        known_names: frozenset[str],
        symbols: _ModelSymbols,
    ) -> None:
        for property_name in ("value", "time", "start"):
            statement = _find_property_statement(event, property_name)
            if statement is None:
                continue
            expression_result = parse_expression(statement.tokens[2:])
            if expression_result.value is None:
                continue
            self._check_static_expression_names(
                expression_result.value, symbols, "scheduled event", statement.span
            )
            self._check_expression_unknown_names(
                expression_result.value,
                known_names,
                f"events {property_name}",
                statement.span,
            )
        interval_tokens = _repeat_interval_tokens(event)
        if interval_tokens is not None:
            expression_result = parse_expression(interval_tokens)
            if expression_result.value is not None:
                self._check_static_expression_names(
                    expression_result.value, symbols, "scheduled event", event.span
                )
                self._check_expression_unknown_names(
                    expression_result.value,
                    known_names,
                    "events repeat interval",
                    event.span,
                )
        until_tokens = _repeat_until_tokens(event)
        if until_tokens is not None:
            expression_result = parse_expression(until_tokens)
            if expression_result.value is not None:
                self._check_static_expression_names(
                    expression_result.value, symbols, "scheduled event", event.span
                )
                self._check_expression_unknown_names(
                    expression_result.value,
                    known_names,
                    "events repeat until",
                    event.span,
                )

    def _check_events_dimensions(
        self,
        event: BlockNode,
        symbols: _ModelSymbols,
    ) -> None:
        time_unit = symbols.time_unit or self.unit_system.parse("h")
        checker = DimensionChecker(
            _dimension_symbols(symbols, self.unit_system),
            self.unit_system,
            boolean_symbols=symbols.boolean_values,
        )
        for property_name in ("time", "start"):
            statement = _find_property_statement(event, property_name)
            if statement is None:
                continue
            expression_result = parse_expression(statement.tokens[2:])
            if expression_result.value is None:
                continue
            self._require_schedule_dimension(
                checker,
                expression_result.value,
                time_unit,
                f"events {property_name}",
                statement.span,
            )
        interval_tokens = _repeat_interval_tokens(event)
        if interval_tokens is not None:
            expression_result = parse_expression(interval_tokens)
            if expression_result.value is not None:
                self._require_schedule_dimension(
                    checker,
                    expression_result.value,
                    time_unit,
                    "events repeat interval",
                    event.span,
                )
        until_tokens = _repeat_until_tokens(event)
        if until_tokens is not None:
            expression_result = parse_expression(until_tokens)
            if expression_result.value is not None:
                self._require_schedule_dimension(
                    checker,
                    expression_result.value,
                    time_unit,
                    "events repeat until",
                    event.span,
                )

    def _check_expression_unknown_names(
        self,
        expression: ExpressionIR,
        known_names: frozenset[str],
        label: str,
        span: SourceSpan | None,
    ) -> None:
        for dependency in sorted(expression_dependencies(expression)):
            if dependency not in known_names:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK005",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"{label} expression references unknown name '{dependency}'"
                        ),
                        span=span,
                        suggested_fixes=_target_suggestion(
                            dependency, set(known_names)
                        ),
                    )
                )

    def _check_events_interval(self, event: BlockNode) -> None:
        interval_tokens = _repeat_interval_tokens(event)
        if interval_tokens is None:
            return
        expression_result = parse_expression(interval_tokens)
        interval = expression_result.value
        if interval is None:
            return
        # Only a NumberIR literal (`every 24 [h]`) used to be checked, so a
        # constant *expression* (`every 24 [h] / 2`, `every -1 [h]`, which
        # parses as a UnaryOpIR wrapping a NumberIR rather than a negative
        # NumberIR -- the lexer/parser never fold a sign into the literal)
        # reached the backend with no diagnostic at all. A name reference
        # (`every period`) still can't be checked here -- its value is not
        # known until the model is solved -- and _fold_constant correctly
        # returns None for it, leaving that case exactly as before.
        try:
            value = _fold_constant(interval)
        except (ArithmeticError, TypeError, ValueError):
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK012",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        "repeated event interval must be a finite positive real number"
                    ),
                    span=interval.span or event.span,
                )
            )
            return
        if value is not None and (not isfinite(value) or value <= 0):
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK012",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        "repeated event interval must be greater than zero, "
                        f"got {value!r}"
                    ),
                    span=interval.span or event.span,
                )
            )

    def _check_events_schedule(
        self, event: BlockNode, symbols: _ModelSymbols, known_names: frozenset[str]
    ) -> None:
        statement = _find_property_statement(event, "input")
        if statement is None:
            return
        call = parse_expression(statement.tokens[2:]).value
        if not isinstance(call, FunctionCallIR) or call.name != "spikes":
            return

        parsed_schedule = parse_input_schedule(statement)
        self.diagnostics.extend(parsed_schedule.diagnostics)
        if not parsed_schedule.ok or parsed_schedule.value is None:
            return
        call = replace(
            call,
            arguments=tuple(
                value for row in parsed_schedule.value.rows for value in row
            ),
        )

        conflicting = [
            name
            for name in ("value", "time", "start", "repeat")
            if _find_property_statement(event, name) is not None
        ]
        if conflicting:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK058",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        f"a `{call.name}(...)` schedule replaces "
                        f"`{'`, `'.join(conflicting)}`; remove them"
                    ),
                    span=event.span,
                )
            )

        rows = call.arguments
        for expression in rows:
            self._check_static_expression_names(
                expression,
                symbols,
                f"events {call.name} row",
                expression.span or event.span,
            )
            self._check_expression_unknown_names(
                expression, known_names, f"events {call.name} row", event.span
            )

        self._check_schedule_row_dimensions(call, event, symbols)

        constant_environment = _constant_environment(
            symbols.parameters,
            unit_system=self.unit_system,
            value_units=symbols.value_units,
        )
        time_unit = symbols.time_unit or self.unit_system.parse("h")
        known_times: list[float] = []
        for index in range(0, len(rows), 2):
            try:
                folded_quantity = _fold_constant_quantity(
                    rows[index],
                    constant_environment,
                    symbols.value_units,
                    self.unit_system,
                )
                folded = None
                if folded_quantity is not None:
                    folded, source_unit = folded_quantity
                    if source_unit is not None:
                        scale, offset = self.unit_system.conversion_parameters(
                            source_unit, time_unit
                        )
                        folded = folded * scale + offset
            except (ArithmeticError, TypeError, ValueError):
                folded = None
            if folded is not None:
                known_times.append(folded)
        if any(not isfinite(value) for value in known_times):
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK057",
                    severity=DiagnosticSeverity.ERROR,
                    message="scheduled event row times must be finite",
                    span=call.span or event.span,
                )
            )
        elif known_times != sorted(known_times) or len(set(known_times)) != len(
            known_times
        ):
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK057",
                    severity=DiagnosticSeverity.ERROR,
                    message="scheduled event row times must be strictly increasing",
                    span=call.span or event.span,
                )
            )

    def _check_schedule_row_dimensions(
        self,
        call: FunctionCallIR,
        event: BlockNode,
        symbols: _ModelSymbols,
    ) -> None:
        # Normalize row times to the model clock and bolus amounts to the
        # target state unit after checking their dimensions here.
        unit_system = self.unit_system
        checker = DimensionChecker(
            _dimension_symbols(symbols, unit_system),
            unit_system,
            boolean_symbols=symbols.boolean_values,
        )
        time_unit = symbols.time_unit or unit_system.parse("h")
        target = _block_properties(event).get("target")
        value_unit = (
            symbols.state_units.get(target)
            or symbols.state_units.get(f"{target}.amount")
            if target is not None
            else None
        )

        for name, expected in (("time_unit", time_unit), ("value_unit", value_unit)):
            declaration = call.named_arguments.get(name)
            if declaration is not None and expected is not None:
                declared = unit_text_from_expression(declaration)
                if declared is not None:
                    self._require_schedule_dimension(
                        checker,
                        NumberIR(value=1.0, unit=declared),
                        expected,
                        f"schedule {name}",
                        declaration.span,
                    )

        rows = call.arguments
        for index in range(0, len(rows), 2):
            self._require_schedule_dimension(
                checker,
                rows[index],
                time_unit,
                f"`{call.name}(...)` row time",
                event.span,
                require_known="time_unit" in call.named_arguments,
            )
            if value_unit is not None:
                self._require_schedule_dimension(
                    checker,
                    rows[index + 1],
                    value_unit,
                    f"`{call.name}(...)` row value",
                    event.span,
                    require_known="value_unit" in call.named_arguments,
                )

    def _require_schedule_dimension(
        self,
        checker: DimensionChecker,
        expression: ExpressionIR,
        expected: Unit,
        label: str,
        span: SourceSpan | None,
        *,
        require_known: bool = False,
    ) -> None:
        dimension = checker.infer(expression)
        self.diagnostics.extend(dimension.diagnostics)
        actual = dimension.unit
        if actual is None:
            if require_known and not dimension.diagnostics:
                self._problem(
                    "CHECK061",
                    f"{label} needs a known dimension; only bare numeric "
                    "list entries inherit the collection unit, not compound "
                    "expressions or references",
                    span,
                )
            return
        unit_system = self.unit_system
        if not unit_system.compatible(actual, expected):
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK061",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        f"{label} has incompatible units: expected "
                        f"[{expected.text}], got [{actual.text}]"
                    ),
                    span=span,
                )
            )
            return

    def _collect_state_units(
        self,
        dynamics: BlockNode,
        symbols: _ModelSymbols,
    ) -> None:
        unit_system = self.unit_system
        for item in dynamics.body:
            if not isinstance(item, StatementNode):
                continue
            words = _statement_words(item)
            if len(words) < 4 or words[0] != "init":
                continue
            state_name = _init_state_name(item)
            if state_name is None:
                continue
            unit_token = first_unit_token(item)
            if unit_token is None:
                symbols.missing_state_units.add(state_name)
                symbols.state_units[state_name] = unit_system.parse("unitless")
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK084",
                        DiagnosticSeverity.ERROR,
                        f"initial state '{state_name}' must declare a [unit]",
                        item.span,
                    )
                )
                continue
            self._record_state_unit(symbols, state_name, unit_token)

    def _check_initial_value_dimensions(
        self,
        model: BlockNode,
        symbols: _ModelSymbols,
    ) -> None:
        """Validate that init expression dimensions match the declared state unit."""
        unit_system = self.unit_system
        for block in model.body:
            if not isinstance(block, BlockNode) or block.kind != "dynamics":
                continue
            for item in block.body:
                if not isinstance(item, StatementNode):
                    continue
                words = _statement_words(item)
                if len(words) < 4 or words[0] != "init":
                    continue
                state_name = _init_state_name(item)
                if state_name is None:
                    continue
                state_unit = symbols.state_units.get(state_name)
                if state_unit is None:
                    continue
                # Parse the init expression: init x = <expr> [unit]
                eq_index = None
                for i, token in enumerate(item.tokens):
                    if token.text == "=":
                        eq_index = i
                        break
                if eq_index is None:
                    continue
                expr_tokens = item.tokens[eq_index + 1 :]
                if not expr_tokens:
                    continue
                # The legacy declaration takes its state unit from the RHS.
                if (
                    expr_tokens[-1].kind is TokenKind.UNIT
                    and parse_init_statement(item, require_declared_unit=True) is None
                ):
                    expr_tokens = expr_tokens[:-1]
                if not expr_tokens:
                    continue
                expr_result = parse_expression(tuple(expr_tokens))
                if expr_result.value is None:
                    continue
                checker = DimensionChecker(
                    _dimension_symbols(symbols, unit_system),
                    unit_system,
                    boolean_symbols=symbols.boolean_values,
                )
                result = checker.infer(expr_result.value)
                self.diagnostics.extend(result.diagnostics)
                self._check_static_expression_names(
                    expr_result.value, symbols, "state initializer", item.span
                )
                if result.unit is None:
                    continue
                if not unit_system.compatible(result.unit, state_unit):
                    self.diagnostics.append(
                        Diagnostic(
                            code="UNIT002",
                            severity=DiagnosticSeverity.ERROR,
                            message=(
                                f"initial state '{state_name}' value has "
                                f"incompatible units: expected [{state_unit.text}], "
                                f"got [{result.unit.text}]"
                            ),
                            span=expr_result.value.span,
                            related_locations=_state_unit_location(symbols, state_name),
                        )
                    )

    def _collect_compartment_volume_units(
        self,
        compartments: BlockNode,
        symbols: _ModelSymbols,
    ) -> None:
        for compartment in compartments.body:
            if not isinstance(compartment, BlockNode) or not compartment.kind:
                continue
            unit = self._property_unit(compartment_volume_statement(compartment))
            if unit is not None:
                symbols.volume_units[f"{compartment.kind}.volume"] = unit

    def _collect_compartment_state_units(
        self, compartments: BlockNode, symbols: _ModelSymbols
    ) -> None:
        for compartment in compartments.body:
            if not isinstance(compartment, BlockNode) or not compartment.kind:
                continue
            for item in compartment.body:
                if not isinstance(item, StatementNode):
                    continue
                state_name = _init_state_name(item)
                if state_name is None:
                    continue
                unit_token = first_unit_token(item)
                if unit_token is None:
                    continue
                self._record_state_unit(
                    symbols, f"{compartment.kind}.{state_name}", unit_token
                )

    def _record_state_unit(
        self, symbols: _ModelSymbols, name: str, token: Token
    ) -> None:
        try:
            symbols.state_units[name] = self.unit_system.parse(token.text[1:-1].strip())
        except UnitError:
            return
        symbols.state_unit_spans[name] = token.span

    def _property_unit(self, statement: StatementNode | None) -> Unit | None:
        if statement is None:
            return None
        token = first_unit_token(statement)
        if token is None:
            return None
        try:
            return self.unit_system.parse(token.text[1:-1].strip())
        except UnitError as error:
            self._problem("UNIT001", str(error), token.span)
            return None

    def _collect_assignment_units(
        self,
        block: BlockNode,
        symbols: _ModelSymbols,
    ) -> None:
        unit_system = self.unit_system
        for item in block.body:
            if not isinstance(item, StatementNode) or len(item.tokens) < 3:
                continue
            if assignment_equals_index(item) is None:
                continue
            unit_text = assignment_declared_unit(item)
            if unit_text is None:
                continue
            try:
                symbols.value_units[item.tokens[0].text] = unit_system.parse(unit_text)
            except UnitError as error:
                self.diagnostics.append(
                    Diagnostic(
                        code="UNIT001",
                        severity=DiagnosticSeverity.ERROR,
                        message=str(error),
                        span=item.span,
                    )
                )

    def _infer_derived_units(self, symbols: _ModelSymbols) -> None:
        # Infer compound parameter units from the whole RHS, not its
        # first annotated literal. Repeat to resolve forward references.
        static = symbols.parameters
        for _ in range(len(static) + 1):
            changed = False
            for name, statement in static.items():
                rhs = assignment_rhs_tokens(statement)
                if assignment_declared_unit(statement) is not None or not rhs:
                    continue
                parsed = parse_expression(rhs)
                if parsed.value is None:
                    continue
                unit = (
                    DimensionChecker(
                        _dimension_symbols(symbols, self.unit_system), self.unit_system
                    )
                    .infer(parsed.value)
                    .unit
                )
                if unit is not None and unit != symbols.value_units.get(name):
                    symbols.value_units[name] = unit
                    changed = True
            if not changed:
                break
        expressions = {
            name: parse_expression(assignment_rhs_tokens(statement))
            for name, statement in symbols.derived.items()
            if assignment_equals_index(statement) is not None
        }
        for expression_result in expressions.values():
            self.diagnostics.extend(expression_result.diagnostics)

        unit_system = self.unit_system
        unresolved = {
            name
            for name, expression_result in expressions.items()
            if expression_result.value is not None and expression_result.ok
        }

        while unresolved:
            progress = False
            checker = DimensionChecker(
                _dimension_symbols(symbols, unit_system),
                unit_system,
                boolean_symbols=symbols.boolean_values,
            )
            for name in tuple(unresolved):
                expression = expressions[name].value
                if expression is None:
                    unresolved.remove(name)
                    continue
                dimension = checker.infer(expression)
                if dimension.status is DimensionStatus.INVALID:
                    self.diagnostics.extend(dimension.diagnostics)
                    unresolved.remove(name)
                    progress = True
                    continue
                if dimension.is_boolean:
                    symbols.boolean_values.add(name)
                if dimension.unit is not None:
                    declared_unit = symbols.value_units.get(name)
                    if declared_unit is None:
                        symbols.value_units[name] = dimension.unit
                    elif not unit_system.compatible(declared_unit, dimension.unit):
                        self.diagnostics.append(
                            Diagnostic(
                                code="UNIT002",
                                severity=DiagnosticSeverity.ERROR,
                                message=(
                                    f"derived value `{name}` has incompatible units: "
                                    f"[{dimension.unit.text}] and "
                                    f"[{declared_unit.text}]"
                                ),
                                span=symbols.derived[name].span,
                            )
                        )
                    unresolved.remove(name)
                    progress = True

            if not progress:
                break

    def _check_derived_dependencies(self, symbols: _ModelSymbols) -> None:
        known_names = _known_expression_names(symbols, self.unit_system)
        self._check_expression_tier_dependencies(
            symbols.derived, known_names, "derived value"
        )

    def _check_assignment_units(self, symbols: _ModelSymbols) -> None:
        checker = DimensionChecker(
            _dimension_symbols(symbols, self.unit_system), self.unit_system
        )
        for statements in (symbols.parameters, symbols.derived):
            for name, statement in statements.items():
                declared_text = assignment_declared_unit(statement)
                # Derived expressions were already checked during inference.
                # Static expressions also need checking without an LHS unit.
                if declared_text is None and statements is symbols.derived:
                    continue
                expression = parse_expression(assignment_rhs_tokens(statement)).value
                if expression is None:
                    continue
                inference = checker.infer(expression)
                self.diagnostics.extend(inference.diagnostics)
                if declared_text is None:
                    continue
                inferred = inference.unit
                declared = self.unit_system.parse(declared_text)
                if inferred is not None and not self.unit_system.compatible(
                    inferred, declared
                ):
                    self.diagnostics.append(
                        Diagnostic(
                            code="UNIT002",
                            severity=DiagnosticSeverity.ERROR,
                            message=(
                                f"{name!r} has incompatible declared and expression "
                                f"units: [{declared.text}] and [{inferred.text}]"
                            ),
                            span=expression.span,
                            related_locations=(
                                RelatedLocation(
                                    f"Declared unit of '{name}'",
                                    statement.tokens[1].span,
                                ),
                            ),
                        )
                    )

    def _check_parameter_dependencies(self, symbols: _ModelSymbols) -> None:
        # Parameters are evaluated before integration. Their expressions use
        # the static parameter namespace.
        parameters = symbols.parameters
        self._check_expression_tier_dependencies(
            parameters, frozenset(parameters), "parameter"
        )

    def _check_expression_tier_dependencies(
        self,
        tier_statements: dict[str, StatementNode],
        known_names: frozenset[str],
        label: str,
    ) -> None:
        expressions = {
            name: parse_expression(assignment_rhs_tokens(statement))
            for name, statement in tier_statements.items()
            if assignment_equals_index(statement) is not None
        }
        dependency_graph: dict[str, set[str]] = {}
        for name, expression_result in expressions.items():
            if expression_result.value is None:
                continue
            dependencies = expression_dependencies(expression_result.value)
            dependency_graph[name] = {
                dependency
                for dependency in dependencies
                if dependency in tier_statements
            }
            for dependency in sorted(dependencies):
                if dependency not in known_names:
                    self.diagnostics.append(
                        Diagnostic(
                            code="CHECK005",
                            severity=DiagnosticSeverity.ERROR,
                            message=(
                                f"{label} '{name}' references unknown name "
                                f"'{dependency}'"
                            ),
                            span=tier_statements[name].span,
                            suggested_fixes=_target_suggestion(
                                dependency, set(known_names)
                            ),
                        )
                    )

        _, cycles = topological_sort(dependency_graph)
        for cycle in cycles:
            cycle_path = " -> ".join(cycle.nodes)
            first = cycle.nodes[0]
            node = tier_statements.get(first)
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK006",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"{label} expression cycle detected: {cycle_path}",
                    span=node.span if node is not None else None,
                )
            )

    def _check_explicit_derivative_references(
        self,
        model: BlockNode,
        symbols: _ModelSymbols,
    ) -> None:
        # A state bound to an undeclared compartment (CHECK035) is still
        # present in symbols.state_units, so it would otherwise resolve as a
        # known derivative target and known RHS dependency. Treat it as
        # unknown here so the whole cascade of references to the typo'd state
        # is reported, not just the `init` line.
        dangling = _dangling_state_names(model, symbols)
        known_names = _known_expression_names(symbols, self.unit_system) - dangling
        valid_targets = set(symbols.state_units) - dangling
        for block in model.body:
            if not isinstance(block, BlockNode) or block.kind != "dynamics":
                continue
            for statement in _dynamics_statements(block):
                parsed = parse_derivative_statement(statement)
                if parsed is None:
                    continue
                target, _operator, rhs_tokens = parsed
                expression_result = parse_expression(rhs_tokens)
                if expression_result.value is None:
                    continue
                if target not in valid_targets:
                    self.diagnostics.append(
                        Diagnostic(
                            code="CHECK005",
                            severity=DiagnosticSeverity.ERROR,
                            message=(
                                f"derivative target '{target}' has no initial state"
                            ),
                            span=statement.span,
                            suggested_fixes=_target_suggestion(target, valid_targets),
                        )
                    )
                for dependency in sorted(
                    expression_dependencies(expression_result.value)
                ):
                    if dependency not in known_names:
                        self.diagnostics.append(
                            Diagnostic(
                                code="CHECK005",
                                severity=DiagnosticSeverity.ERROR,
                                message=(
                                    f"derivative d({target})/dt references unknown "
                                    f"name '{dependency}'"
                                ),
                                span=statement.span,
                                suggested_fixes=_target_suggestion(
                                    dependency, set(known_names)
                                ),
                            )
                        )

    def _check_explicit_derivative_dimensions(
        self,
        model: BlockNode,
        symbols: _ModelSymbols,
    ) -> None:
        unit_system = self.unit_system
        dimension_checker = DimensionChecker(
            _dimension_symbols(symbols, unit_system),
            unit_system,
            boolean_symbols=symbols.boolean_values,
        )
        for block in model.body:
            if not isinstance(block, BlockNode) or block.kind != "dynamics":
                continue
            for statement in _dynamics_statements(block):
                parsed = parse_derivative_statement(statement)
                if parsed is None:
                    continue
                target, _operator, rhs_tokens = parsed
                state_unit = symbols.state_units.get(target)
                if state_unit is None:
                    continue
                expression_result = parse_expression(rhs_tokens)
                self.diagnostics.extend(expression_result.diagnostics)
                if expression_result.value is None:
                    continue
                dimension = dimension_checker.infer(expression_result.value)
                self.diagnostics.extend(dimension.diagnostics)
                expected = unit_system.divide(
                    state_unit, symbols.time_unit or unit_system.parse("h")
                )
                self.diagnostics.extend(
                    dimension_checker.require_compatible(
                        dimension.unit,
                        expected,
                        span_message=f"derivative d({target})/dt has wrong dimension",
                        span_expression=expression_result.value,
                        related_locations=_state_unit_location(symbols, target),
                    )
                )

    def _check_outputs(self, model: BlockNode, symbols: _ModelSymbols) -> None:
        # Exclude states whose compartment prefix is undeclared (CHECK035) so
        # an output referencing the typo'd state cascades to CHECK005 rather
        # than resolving against the still-registered state name.
        dangling = _dangling_state_names(model, symbols)
        known_names = _known_expression_names(symbols, self.unit_system) - dangling
        checker = DimensionChecker(
            _dimension_symbols(symbols, self.unit_system),
            self.unit_system,
            boolean_symbols=symbols.boolean_values,
        )
        for block in model.body:
            if not isinstance(block, BlockNode) or block.kind != "outputs":
                continue
            for statement in block.body:
                if not isinstance(statement, StatementNode):
                    continue
                tokens = tuple(
                    token for token in statement.tokens if token.text.strip()
                )
                parsed = parse_expression(tokens[2:])
                self.diagnostics.extend(parsed.diagnostics)
                expression = parsed.value
                if expression is None:
                    continue
                symbols.report_aliases[tokens[0].text] = expression
                self._check_expression_unknown_names(
                    expression, known_names, "named output", statement.span
                )
                inferred = checker.infer(expression)
                self.diagnostics.extend(inferred.diagnostics)

    def _check_duplicate_states(self, model: BlockNode) -> None:
        seen: dict[str, StatementNode] = {}

        def collect(state_name: str, statement: StatementNode) -> None:
            if state_name in seen:
                self._duplicate_name(state_name, "state", statement)
            else:
                seen[state_name] = statement

        for block in model.body:
            if not isinstance(block, BlockNode):
                continue
            if block.kind == "dynamics":
                for statement in block.body:
                    if not isinstance(statement, StatementNode):
                        continue
                    state_name = _init_state_name(statement)
                    if state_name is not None:
                        collect(state_name, statement)
            elif block.kind == "compartments":
                for nested in block.body:
                    if not isinstance(nested, BlockNode) or not nested.kind:
                        continue
                    for statement in nested.body:
                        if not isinstance(statement, StatementNode):
                            continue
                        state_name = _init_state_name(statement)
                        if state_name is None:
                            continue
                        collect(f"{nested.kind}.{state_name}", statement)

    def _check_state_compartment_references(
        self,
        model: BlockNode,
        symbols: _ModelSymbols,
    ) -> None:
        # A dotted `init <compartment>.<field>` in the dynamics block binds a
        # state under a compartment that must actually be declared. Without
        # this check a typo (`init centrl.amount`) registers a state whose
        # compartment prefix dangles: the derivative and outputs referencing
        # it also pass because the state name itself was collected. Downstream
        # references to the same dangling state are reported separately as
        # CHECK005 (see _check_explicit_derivative_references / _check_outputs,
        # which subtract the dangling set from their known names).
        known = set(symbols.compartments)
        for block in model.body:
            if not isinstance(block, BlockNode) or block.kind != "dynamics":
                continue
            for statement in block.body:
                if not isinstance(statement, StatementNode):
                    continue
                state_name = _init_state_name(statement)
                if state_name is None or "." not in state_name:
                    continue
                compartment = state_name.rsplit(".", maxsplit=1)[0]
                if compartment in known:
                    continue
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK035",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"state '{state_name}' references undeclared "
                            f"compartment '{compartment}'"
                        ),
                        span=statement.span,
                        suggested_fixes=_target_suggestion(compartment, known),
                    )
                )

    def _check_compartment_dimensions(
        self, model: BlockNode, symbols: _ModelSymbols
    ) -> None:
        expected = self.unit_system.parse("L")
        checker = DimensionChecker(
            _dimension_symbols(symbols, self.unit_system), self.unit_system
        )
        compartments = next(
            (
                block
                for block in model.body
                if isinstance(block, BlockNode) and block.kind == "compartments"
            ),
            None,
        )
        if compartments is None:
            return
        for compartment in compartments.body:
            if not isinstance(compartment, BlockNode):
                continue
            statement = compartment_volume_statement(compartment)
            if statement is None:
                continue
            parsed = parse_compartment_volume(statement)
            self.diagnostics.extend(parsed.diagnostics)
            expression = parsed.value
            if (
                not parsed.ok
                or expression is None
                or f"{compartment.kind}.volume" not in symbols.volume_units
            ):
                continue
            inferred = checker.infer(expression)
            self.diagnostics.extend(inferred.diagnostics)
            self._check_static_expression_names(
                expression,
                symbols,
                f"compartment '{compartment.kind}' volume",
                statement.span,
            )
            self.diagnostics.extend(
                checker.require_compatible(
                    inferred.unit,
                    expected,
                    span_message=(
                        f"compartment '{compartment.kind}' volume has wrong dimension"
                    ),
                    span_expression=expression,
                )
            )

    def _check_sensitivity_task(
        self,
        task: BlockNode,
        model_symbols: dict[str, _ModelSymbols],
    ) -> None:
        workers = _find_property_statement(task, "workers")
        if workers is not None:
            self._problem(
                "CHECK017",
                "set Sobol workers at execution with --workers",
                workers.span,
            )
        model_name = header_model_name(task)
        if model_name is None:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK007",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        "sensitivity task must use `sensitivity <name> for <model>`"
                    ),
                    span=task.span,
                )
            )
            return
        symbols = model_symbols.get(model_name)
        if symbols is None:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK007",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"sensitivity task references unknown model '{model_name}'",
                    span=task.span,
                    suggested_fixes=_target_suggestion(model_name, set(model_symbols)),
                )
            )
            return
        design = read_sensitivity_design(task, self.diagnostics)
        allowed_properties = STATEMENT_KEYWORDS["sensitivity"]
        if design is not None:
            if design.method is SensitivityMethod.MORRIS:
                allowed_properties |= MORRIS_CONFIRMATION_KEYWORDS
            else:
                allowed_properties |= {"workers"}
        for statement in task.body:
            if not isinstance(statement, StatementNode) or len(statement.tokens) < 3:
                continue
            if statement.tokens[1].text != "=":
                continue
            name = statement.tokens[0].text
            if name not in allowed_properties:
                self._problem(
                    "CHECK008",
                    f"unsupported sensitivity setting {name!r}",
                    statement.span,
                )
                continue
            if name not in {"bootstrap_resamples", "confidence_level"}:
                continue
            result = parse_expression(statement.tokens[2:])
            self.diagnostics.extend(result.diagnostics)
            value = result.value
            error = None
            if not isinstance(value, NumberIR) or value.unit is not None:
                error = f"{name} must be a unitless numeric literal"
            elif name == "bootstrap_resamples" and (
                not isfinite(value.value) or not value.value.is_integer()
            ):
                error = "bootstrap_resamples must be an integer of at least two"
            else:
                try:
                    if name == "bootstrap_resamples":
                        SensitivityUncertaintySettings(
                            bootstrap_resamples=int(value.value)
                        )
                    else:
                        SensitivityUncertaintySettings(confidence_level=value.value)
                except ValueError as exc:
                    error = str(exc)
            if error is not None:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK017",
                        severity=DiagnosticSeverity.ERROR,
                        message=error,
                        span=statement.span,
                    )
                )
        if design is not None:
            self._check_sensitivity_design_values(design, task.span)
            if design.method is SensitivityMethod.SOBOL:
                read_sobol_replication(task, design, self.diagnostics)
            read_morris_confirmation(task, self.diagnostics, method=design.method)

        parameters = _first_child_block(task, "parameters")
        old_bounds = _first_child_block(task, "vary")
        if old_bounds is not None:
            self._problem(
                "CHECK056",
                "sensitivity requires parameters { name = [lower, upper] }",
                _block_header_span(old_bounds),
            )
        metrics = _first_child_block(task, "metrics")
        if parameters is None and old_bounds is None:
            self._problem(
                "CHECK009",
                "sensitivity task must declare a parameters block",
                task.span,
            )
        elif parameters is not None:
            if not _block_has_statements(parameters):
                self._problem(
                    "CHECK093",
                    "sensitivity parameters block must contain at least one parameter",
                    parameters.span,
                )
            else:
                self._check_sensitivity_parameters(parameters, symbols)
        read_sensitivity_groups(
            task,
            tuple(
                item.tokens[0].text
                for item in parameters.body
                if isinstance(item, StatementNode) and item.tokens
            )
            if parameters is not None
            else (),
            self.diagnostics,
        )
        if metrics is None:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK010",
                    severity=DiagnosticSeverity.ERROR,
                    message="sensitivity task must declare a metrics block",
                    span=task.span,
                )
            )
        elif not _block_has_statements(metrics):
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK093",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        "sensitivity metrics block must contain at least one metric"
                    ),
                    span=metrics.span,
                )
            )
        else:
            self._check_metrics(metrics, symbols, context="sensitivity")
        self._check_task_readout(task, symbols)

    def _check_sensitivity_design_values(
        self, design: SensitivityDesignSyntax, task_span: SourceSpan
    ) -> None:
        settings = design.settings
        count_key = design.sample_count_key
        count = settings.get(count_key)
        samples = None if count is None else parse_expression(count.tokens[2:]).value
        if count is not None:
            if (
                isinstance(samples, NumberIR)
                and samples.unit is None
                and isfinite(samples.value)
                and samples.value <= 0
            ):
                self._problem(
                    "CHECK017",
                    f"{count_key} must be greater than zero, got {samples.value!r}",
                    samples.span or count.span,
                )
            else:
                self._check_integer(samples, count_key, count.span)

        seed = settings.get("seed")
        if seed is not None:
            self._check_forward_seed(seed)

        boolean_name = (
            "second_order"
            if design.method is SensitivityMethod.SOBOL
            else "local_optimization"
        )
        boolean_statement = settings.get(boolean_name)
        boolean_value = None
        if boolean_statement is not None:
            parsed = parse_expression(boolean_statement.tokens[2:])
            self.diagnostics.extend(parsed.diagnostics)
            expression = parsed.value
            if isinstance(expression, NameIR) and expression.parts in (
                ("true",),
                ("false",),
            ):
                boolean_value = expression.parts == ("true",)
            else:
                self._problem(
                    "CHECK017",
                    f"{design.method} {boolean_name} must be true or false",
                    boolean_statement.span,
                )
        if design.method is SensitivityMethod.SOBOL:
            return

        morris_defaults = MorrisDesignSettings()
        levels = morris_defaults.num_levels
        optimal = morris_defaults.optimal_trajectories
        valid = boolean_statement is None or boolean_value is not None
        for name in ("levels", "optimal_trajectories"):
            statement = settings.get(name)
            if statement is None:
                continue
            parsed = parse_expression(statement.tokens[2:])
            self.diagnostics.extend(parsed.diagnostics)
            expression = parsed.value
            if (
                not isinstance(expression, NumberIR)
                or expression.unit is not None
                or not isfinite(expression.value)
                or not expression.value.is_integer()
            ):
                self._problem(
                    "CHECK017",
                    f"Morris {name} must be a unitless integer literal",
                    statement.span,
                )
                valid = False
            elif name == "levels":
                levels = int(expression.value)
            else:
                optimal = int(expression.value)
        if (
            valid
            and isinstance(samples, NumberIR)
            and samples.unit is None
            and isfinite(samples.value)
            and samples.value.is_integer()
        ):
            try:
                MorrisDesignSettings(
                    levels,
                    optimal,
                    morris_defaults.local_optimization
                    if boolean_value is None
                    else boolean_value,
                ).selection(int(samples.value))
            except ValueError as exc:
                self._problem(
                    "CHECK017", str(exc).replace("num_levels", "levels"), task_span
                )

    def _check_montecarlo_task(
        self,
        task: BlockNode,
        model_symbols: dict[str, _ModelSymbols],
    ) -> None:
        model_name = header_model_name(task)
        if model_name is None or model_name not in model_symbols:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK053",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        "montecarlo task must use `montecarlo <name> for <model>` "
                        "with a declared model"
                    ),
                    span=task.span,
                    suggested_fixes=_target_suggestion(
                        model_name or "", set(model_symbols)
                    ),
                )
            )
            return
        symbols = model_symbols[model_name]

        samples_statement = _find_property_statement(task, "samples")
        if samples_statement is None:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK054",
                    severity=DiagnosticSeverity.ERROR,
                    message="montecarlo task must declare `samples = <count>`",
                    span=task.span,
                )
            )
        else:
            self._check_montecarlo_samples(samples_statement, task)

        vary = _first_child_block(task, "vary")
        metrics = _first_child_block(task, "metrics")
        if vary is None:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK055",
                    severity=DiagnosticSeverity.ERROR,
                    message="montecarlo task must declare a vary block",
                    span=task.span,
                )
            )
        elif not _block_has_statements(vary):
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK093",
                    severity=DiagnosticSeverity.ERROR,
                    message="montecarlo vary block must contain at least one parameter",
                    span=vary.span,
                )
            )
        else:
            self._check_montecarlo_vary(vary, symbols)
        if metrics is None:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK055",
                    severity=DiagnosticSeverity.ERROR,
                    message="montecarlo task must declare a metrics block",
                    span=task.span,
                )
            )
        elif not _block_has_statements(metrics):
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK093",
                    severity=DiagnosticSeverity.ERROR,
                    message="montecarlo metrics block must contain at least one metric",
                    span=metrics.span,
                )
            )
        else:
            self._check_metrics(metrics, symbols, context="montecarlo")
        self._check_task_readout(task, symbols)

    def _check_montecarlo_samples(
        self,
        statement: StatementNode,
        task: BlockNode,
    ) -> None:
        # `samples` is the draw count: it must be a bare positive integer
        # literal. A dimensioned (`5 [h]`), fractional (`2.5`), signed
        # (`-1`), or compound (`10 + 10`) value is otherwise silently
        # truncated or dropped by the builder, so reject it here.
        expression = parse_expression(statement.tokens[2:]).value
        span = getattr(expression, "span", None) or statement.span or task.span
        if not isinstance(expression, NumberIR):
            message = "montecarlo samples must be a positive integer literal"
        elif expression.unit is not None:
            message = (
                "montecarlo samples must be a dimensionless positive integer, "
                f"got a value with unit [{expression.unit}]"
            )
        elif not float(expression.value).is_integer():
            message = (
                f"montecarlo samples must be a whole number, got {expression.value!r}"
            )
        elif not is_integer_at_least(expression.value, 1):
            message = (
                "montecarlo samples must be greater than zero, got "
                f"{expression.value!r}"
            )
        else:
            return
        self.diagnostics.append(
            Diagnostic(
                code="CHECK054",
                severity=DiagnosticSeverity.ERROR,
                message=message,
                span=span,
            )
        )

    def _check_distribution_arguments(
        self,
        distribution: str,
        call: FunctionCallIR,
        item: StatementNode,
        parameter_name: str,
        symbols: _ModelSymbols,
    ) -> None:
        # Reject a distribution call whose arguments don't match its
        # signature so sampling never fails with a bare IndexError/KeyError.
        provided_named = set(call.named_arguments)
        problems: list[str] = []
        if call.arguments:
            problems.append(
                f"expects 0 positional argument(s), got {len(call.arguments)}"
            )
        if distribution in {"lognormal", "trunclognormal"}:
            # Either keyword pair is valid, but exactly one, and no positionals.
            keyword_error = lognormal_keyword_error(
                provided_named, truncated=distribution == "trunclognormal"
            )
            if keyword_error is not None:
                problems.append(keyword_error)
        else:
            schema = FORWARD_DISTRIBUTIONS.get(distribution)
            if schema is None:
                return
            required = schema.required
            missing = sorted(required - provided_named)
            unexpected = sorted(provided_named - required - schema.optional)
            if missing:
                problems.append(f"missing argument(s): {', '.join(missing)}")
            if unexpected:
                problems.append(f"unexpected argument(s): {', '.join(unexpected)}")
        if problems:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK064",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        f"montecarlo distribution '{distribution}' "
                        f"{'; '.join(problems)}"
                    ),
                    span=item.span,
                )
            )
            return

        checker = DimensionChecker(
            _dimension_symbols(symbols, self.unit_system), self.unit_system
        )
        parameter_unit = symbols.value_units.get(parameter_name)
        if parameter_unit is None:
            return
        for label, argument in call.named_arguments.items():
            expected = distribution_argument_unit(
                distribution, label, parameter_unit, self.unit_system
            )
            assert expected is not None  # The target parameter has a declared unit.
            result = checker.infer(argument)
            self.diagnostics.extend(result.diagnostics)
            if result.status is DimensionStatus.INVALID:
                continue
            compatibility = checker.require_compatible(
                result.unit,
                expected,
                span_message=(
                    f"montecarlo {distribution} argument {label!r} for "
                    f"parameter '{parameter_name}' has wrong dimension"
                ),
                span_expression=argument,
            )
            self.diagnostics.extend(compatibility)

    def _check_metric_time_nonnegative(
        self,
        expression: ExpressionIR,
        item: StatementNode,
    ) -> None:
        # A metric time given as a negative literal (`at -1 [h]`) can never be
        # solved to; time zero is valid (the initial state) and handled at
        # runtime.
        value: float | None = None
        if isinstance(expression, NumberIR):
            value = expression.value
        elif isinstance(expression, UnaryOpIR) and isinstance(
            expression.operand, NumberIR
        ):
            sign = -1.0 if expression.operator is UnaryOperator.MINUS else 1.0
            value = sign * expression.operand.value
        if value is not None and value < 0:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK065",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"metric time must be non-negative, got {value!r}",
                    span=item.span,
                )
            )

    def _check_montecarlo_vary(
        self,
        vary: BlockNode,
        symbols: _ModelSymbols,
        *,
        sequential: bool = False,
    ) -> None:
        seen: dict[str, StatementNode] = {}
        entries: list[tuple[str, StatementNode, FunctionCallIR]] = []
        for item in vary.body:
            if not isinstance(item, StatementNode) or not item.tokens:
                self._problem(
                    "CHECK056",
                    "vary entries must be `parameter ~ distribution(...)`",
                    item.span,
                )
                continue
            tokens = tuple(token for token in item.tokens if token.text.strip())
            tilde = next(
                (i for i, token in enumerate(tokens) if token.kind is TokenKind.TILDE),
                None,
            )
            if tilde != 1:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK056",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            "montecarlo vary entries must be "
                            "`parameter ~ distribution(...)`"
                        ),
                        span=item.span,
                    )
                )
                continue
            name = tokens[0].text
            if name in seen:
                self._duplicate_name(name, "montecarlo vary parameter", item)
            else:
                seen[name] = item
            if name not in symbols.parameters:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK005",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"montecarlo parameter '{name}' is not a model parameter"
                        ),
                        span=item.span,
                        suggested_fixes=_target_suggestion(
                            name, set(symbols.parameters)
                        ),
                    )
                )
            call = parse_expression(tokens[tilde + 1 :]).value
            distribution = call.name if isinstance(call, FunctionCallIR) else None
            if distribution not in FORWARD_DISTRIBUTIONS:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK056",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"montecarlo distribution must be one of "
                            f"{', '.join(sorted(FORWARD_DISTRIBUTIONS))}"
                        ),
                        span=item.span,
                    )
                )
            elif isinstance(call, FunctionCallIR):
                entries.append((name, item, call))

        varied_names = set(seen)
        model_parameters = set(symbols.parameters)
        dependency_graph: dict[str, set[str]] = {name: set() for name in varied_names}
        for name, item, call in entries:
            dependencies = set().union(
                *(expression_dependencies(argument) for argument in call.arguments),
                *(
                    expression_dependencies(argument)
                    for argument in call.named_arguments.values()
                ),
            )
            unknown = dependencies - model_parameters
            for dependency in sorted(unknown):
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK005",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"montecarlo distribution for '{name}' references "
                            f"unknown name '{dependency}'"
                        ),
                        span=item.span,
                        suggested_fixes=_target_suggestion(
                            dependency, model_parameters
                        ),
                    )
                )
            if not unknown:
                self._check_distribution_arguments(call.name, call, item, name, symbols)
            dependency_graph.setdefault(name, set()).update(dependencies & varied_names)

        # Ensemble draws are ordered updates of an existing parameter row;
        # a self-reference reads that row's current value, not a DAG cycle.
        if sequential:
            return
        _, cycles = topological_sort(dependency_graph)
        for cycle in cycles:
            first = seen.get(cycle.nodes[0])
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK006",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        "montecarlo vary dependency cycle detected: "
                        + " -> ".join(cycle.nodes)
                    ),
                    span=first.span if first is not None else vary.span,
                )
            )

    def _check_estimation_task(
        self,
        task: BlockNode,
        model_symbols: dict[str, _ModelSymbols],
        estimation_used_names: dict[str, set[str]],
    ) -> None:
        from kinedym.estimation_validation import (
            integration_solver_options,
            sampler_arguments,
        )

        model_name = header_model_name(task)
        if model_name is None:
            self.diagnostics.append(
                Diagnostic(
                    "CHECK066",
                    DiagnosticSeverity.ERROR,
                    "estimation task must use `estimation <name> for <model>`",
                    task.span,
                )
            )
            return
        symbols = model_symbols.get(model_name)
        if symbols is None:
            self.diagnostics.append(
                Diagnostic(
                    "CHECK066",
                    DiagnosticSeverity.ERROR,
                    f"estimation task references unknown model '{model_name}'",
                    task.span,
                    suggested_fixes=_target_suggestion(model_name, set(model_symbols)),
                )
            )
            return
        used_names = estimation_used_names.setdefault(model_name, set())
        inference_symbols = self._latent_symbols(task, symbols)
        data = _find_property_statement(task, "data")
        data_block = _first_child_block(task, "data")
        sampler = _find_property_statement(task, "sampler")
        declared_sampler_name = "nuts"
        hierarchical = _first_child_block(task, "hierarchical")
        hierarchy = (
            read_hierarchy(hierarchical, self.diagnostics)
            if hierarchical is not None
            else None
        )
        self._check_hierarchy_coordinates(task, hierarchical)
        sources: list[DataSourceDeclaration] = []
        self._check_duplicate_child_blocks(task, {"data"})
        if data is not None or data_block is None:
            self._problem(
                "CHECK067",
                'estimation requires data { source "path" { ... } }',
                data.span if data is not None else task.span,
            )
        if data_block is not None:
            for item in data_block.body:
                if (
                    isinstance(item, BlockNode)
                    and (source := parse_data_source(item)) is not None
                ):
                    sources.append(source)
                    used_names.update(
                        observation.name for observation in source.observations
                    )
                    self._check_estimation_source(
                        source,
                        symbols,
                        hierarchy.data_levels if hierarchy else (),
                        item.span,
                    )
            if (
                len(sources) > 1
                and hierarchical is None
                and not any(source.groups for source in sources)
            ):
                self._problem(
                    "CHECK099",
                    "flat estimation supports one data source; use a single "
                    "source or add a hierarchical block for multiple sources",
                    data_block.span,
                )
        if sampler is None:
            self.diagnostics.append(
                Diagnostic(
                    "CHECK039",
                    DiagnosticSeverity.ERROR,
                    "estimation task must declare `sampler = ...`",
                    task.span,
                )
            )
        else:
            call = parse_call_statement(sampler, self.diagnostics)
            if call is None or call.name.lower() not in {
                "nuts",
                "hmc",
                "random_hmc",
                "random_walk",
                "demetropolisz",
            }:
                self._problem(
                    "CHECK040",
                    "sampler must be nuts(...), hmc(...), random_hmc(...), "
                    "random_walk(...), or demetropolisz(...) for DSL estimation",
                    sampler.span if call is None else call.span or sampler.span,
                )
            else:
                declared_sampler_name = call.name.lower()
                try:
                    if call.arguments:
                        raise ValueError("sampler options must be named")
                    sampler_arguments(call.named_arguments, declared_sampler_name)
                    seed = call.named_arguments.get("seed")
                    if (
                        seed is not None
                        and exact_seed_literal(seed, sampler.tokens) is None
                    ):
                        raise ValueError("sampler seed must be exact as written")
                except ValueError as error:
                    self._problem("CHECK085", str(error), sampler.span)
        integration = _find_property_statement(task, "integration")
        integration_max_step: ExpressionIR | None = None
        integration_span = task.span
        if integration is not None:
            call = parse_call_statement(integration, self.diagnostics)
            if call is None:
                self._problem(
                    "CHECK086",
                    "integration must be lsoda(...), scipy(...), or auto(...)",
                    integration.span,
                )
            else:
                integration_max_step = call.named_arguments.get("max_step")
                integration_span = integration.span
                try:
                    integration_solver_options(
                        EstimationIntegrationIR(
                            backend=call.name.lower(),
                            arguments=call.arguments,
                            options=call.named_arguments,
                            span=call.span,
                        ),
                        sampler=declared_sampler_name,
                    )
                except ValueError as error:
                    self._problem("CHECK086", str(error), integration.span)
        if symbols.has_root_events:
            missing_max_step = integration_max_step is None
            if isinstance(integration_max_step, NumberIR):
                missing_max_step = (
                    not isfinite(integration_max_step.value)
                    or integration_max_step.value <= 0.0
                )
            if missing_max_step:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK111",
                        severity=DiagnosticSeverity.WARNING,
                        message=(
                            "root-event estimation requires a finite integration "
                            "max_step so event detection can resolve the fastest "
                            "guard variation"
                        ),
                        span=integration_span,
                    )
                )
        if hierarchy is not None:
            self._check_hierarchical_block(hierarchy, inference_symbols, used_names)
        # Reject inert `hierarchical over` syntax rather than allowing it to
        # look like a working one-level hierarchy declaration.
        for item in task.body:
            if (
                isinstance(item, StatementNode)
                and len(item.tokens) >= 3
                and item.tokens[0].text == "hierarchical"
                and item.tokens[1].text == "over"
            ):
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK096",
                        DiagnosticSeverity.ERROR,
                        "`hierarchical over <column>` is currently inert — "
                        "it records metadata but does not enable partial pooling; "
                        "use `nested` inside the hierarchical block instead",
                        item.span,
                    )
                )
                break
        self._check_covariates(task, symbols, used_names)
        self._check_estimation_noise(task, symbols, sources, used_names)
        self._check_estimation_noise(
            task, symbols, sources, used_names, "noise_proportional"
        )
        self._check_sampled_output_noise(task, symbols, sources, used_names)
        self._check_estimation_error_model(task)
        group_only = self._explicit_hierarchy_parameters(hierarchical)
        priors = _first_child_block(task, "priors")
        if priors is None and not group_only:
            self.diagnostics.append(
                Diagnostic(
                    "CHECK042",
                    DiagnosticSeverity.ERROR,
                    "estimation task must declare a priors block",
                    task.span,
                )
            )
            return
        if priors is not None and not _block_has_statements(priors) and not group_only:
            self.diagnostics.append(
                Diagnostic(
                    "CHECK093",
                    DiagnosticSeverity.ERROR,
                    "estimation priors block must contain at least one prior",
                    priors.span,
                )
            )
            return
        seen_priors: dict[str, StatementNode] = {}
        for item in () if priors is None else priors.body:
            if not isinstance(item, StatementNode):
                self._problem(
                    "CHECK043",
                    "prior must use `parameter ~ distribution(...)`",
                    item.span,
                )
                continue
            declaration = parse_prior_declaration(item)
            if declaration is None:
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK043",
                        DiagnosticSeverity.ERROR,
                        "prior must use `parameter ~ distribution(...)`",
                        item.span,
                    )
                )
                continue
            parameter = declaration.parameter
            used_names.add(parameter)
            used_names.update(expression_dependencies(declaration.distribution))
            if parameter in seen_priors:
                self._duplicate_name(parameter, "estimation prior", item)
            else:
                seen_priors[parameter] = item
            if parameter not in inference_symbols.parameters:
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK005",
                        DiagnosticSeverity.ERROR,
                        f"estimation prior '{parameter}' is not a model "
                        "or declared latent parameter",
                        item.span,
                        suggested_fixes=_target_suggestion(
                            parameter, set(inference_symbols.parameters)
                        ),
                    )
                )
            self._check_estimation_prior_call(
                declaration.distribution,
                "CHECK044",
                item.span,
                parameter_unit=inference_symbols.value_units.get(parameter),
                context=self._prior_expression_context(task, symbols),
            )
        for name in inference_symbols.parameters.keys() - symbols.parameters.keys():
            if name not in seen_priors and name not in group_only:
                self._problem(
                    "CHECK101",
                    f"latent parameter {name!r} has no prior "
                    "declared in the priors block",
                    inference_symbols.parameters[name].span,
                )
        if hierarchical is not None:
            for parameter, span in self._hierarchical_parameter_spans(
                hierarchical
            ).items():
                if parameter not in seen_priors and parameter not in group_only:
                    self.diagnostics.append(
                        Diagnostic(
                            "CHECK101",
                            DiagnosticSeverity.ERROR,
                            f"hierarchical parameter '{parameter}' has no "
                            "population prior declared in the priors block",
                            span or hierarchical.span,
                        )
                    )

    @staticmethod
    def _explicit_hierarchy_parameters(hierarchical: BlockNode | None) -> set[str]:
        if hierarchical is None:
            return set()
        return {
            item.header[0].text
            for item in hierarchical.body
            if isinstance(item, BlockNode)
            and item.header
            and item.body
            and all(
                isinstance(row, StatementNode)
                and len(row.tokens) >= 3
                and row.tokens[1].kind is TokenKind.TILDE
                for row in item.body
            )
        }

    def _latent_symbols(self, task: BlockNode, symbols: _ModelSymbols) -> _ModelSymbols:
        from kinedym.parser.latent import parse_latent_declaration

        latent = _first_child_block(task, "latent")
        if latent is None:
            return symbols
        self._check_duplicate_child_blocks(task, {"latent"})
        result = replace(
            symbols,
            parameters=dict(symbols.parameters),
            value_units=dict(symbols.value_units),
        )
        occupied = (
            set(symbols.parameters)
            | set(symbols.derived)
            | set(symbols.state_units)
            | set(symbols.compartments)
        )
        if len(latent.header) != 1:
            self._problem(
                "CHECK103", "latent block header must be `latent { ... }`", latent.span
            )
        for item in latent.body:
            try:
                if not isinstance(item, StatementNode):
                    raise ValueError("latent declarations cannot contain nested blocks")
                declaration = parse_latent_declaration(item)
                if declaration.name in occupied:
                    raise ValueError(
                        f"latent parameter {declaration.name!r} "
                        "duplicates an existing name"
                    )
                if not declaration.unit:
                    raise ValueError("latent parameters require an explicit unit")
                unit = self.unit_system.parse(declaration.unit)
                occupied.add(declaration.name)
                result.parameters[declaration.name] = item
                result.value_units[declaration.name] = unit
            except ValueError as error:
                self._problem("CHECK103", str(error), item.span)
        return result

    def _prior_expression_context(
        self, task: BlockNode, symbols: _ModelSymbols
    ) -> PriorExpressionContext:
        excluded = self._fitted_parameter_names(task)
        covariates = _first_child_block(task, "covariates")
        if covariates is not None:
            for item in covariates.body:
                tokens = item.tokens if isinstance(item, StatementNode) else item.header
                if tokens:
                    excluded.add(tokens[0].text)
        parameters = {}
        for name, statement in symbols.parameters.items():
            expression = parse_expression(assignment_rhs_tokens(statement)).value
            if expression is not None:
                unit = symbols.value_units.get(name)
                parameters[name] = ParameterIR(
                    name, expression, None if unit is None else unit.canonical
                )
        return PriorExpressionContext(parameters, frozenset(excluded))

    def _check_estimation_prior_call(
        self,
        call: FunctionCallIR,
        code: str,
        span: SourceSpan | None,
        *,
        parameter_unit: Unit | None = None,
        allow_real_support: bool = True,
        context: PriorExpressionContext | None = None,
    ) -> None:
        from kinedym.estimation_validation import (
            estimation_prior_parameters,
            estimation_prior_support,
        )

        try:
            parameters = estimation_prior_parameters(
                call.name,
                call.arguments,
                call.named_arguments,
                parameter_unit=parameter_unit,
                unit_system=self.unit_system,
                context=context,
            )
            if (
                not allow_real_support
                and estimation_prior_support(
                    call.name, call.named_arguments, parameters=parameters
                )
                == "real"
            ):
                raise ValueError(
                    "this hierarchical or scale parameter requires positive "
                    "prior support; use an intrinsically positive family "
                    "or truncnormal with a nonnegative lower bound"
                )
        except ValueError as error:
            self._problem(code, str(error), getattr(error, "span", None) or span)

    def _check_estimation_source(
        self,
        source: DataSourceDeclaration,
        symbols: _ModelSymbols,
        hierarchy_levels: tuple[str, ...],
        span: SourceSpan,
    ) -> None:
        self._check_estimation_time_unit(source.time_unit, span)
        for observation in source.observations:
            self._check_observed_output(
                observation.name,
                symbols,
                observation.span or span,
                source_path=source.path,
            )
            if observation.unit is not None:
                self._check_observation_unit(
                    observation.name, observation.unit, symbols, observation.span
                )
            if observation.likelihood is not None:
                self._check_output_likelihood_override(
                    observation.likelihood, observation.name
                )
        if not source.observations:
            self._problem(
                "CHECK086",
                "each data source must declare at least one observation mapping"
                f" in data source {source.path!r}",
                span,
            )
        mapped = {binding.name for binding in source.groups}
        missing = [level for level in hierarchy_levels if level not in mapped]
        if missing:
            self._problem(
                "CHECK086",
                f"data source {source.path!r} is missing id bindings for "
                "hierarchical level(s): " + ", ".join(missing),
                span,
            )

    def _check_output_likelihood_override(
        self, likelihood: BlockNode, output: str
    ) -> None:
        """Check the currently executable subset of a per-output likelihood.

        Error families and noise settings are dispatched independently for each
        observed output. Bindings to existing sampled parameters also receive
        task-scope and unit checks in _check_sampled_output_noise.
        """
        seen: set[str] = set()
        for item in likelihood.body:
            if not isinstance(item, StatementNode):
                self._problem(
                    "CHECK060",
                    "per-output likelihood settings must be statements",
                    item.span,
                )
                continue
            error = parse_error_declaration(item)
            if error is not None:
                if "error" in seen:
                    self._problem(
                        "CHECK060",
                        "an output likelihood may declare `error` only once",
                        item.span,
                    )
                    continue
                seen.add("error")
                name = (error.name or "").lower()
                if name not in {kind.value for kind in ErrorModelKind}:
                    allowed = ", ".join(sorted(kind.value for kind in ErrorModelKind))
                    self._problem(
                        "CHECK059",
                        f"error model must be one of {allowed}",
                        item.span,
                    )
                    continue
                if name == "binomial" and error.trials_column is None:
                    self._problem(
                        "CHECK060",
                        'a `binomial` output likelihood needs `trials = "<column>"`',
                        item.span,
                    )
                if name != "binomial" and error.trials_column is not None:
                    self._problem(
                        "CHECK060",
                        "`trials =` only applies to a `binomial` error model",
                        item.span,
                    )
                continue
            noise_declaration = parse_noise_declaration(item)
            proportional_declaration = parse_noise_declaration(
                item, keyword="noise_proportional"
            )
            if noise_declaration is not None or proportional_declaration is not None:
                name = (
                    "noise" if noise_declaration is not None else "noise_proportional"
                )
                if name in seen:
                    self._problem(
                        "CHECK060",
                        f"an output likelihood may declare `{name}` only once",
                        item.span,
                    )
                seen.add(name)
                continue
            self._problem(
                "CHECK060",
                "expected error, noise, or noise_proportional for an output likelihood",
                item.span,
            )

    def _check_observed_output(
        self,
        output: str,
        symbols: _ModelSymbols,
        span: SourceSpan | None,
        *,
        source_path: str | None = None,
    ) -> None:
        observable = self._observable_names(symbols)
        if output not in observable:
            source_label = f" in data source {source_path!r}" if source_path else ""
            self.diagnostics.append(
                Diagnostic(
                    "CHECK086",
                    DiagnosticSeverity.ERROR,
                    f"observation mapping references unknown model output {output!r}"
                    + source_label,
                    span,
                    suggested_fixes=_target_suggestion(output, observable),
                )
            )

    def _observable_names(self, symbols: _ModelSymbols) -> frozenset[str]:
        return _known_expression_names(symbols, self.unit_system).difference(
            symbols.parameters, {"t"}
        )

    def _check_observation_unit(
        self,
        output: str,
        unit_text: str,
        symbols: _ModelSymbols,
        span: SourceSpan | None,
    ) -> None:
        try:
            source_unit = self.unit_system.parse(unit_text)
        except UnitError as error:
            self._problem(
                "CHECK086",
                f"observation column unit is invalid: {error}",
                span,
            )
            return
        target_unit = symbols.state_units.get(output) or symbols.value_units.get(output)
        if target_unit is not None and not self.unit_system.compatible(
            source_unit, target_unit
        ):
            self._problem(
                "CHECK086",
                f"observation column unit [{unit_text}] is incompatible with "
                f"output {output!r} [{target_unit.text}]",
                span,
            )

    def _check_hierarchy_coordinates(
        self, task: BlockNode, hierarchical: BlockNode | None
    ) -> None:
        """Syntax and selectors of `coordinates { }`."""
        from kinedym.hierarchy_coordinates import (
            hierarchy_block_levels,
            resolve_hierarchy_coordinates,
        )
        from kinedym.parser.hierarchy_coordinates import parse_coordinate_entry

        coordinates = _first_child_block(task, "coordinates")
        if coordinates is None:
            return
        self._check_duplicate_child_blocks(task, {"coordinates"})
        if len(coordinates.header) != 1:
            self._problem(
                "CHECK113",
                "coordinates block header must be `coordinates { ... }`",
                coordinates.span,
            )
        if hierarchical is None:
            self._problem(
                "CHECK113",
                "coordinates { } selects hierarchy sampling coordinates and "
                "requires a hierarchical { } block",
                coordinates.span,
            )
        entries = []
        for item in coordinates.body:
            if not isinstance(item, StatementNode):
                self._problem(
                    "CHECK113",
                    "coordinates entries cannot contain nested blocks",
                    item.span,
                )
                continue
            try:
                entries.append(parse_coordinate_entry(item))
            except ValueError as error:
                self._problem("CHECK113", str(error), item.span)
        if hierarchical is not None:
            _, problems = resolve_hierarchy_coordinates(
                entries, hierarchy_block_levels(hierarchical)
            )
            for problem in problems:
                self._problem("CHECK113", problem.message, problem.entry.span)

    def _check_estimation_time_unit(
        self, unit_text: str | None, span: SourceSpan | None
    ) -> None:
        """Check the optional `[unit]` on a source time column.

        The typed source declaration supplies the unit text. It must parse and
        be dimensionally compatible with a time unit; otherwise the source
        cannot be converted into the model's time unit at load.
        """
        if unit_text is None:
            return
        try:
            parsed = self.unit_system.parse(unit_text)
        except UnitError as error:
            self.diagnostics.append(
                Diagnostic(
                    "CHECK049",
                    DiagnosticSeverity.ERROR,
                    f"data source time unit is invalid: {error}",
                    span,
                )
            )
            return
        if not self.unit_system.compatible(parsed, "h"):
            self.diagnostics.append(
                Diagnostic(
                    "CHECK049",
                    DiagnosticSeverity.ERROR,
                    f"data source time unit [{unit_text}] is not a time unit; the "
                    "time column must be dimensionally compatible with the model's "
                    "time dimension",
                    span,
                )
            )

    def _check_estimation_error_model(self, task: BlockNode) -> None:
        """Check how the likelihood's error model uses its noise settings."""
        kinds = {kind.value for kind in ErrorModelKind}
        error_statement: StatementNode | None = None
        from kinedym.parser.error_model import parse_error_declaration

        for item in likelihood_statements(task):
            declaration = parse_error_declaration(item)
            if declaration is None:
                continue
            error_statement = item
            name = declaration.name or ""
            trials = declaration.trials_column
            if name.lower() not in kinds:
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK059",
                        DiagnosticSeverity.ERROR,
                        f"error model must be one of {', '.join(sorted(kinds))}",
                        item.span,
                    )
                )
                return
            kind = name.lower()
            if kind == "binomial" and trials is None:
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK060",
                        DiagnosticSeverity.ERROR,
                        'a `binomial` error model needs `trials = "<column>"`',
                        item.span,
                    )
                )
            if kind != "binomial" and trials is not None:
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK060",
                        DiagnosticSeverity.ERROR,
                        "`trials =` only applies to a `binomial` error model",
                        item.span,
                    )
                )
            has_noise = _first_statement_named(task, "noise") is not None
            if kind in {"binomial", "bernoulli", "poisson"} and has_noise:
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK060",
                        DiagnosticSeverity.ERROR,
                        f"a `{kind}` error model has no scale; remove `noise`",
                        item.span,
                    )
                )
        has_noise_prop = _first_statement_named(task, "noise_proportional") is not None
        if has_noise_prop and (
            error_statement is None or "combined" not in error_statement.text.lower()
        ):
            self.diagnostics.append(
                Diagnostic(
                    "CHECK060",
                    DiagnosticSeverity.ERROR,
                    "`noise_proportional` requires `error = combined`",
                    (error_statement or task).span,
                )
            )

    def _estimation_noise_unit(
        self,
        task: BlockNode,
        symbols: _ModelSymbols,
        sources: list[DataSourceDeclaration],
        keyword: str,
    ) -> Unit | None:
        error_kind = ErrorModelKind.NORMAL
        error_statement = _first_statement_named(task, "error")
        if error_statement is not None:
            tokens = tuple(
                token for token in error_statement.tokens if token.text.strip()
            )
            value = parse_expression(tokens[2:]).value if len(tokens) >= 3 else None
            name = (
                value.name
                if isinstance(value, FunctionCallIR)
                else value.parts[0]
                if isinstance(value, NameIR) and value.parts
                else "normal"
            )
            if name.lower() in {kind.value for kind in ErrorModelKind}:
                error_kind = ErrorModelKind(name.lower())
        if keyword == "noise_proportional" or error_kind in {
            ErrorModelKind.LOGNORMAL,
            ErrorModelKind.PROPORTIONAL,
        }:
            return self.unit_system.parse("unitless")

        units: list[Unit] = []
        for source in sources:
            for observation in source.observations:
                if observation.likelihood is not None:
                    continue
                output = observation.name
                unit = symbols.state_units.get(output) or symbols.value_units.get(
                    output
                )
                if unit is not None:
                    units.append(unit)
        if len({unit.text for unit in units}) > 1:
            self._problem(
                "CHECK050",
                "a shared additive noise model requires observed outputs with the "
                "same model unit",
                task.span,
            )
        return units[0] if units else None

    def _check_sampled_output_noise(
        self,
        task: BlockNode,
        symbols: _ModelSymbols,
        sources: list[DataSourceDeclaration],
        used_names: set[str],
    ) -> None:
        from kinedym.parser.likelihood import parse_likelihood_override
        from kinedym.sampled_noise import sampled_noise

        fitted = self._fitted_parameter_names(task)
        inherited_kind = ErrorModelKind.NORMAL
        for statement in likelihood_statements(task):
            error_declaration = parse_error_declaration(statement)
            if error_declaration is not None and error_declaration.name in {
                kind.value for kind in ErrorModelKind
            }:
                inherited_kind = ErrorModelKind(error_declaration.name)
        for source in sources:
            for declaration in source.observations:
                if declaration.likelihood is None:
                    continue
                likelihood = parse_likelihood_override(declaration.likelihood)
                for noise, proportional in (
                    (likelihood.noise, False),
                    (likelihood.noise_proportional, True),
                ):
                    if noise is None:
                        continue
                    for argument in (*noise.arguments, *noise.named_arguments.values()):
                        used_names.update(expression_dependencies(argument))
                    if noise.value is None:
                        continue
                    used_names.update(expression_dependencies(noise.value))
                    try:
                        linked = sampled_noise(noise.value)
                        if linked is None:
                            continue
                        if proportional:
                            raise ValueError(
                                "sampled noise requires Normal or lognormal error"
                            )
                        error = likelihood.error_model
                        kind = error.kind if error is not None else inherited_kind
                        if kind not in {
                            ErrorModelKind.NORMAL,
                            ErrorModelKind.LOGNORMAL,
                        }:
                            raise ValueError(
                                "sampled noise requires Normal or lognormal error"
                            )
                        if linked.source == "prediction":
                            if (
                                linked.parameter not in symbols.derived
                                and linked.parameter not in symbols.state_units
                            ):
                                raise ValueError(
                                    "prediction noise requires a model state "
                                    "or derived output"
                                )
                        elif (
                            linked.parameter not in fitted
                            or linked.parameter not in symbols.parameters
                        ):
                            raise ValueError(
                                "sampled noise requires a fitted model parameter"
                            )
                        target = (
                            self.unit_system.parse("unitless")
                            if kind == ErrorModelKind.LOGNORMAL
                            else symbols.state_units.get(declaration.name)
                            or symbols.value_units.get(declaration.name)
                        )
                        linked.with_units(
                            symbols.value_units.get(linked.parameter)
                            or symbols.state_units.get(linked.parameter),
                            target,
                            self.unit_system,
                        )
                    except ValueError as error_value:
                        self._problem("CHECK051", str(error_value), noise.span)

    def _check_estimation_noise(
        self,
        task: BlockNode,
        symbols: _ModelSymbols,
        sources: list[DataSourceDeclaration],
        used_names: set[str],
        keyword: str = "noise",
    ) -> None:
        """Validate an optional `noise` statement in the likelihood block.

        Sigma is estimated by default, so `noise` is optional; when present it
        either overrides the default prior (`noise ~ distribution(...)`) or
        fixes sigma to a positive constant (`noise = <value>`).
        """
        from kinedym.estimation_validation import (
            estimation_prior_parameters,
        )

        for item in likelihood_statements(task):
            declaration = parse_noise_declaration(item, keyword=keyword)
            if declaration is None:
                continue
            target_unit = self._estimation_noise_unit(task, symbols, sources, keyword)
            if declaration.distribution is not None:
                noise = declaration.distribution
                used_names.update(expression_dependencies(noise))
                self._check_estimation_prior_call(
                    noise,
                    "CHECK050",
                    item.span,
                    parameter_unit=target_unit,
                    context=self._prior_expression_context(task, symbols),
                    allow_real_support=False,
                )
                return
            if declaration.value is not None:
                value = declaration.value
                used_names.update(expression_dependencies(value))
                try:
                    fixed = estimation_prior_parameters(
                        "halfnormal",
                        (),
                        {"sd": value},
                        parameter_unit=target_unit,
                        context=self._prior_expression_context(task, symbols),
                        unit_system=self.unit_system,
                    )["sd"]
                except ValueError as error:
                    self._problem(
                        "CHECK051",
                        f"fixed noise value must be a positive number: {error}",
                        getattr(error, "span", None) or item.span,
                    )
                    return
                if fixed <= 0:
                    self.diagnostics.append(
                        Diagnostic(
                            "CHECK051",
                            DiagnosticSeverity.ERROR,
                            "fixed noise value must be a positive number",
                            item.span,
                        )
                    )
                return
            self.diagnostics.append(
                Diagnostic(
                    "CHECK050",
                    DiagnosticSeverity.ERROR,
                    "noise must use `noise ~ distribution(...)` or `noise = <value>`",
                    item.span,
                )
            )
            return

    def _check_hierarchical_block(
        self,
        hierarchy: HierarchyDeclaration,
        symbols: _ModelSymbols,
        used_names: set[str],
    ) -> None:
        from kinedym.conditional import references
        from kinedym.conditional_units import prepare_conditional_distribution

        seen_parameters: set[str] = set()
        for declaration in hierarchy.parameters:
            item = declaration.block
            parameter = item.header[0].text
            if parameter in seen_parameters:
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK048",
                        DiagnosticSeverity.ERROR,
                        f"duplicate hierarchical parameter {parameter!r}",
                        item.span,
                    )
                )
            seen_parameters.add(parameter)
            used_names.add(parameter)
            if parameter not in symbols.parameters:
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK005",
                        DiagnosticSeverity.ERROR,
                        f"hierarchical parameter '{parameter}' is not a "
                        "model parameter",
                        item.span,
                        suggested_fixes=_target_suggestion(
                            parameter, set(symbols.parameters)
                        ),
                    )
                )
            seen_levels: set[str] = set()
            for statement in item.body:
                if not isinstance(statement, StatementNode):
                    continue
                tokens = tuple(
                    token for token in statement.tokens if token.text.strip()
                )
                if tokens:
                    if tokens[0].text in seen_levels:
                        self.diagnostics.append(
                            Diagnostic(
                                "CHECK048",
                                DiagnosticSeverity.ERROR,
                                f"duplicate hierarchical level {tokens[0].text!r}",
                                statement.span,
                            )
                        )
                    seen_levels.add(tokens[0].text)
                if len(tokens) < 3 or tokens[1].kind is not TokenKind.TILDE:
                    self._problem(
                        "CHECK043",
                        "hierarchical level must use `level ~ distribution(...)` "
                        "for the child value; distributed_as and conditional_on "
                        "are no longer supported",
                        statement.span,
                    )
                    continue
                if tokens[0].text not in declaration.levels:
                    self._problem(
                        "CHECK047",
                        f"hierarchical level {tokens[0].text!r} "
                        "is not in the declared spine",
                        statement.span,
                    )
                    continue
                try:
                    call = parse_expression(tokens[2:]).value
                    if not isinstance(call, FunctionCallIR):
                        raise ValueError("child value requires a distribution call")
                    distribution = prepare_conditional_distribution(
                        call,
                        parameter=parameter,
                        parameter_units={
                            name: symbols.value_units.get(name)
                            for name in symbols.parameters
                        },
                        unit_system=self.unit_system,
                    )
                    for expression in distribution.parameters.values():
                        used_names.update(name for _, name, _ in references(expression))
                except ValueError as error:
                    self._problem(
                        "CHECK048",
                        str(error),
                        getattr(error, "span", None) or statement.span,
                    )

    def _check_covariates(
        self, task: BlockNode, symbols: _ModelSymbols, used_names: set[str]
    ) -> None:
        """Validate an optional ``covariates { }`` block.

        Each entry must bind a declared model parameter (``CHECK005``) that is
        not also fitted in ``priors { }`` / ``hierarchical { }`` (``CHECK062``)
        to either a ``= "column"`` string or a ``{ "label" = <value> }`` table
        (``CHECK063`` otherwise).
        """
        covariates = _first_child_block(task, "covariates")
        if covariates is None:
            return
        fitted = self._fitted_parameter_names(task)
        for item in covariates.body:
            if isinstance(item, StatementNode):
                tokens = tuple(token for token in item.tokens if token.text.strip())
                well_formed = (
                    len(tokens) >= 3
                    and tokens[1].kind is TokenKind.EQUAL
                    and tokens[2].kind is TokenKind.STRING
                )
                parameter = tokens[0].text if tokens else ""
                span = item.span
            else:
                header = tuple(token for token in item.header if token.text.strip())
                parameter = header[0].text if header else ""
                rows = [
                    [t for t in row.tokens if t.text.strip()]
                    for row in item.body
                    if isinstance(row, StatementNode)
                ]
                well_formed = bool(header and rows) and all(
                    len(row) >= 3 and row[1].kind is TokenKind.EQUAL for row in rows
                )
                span = item.span
            if not well_formed or not parameter:
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK063",
                        DiagnosticSeverity.ERROR,
                        'covariate must be `param = "column"` or '
                        '`param { "label" = <value> }`',
                        span,
                    )
                )
                continue
            used_names.add(parameter)
            if parameter not in symbols.parameters:
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK005",
                        DiagnosticSeverity.ERROR,
                        f"covariate '{parameter}' is not a model parameter",
                        span,
                        suggested_fixes=_target_suggestion(
                            parameter, set(symbols.parameters)
                        ),
                    )
                )
            elif parameter in fitted:
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK062",
                        DiagnosticSeverity.ERROR,
                        f"covariate '{parameter}' is also fitted in priors / "
                        "hierarchical; a parameter cannot be both fixed per "
                        "group and estimated",
                        span,
                    )
                )

    def _hierarchical_parameter_spans(
        self, hierarchical: BlockNode
    ) -> dict[str, SourceSpan | None]:
        """Map each ``hierarchical { param { ... } }`` sub-block to its span,
        in declaration order, for cross-referencing against ``priors { }``."""
        spans: dict[str, SourceSpan | None] = {}
        for item in hierarchical.body:
            if not isinstance(item, BlockNode):
                continue
            header = [token for token in item.header if token.text.strip()]
            if header:
                spans[header[0].text] = item.span
        return spans

    def _fitted_parameter_names(self, task: BlockNode) -> set[str]:
        """Names bound by ``priors { param ~ ... }`` or a ``hierarchical { }``
        parameter sub-block header -- the parameters an estimation task fits."""
        names: set[str] = set()
        priors = _first_child_block(task, "priors")
        if priors is not None:
            for item in priors.body:
                if not isinstance(item, StatementNode):
                    continue
                tokens = [token for token in item.tokens if token.text.strip()]
                if len(tokens) >= 2 and tokens[1].kind is TokenKind.TILDE:
                    names.add(tokens[0].text)
        hierarchical = _first_child_block(task, "hierarchical")
        if hierarchical is not None:
            for item in hierarchical.body:
                if not isinstance(item, BlockNode):
                    continue
                header = [token for token in item.header if token.text.strip()]
                if header:
                    names.add(header[0].text)
        return names

    def _check_scenario_task(
        self,
        task: BlockNode,
        model_symbols: dict[str, _ModelSymbols],
        scenario_used_names: dict[str, set[str]],
    ) -> None:
        model_name = header_model_name(task)
        if model_name is None:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK027",
                    severity=DiagnosticSeverity.ERROR,
                    message="scenario task must use `scenario <name> for <model>`",
                    span=task.span,
                )
            )
            return
        symbols = model_symbols.get(model_name)
        if symbols is None:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK027",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"scenario task references unknown model '{model_name}'",
                    span=task.span,
                    suggested_fixes=_target_suggestion(model_name, set(model_symbols)),
                )
            )
            return
        self._check_scenario_overrides(task, symbols)
        self._check_forward_numerics(task, symbols)
        references = _scenario_referenced_names(task)
        integration = read_scenario_integration(task, self.diagnostics)
        reports = self._check_scenario_reports(
            task,
            symbols,
            references,
            {} if integration is None else integration.named_arguments,
        )
        scenario_used_names.setdefault(model_name, set()).update(references)
        removed_dose = _find_property_statement(task, "dose")
        for item in task.body:
            if (
                is_scenario_report(item)
                or is_integration_declaration(item)
                or is_metric_grid_declaration(item)
            ):
                continue
            if (
                isinstance(item, BlockNode)
                and item.kind in BLOCK_CHILD_KEYWORDS[task.kind]
            ):
                continue
            if item is removed_dose:
                # The removed spelling receives its own diagnostic above.
                continue
            self._problem(
                "CHECK114",
                "expected a `metrics`, `overrides`, `plots`, or `export` block, "
                "an integration or metric_grid assignment, "
                "or a report schedule in a scenario",
                item.span,
            )
        metrics = _first_child_block(task, "metrics")
        if metrics is None and not reports and not has_model_output_schedule(task):
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK028",
                    severity=DiagnosticSeverity.ERROR,
                    message="scenario requires times, scheduled reports, or metrics",
                    span=task.span,
                )
            )
        elif metrics is not None and not _block_has_statements(metrics):
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK093",
                    severity=DiagnosticSeverity.ERROR,
                    message="scenario metrics block must contain at least one metric",
                    span=metrics.span,
                )
            )
        elif metrics is not None:
            self._check_metrics(metrics, symbols, context="scenario")
        self._check_task_readout(task, symbols)

    def _check_scenario_reports(
        self,
        task: BlockNode,
        symbols: _ModelSymbols,
        references: set[str],
        integration: Mapping[str, ExpressionIR],
    ) -> bool:
        time_unit = symbols.time_unit or self.unit_system.parse("h")
        parsed = parse_scenario_reports(task, time_unit.text)
        self.diagnostics.extend(parsed.diagnostics)
        output_schedule = parse_model_output_schedule(task, time_unit.text)
        self.diagnostics.extend(output_schedule.diagnostics)
        if output_schedule.value is not None:
            references.update(
                self._check_times(output_schedule.value, symbols, "output time")
            )
        checker = DimensionChecker(
            _dimension_symbols(symbols, self.unit_system),
            self.unit_system,
            boolean_symbols=symbols.boolean_values,
        )
        known = _known_expression_names(symbols, self.unit_system)
        for report in parsed.value or ():
            for expression in report.expressions:
                references.update(expression_dependencies(expression))
                if (
                    isinstance(expression, NameIR)
                    and ".".join(expression.parts) in symbols.report_aliases
                ):
                    continue
                expression = self._check_readout_expression(
                    expression, symbols, known, "scenario report", report.span
                )
                self.diagnostics.extend(checker.infer(expression).diagnostics)
            if report.schedule_unit is not None:
                self._require_schedule_dimension(
                    checker,
                    NumberIR(value=1, unit=report.schedule_unit, span=report.span),
                    time_unit,
                    "scenario report time unit",
                    report.span,
                )
            for time in (*report.at_times, report.every, report.until):
                if time is None:
                    continue
                references.update(expression_dependencies(time))
                self._check_static_expression_names(
                    time, symbols, "scenario report time", report.span
                )
                self._require_schedule_dimension(
                    checker,
                    time,
                    time_unit,
                    "scenario report time",
                    report.span,
                    require_known=bool(report.at_times),
                )
        if parsed.value or output_schedule.value is not None:
            for name in SCENARIO_STEP_OPTIONS:
                duration = integration.get(name)
                if duration is not None:
                    self._require_schedule_dimension(
                        checker,
                        duration,
                        time_unit,
                        f"scenario integration {name}",
                        duration.span or task.span,
                    )
        return has_scenario_reports(task)

    def _check_forward_numerics(self, task: BlockNode, symbols: _ModelSymbols) -> None:
        clock = symbols.time_unit.text if symbols.time_unit else "h"
        read_settings = (
            read_metric_grid if task.kind == "scenario" else read_forward_numerics
        )
        settings = read_settings(task, clock, self.unit_system, self.diagnostics)
        if settings:
            from kinedym.numerical_configuration import (
                declared_numerical_values,
                forward_numerical_options,
            )

            try:
                forward_numerical_options(declared_numerical_values(settings))
            except ValueError as error:
                self._problem("CHECK118", str(error), task.span)

    def _check_metric_times(self, task: BlockNode, symbols: _ModelSymbols) -> set[str]:
        if (
            task.kind != "scenario"
            and (replaced := _find_property_statement(task, "times")) is not None
        ):
            self._problem(
                "CHECK115",
                "write `metric_times = ...` to specify metric bounds",
                replaced.span,
            )
        if (block := _first_child_block(task, "metric_times")) is not None:
            self._problem(
                "CHECK115",
                "write `metric_times = until end`, "
                "`metric_times = every interval until end`, "
                "or `metric_times = [unit](...)`",
                block.span,
            )
        statement = metric_times_statement(task)
        if statement is None:
            return set()
        time_unit = symbols.time_unit or self.unit_system.parse("h")
        parsed = parse_metric_times(statement, model_time_unit=time_unit.text)
        self.diagnostics.extend(parsed.diagnostics)
        if parsed.value is None:
            return set()
        return self._check_times(parsed.value, symbols, "metric time")

    def _check_times(
        self, schedule: OutputScheduleIR, symbols: _ModelSymbols, label: str
    ) -> set[str]:
        time_unit = symbols.time_unit or self.unit_system.parse("h")
        checker = DimensionChecker(
            _dimension_symbols(symbols, self.unit_system), self.unit_system
        )
        if schedule.time_unit is not None:
            self._require_schedule_dimension(
                checker,
                NumberIR(value=1, unit=schedule.time_unit, span=schedule.span),
                time_unit,
                f"{label} unit",
                schedule.span,
            )
        references: set[str] = set()
        for expression in schedule.expressions:
            references.update(expression_dependencies(expression))
            self._check_static_expression_names(
                expression, symbols, label, expression.span
            )
            self._require_schedule_dimension(
                checker,
                expression,
                time_unit,
                label,
                expression.span,
                require_known=bool(schedule.times),
            )
        return references

    def _check_scenario_overrides(
        self, task: BlockNode, symbols: _ModelSymbols
    ) -> None:
        dose = _find_property_statement(task, "dose")
        if dose is not None:
            self._problem(
                "CHECK108",
                "Bind the dose to a model parameter and set it in "
                "`overrides { dose = ... }`.",
                dose.span,
            )
        overrides = _first_child_block(task, "overrides")
        if overrides is None:
            return
        environment = _dimension_symbols(symbols, self.unit_system)
        checker = DimensionChecker(
            environment, self.unit_system, boolean_symbols=symbols.boolean_values
        )
        seen: set[str] = set()
        for item in overrides.body:
            assignment = (
                parse_named_assignment(item)
                if isinstance(item, StatementNode)
                else None
            )
            if assignment is None:
                self._problem(
                    "CHECK108",
                    "Write a model parameter assignment in the scenario overrides.",
                    item.span,
                )
                continue
            name, tokens = assignment
            if name in seen:
                self._problem(
                    "CHECK004", f"duplicate scenario override {name!r}", item.span
                )
            seen.add(name)
            if name.startswith("events."):
                self._problem(
                    "CHECK108",
                    "Bind the event value to a model parameter and override "
                    "that parameter in the scenario.",
                    item.span,
                )
                continue
            if name not in symbols.parameters:
                self._problem(
                    "CHECK005",
                    f"scenario override {name!r} is not a model parameter",
                    item.span,
                )
                continue
            result = parse_expression(tokens)
            self.diagnostics.extend(result.diagnostics)
            if result.value is None:
                continue
            self._check_static_expression_names(
                result.value, symbols, "scenario override", item.span
            )
            if (expected := environment.get(name)) is not None:
                self._require_schedule_dimension(
                    checker,
                    result.value,
                    expected,
                    f"scenario override {name!r}",
                    item.span,
                )

    def _check_task_child_blocks(self, task: BlockNode) -> None:
        allowed = BLOCK_CHILD_KEYWORDS[task.kind]
        # These forms already receive a diagnostic with the expected spelling.
        checked_elsewhere = (
            {"integration", "metric_grid"} if task.kind != "estimation" else set()
        )
        if task.kind == "sensitivity":
            checked_elsewhere.add("vary")
        recognized = allowed | checked_elsewhere
        for child in task.body:
            if isinstance(child, BlockNode) and child.kind not in recognized:
                self.diagnostics.append(
                    Diagnostic(
                        "CHECK114",
                        DiagnosticSeverity.ERROR,
                        f"unexpected `{child.kind}` block in {task.kind}",
                        _block_header_span(child),
                        suggested_fixes=_target_suggestion(child.kind, allowed),
                    )
                )

    def _check_task_readout(self, task: BlockNode, symbols: _ModelSymbols) -> None:
        """The shared `plots { }` / `export { }` readout of any task block."""
        self._check_duplicate_properties(task)
        self._check_duplicate_child_blocks(
            task,
            {
                "vary",
                "parameters",
                "overrides",
                "metrics",
                "plots",
                "export",
                "priors",
                "latent",
                "data",
                "hierarchical",
                "coordinates",
            },
        )
        plots = _first_child_block(task, "plots")
        if plots is not None:
            self._check_plots(plots, symbols, task.kind)
        export = _first_child_block(task, "export")
        if export is not None:
            self._check_export(export)

    def _check_ensemble_task(
        self,
        task: BlockNode,
        model_symbols: dict[str, _ModelSymbols],
    ) -> None:
        model_name = header_model_name(task)
        if model_name is None:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK068",
                    severity=DiagnosticSeverity.ERROR,
                    message="ensemble task must use `ensemble <name> for <model>`",
                    span=task.span,
                )
            )
            return
        symbols = model_symbols.get(model_name)
        if symbols is None:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK068",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"ensemble task references unknown model '{model_name}'",
                    span=task.span,
                    suggested_fixes=_target_suggestion(model_name, set(model_symbols)),
                )
            )
            return
        vary = _first_child_block(task, "vary")
        if vary is not None:
            if not _block_has_statements(vary):
                self._problem(
                    "CHECK093", "ensemble vary block must not be empty", vary.span
                )
            else:
                self._check_montecarlo_vary(vary, symbols, sequential=True)
        source = parse_parameter_source(task, self.diagnostics)
        if source is not None:
            for binding in source.parameters:
                if binding.name not in symbols.parameters:
                    self._problem(
                        "CHECK069",
                        f"ensemble column {binding.column!r} maps to unknown "
                        f"model parameter {binding.name!r}",
                        binding.span,
                    )
                elif binding.unit is not None:
                    try:
                        expected = symbols.value_units.get(binding.name)
                        self.unit_system.conversion_parameters(
                            binding.unit,
                            expected.text if expected is not None else "unitless",
                        )
                    except UnitError as error:
                        self._problem("CHECK069", str(error), binding.span)
        metrics = _first_child_block(task, "metrics")
        if metrics is None:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK070",
                    severity=DiagnosticSeverity.ERROR,
                    message="ensemble task must declare a metrics block",
                    span=task.span,
                )
            )
        elif not _block_has_statements(metrics):
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK093",
                    severity=DiagnosticSeverity.ERROR,
                    message="ensemble metrics block must contain at least one metric",
                    span=metrics.span,
                )
            )
        else:
            self._check_metrics(metrics, symbols, context="ensemble")
        self._check_task_readout(task, symbols)

    def _check_readout_expression(
        self,
        expression: ExpressionIR,
        symbols: _ModelSymbols,
        known_names: frozenset[str],
        context: str,
        span: SourceSpan | None,
    ) -> ExpressionIR:
        self._check_expression_unknown_names(
            expression, known_names.union(symbols.report_aliases), context, span
        )
        return resolve_readout_names(
            expression, symbols.report_aliases, known_names, self.diagnostics
        )

    def _check_metrics(
        self,
        metrics: BlockNode,
        symbols: _ModelSymbols,
        *,
        context: str = "metric",
    ) -> None:
        """Validate one shared `metrics { }` grammar for any task.

        Each entry is either a PK-library function call
        (`name = auc(expression)` -- the name must be in
        `kinedym.pk_metrics.METRIC_FUNCTIONS`) or a point evaluation
        (`name = expression at <time>`).
        """
        known_names = _known_expression_names(symbols, self.unit_system)
        checker = DimensionChecker(
            _dimension_symbols(symbols, self.unit_system), self.unit_system
        )
        time_unit = symbols.time_unit or self.unit_system.parse("h")
        seen_names: dict[str, StatementNode] = {}
        for item in metrics.body:
            function_tokens = (
                metric_function_tokens(item)
                if isinstance(item, StatementNode)
                else None
            )
            if not isinstance(item, StatementNode) or function_tokens is None:
                self._problem(
                    "CHECK029",
                    "metric must use `name = function(expression)` "
                    "or `name = expression at time`",
                    item.span,
                )
                continue
            metric_name = item.tokens[0].text
            if metric_name in seen_names:
                self._duplicate_name(metric_name, f"{context} metric", item)
            else:
                seen_names[metric_name] = item

            parsed = metric_expression_tokens(item)
            if parsed is not None:
                expression_ir = parse_expression(parsed[0]).value
                if expression_ir is not None:
                    expression_ir = self._check_readout_expression(
                        expression_ir,
                        symbols,
                        known_names,
                        f"{context} metric",
                        item.span,
                    )
                    self.diagnostics.extend(checker.infer(expression_ir).diagnostics)
                time = parse_expression(parsed[1]).value
                if time is not None:
                    self._check_expression_unknown_names(
                        time, known_names, f"{context} metric time", item.span
                    )
                    inferred = checker.infer(time)
                    self.diagnostics.extend(inferred.diagnostics)
                    self._check_metric_time_nonnegative(time, item)
                    self.diagnostics.extend(
                        checker.require_compatible(
                            inferred.unit,
                            time_unit,
                            span_message=(
                                f"{context} metric time must have time dimension"
                            ),
                            span_expression=time,
                        )
                    )
                if expression_ir is not None:
                    self._check_metric_result_unit(
                        item, "", expression_ir, symbols, context
                    )
                continue

            expression_result = parse_expression(function_tokens)
            expression = expression_result.value
            self.diagnostics.extend(expression_result.diagnostics)
            if not isinstance(expression, FunctionCallIR):
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK029",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"{context} metric must be `name = <function>(expression)` "
                            "or `name = expression at <time>`"
                        ),
                        span=item.span,
                    )
                )
                continue
            if expression.name not in METRIC_FUNCTION_NAMES:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK030",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"unknown metric function '{expression.name}'; expected "
                            f"one of {', '.join(sorted(METRIC_FUNCTION_NAMES))}"
                        ),
                        span=expression.span,
                    )
                )
                continue
            if len(expression.arguments) != 1 or expression.named_arguments:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK029",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"metric function '{expression.name}' takes exactly one "
                            "positional expression argument"
                        ),
                        span=expression.span,
                    )
                )
                continue
            argument = self._check_readout_expression(
                expression.arguments[0],
                symbols,
                known_names,
                f"{context} metric",
                item.span,
            )
            inferred = checker.infer(argument)
            self.diagnostics.extend(inferred.diagnostics)
            self._check_metric_result_unit(
                item, expression.name, argument, symbols, context
            )

    def _check_metric_result_unit(
        self,
        item: StatementNode,
        function: str,
        expression: ExpressionIR,
        symbols: _ModelSymbols,
        context: str,
    ) -> None:
        """Validate an optional ``name [unit] = <metric>`` result-unit target."""
        unit_text = metric_declared_unit(item)
        if unit_text is None:
            return
        try:
            requested = self.unit_system.parse(unit_text)
        except UnitError as error:
            self._problem("UNIT001", str(error), item.span)
            return
        spec = (
            METRIC_FUNCTIONS[function].result_dimension
            if function in METRIC_FUNCTIONS
            else ""
        )
        if spec == "unknown":
            self._problem(
                "CHECK090",
                f"a result-unit target is not supported for {context} metric "
                f"function '{function}': its unit depends on the runtime dose",
                item.span,
            )
            return
        checker = DimensionChecker(
            _dimension_symbols(symbols, self.unit_system), self.unit_system
        )
        expression_unit = checker.infer(expression).unit
        if expression_unit is None:
            return  # argument dimension is unknown; nothing to check against
        natural = metric_result_unit(
            spec,
            expression_unit,
            symbols.time_unit or self.unit_system.parse("h"),
            self.unit_system,
        )
        if natural is None:
            return
        if not self.unit_system.compatible(natural, requested):
            self._problem(
                "UNIT002",
                f"{context} metric '{item.tokens[0].text}' result unit "
                f"[{unit_text}] is not compatible with its natural unit "
                f"[{natural.text}]",
                item.span,
            )

    def _check_plots(
        self,
        plots: BlockNode,
        symbols: _ModelSymbols,
        task_kind: str,
    ) -> None:
        if not _block_has_statements(plots):
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK093",
                    severity=DiagnosticSeverity.WARNING,
                    message="plots block is empty; no plots will be generated",
                    span=plots.span,
                )
            )
            return
        known_names = _known_expression_names(symbols, self.unit_system)
        seen_names: dict[str, StatementNode] = {}
        supported = {
            "scenario": {PlotKind.TIME_SERIES, PlotKind.FACET_TIME_SERIES},
            "montecarlo": {
                PlotKind.TIME_SERIES,
                PlotKind.FACET_TIME_SERIES,
                PlotKind.MONTE_CARLO_INTERVAL,
            },
            "sensitivity": {
                PlotKind.TIME_SERIES,
                PlotKind.FACET_TIME_SERIES,
                PlotKind.MONTE_CARLO_INTERVAL,
            },
            "ensemble": {
                PlotKind.TIME_SERIES,
                PlotKind.FACET_TIME_SERIES,
                PlotKind.MONTE_CARLO_INTERVAL,
            },
            "estimation": set(),
        }.get(task_kind, set())
        for item in plots.body:
            if not isinstance(item, StatementNode) or len(item.tokens) < 3:
                continue
            if item.tokens[1].text != "=":
                continue
            plot_name = item.tokens[0].text
            if plot_name in seen_names:
                self._duplicate_name(plot_name, "scenario plot", item)
            else:
                seen_names[plot_name] = item
            expression_result = parse_expression(item.tokens[2:])
            expression = expression_result.value
            self.diagnostics.extend(expression_result.diagnostics)
            if not isinstance(expression, FunctionCallIR):
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK031",
                        severity=DiagnosticSeverity.ERROR,
                        message="scenario plots require `name = plot(expression, ...)`",
                        span=item.span,
                    )
                )
                continue
            if expression.name not in supported:
                expected_plots = (
                    ", ".join(sorted(kind.value for kind in supported))
                    or "no plot declarations"
                )
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK032",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"plot '{expression.name}' is not executable for a "
                            f"{task_kind} task; expected "
                            f"{expected_plots}"
                        ),
                        span=expression.span,
                    )
                )
                continue
            if not expression.arguments or expression.named_arguments:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK031",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"scenario plot '{expression.name}' requires at least "
                            "one positional expression argument"
                        ),
                        span=expression.span,
                    )
                )
                continue
            for argument in expression.arguments:
                argument = self._check_readout_expression(
                    argument, symbols, known_names, "scenario plot", item.span
                )
                checker = DimensionChecker(
                    _dimension_symbols(symbols, self.unit_system), self.unit_system
                )
                inferred = checker.infer(argument)
                self.diagnostics.extend(inferred.diagnostics)

    def _check_export(self, export: BlockNode) -> None:
        statement = _find_property_statement(export, "formats")
        if statement is None:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK033",
                    severity=DiagnosticSeverity.ERROR,
                    message="scenario export block must declare `formats = ...`",
                    span=export.span,
                )
            )
            return
        supported = set(ExportFormat)
        requested = [
            token.text
            for token in statement.tokens[2:]
            if token.kind is TokenKind.IDENT
        ]
        if not requested:
            self.diagnostics.append(
                Diagnostic(
                    code="CHECK033",
                    severity=DiagnosticSeverity.ERROR,
                    message="scenario export formats must include json, csv, or xlsx",
                    span=statement.span,
                )
            )
        for name in requested:
            if name not in supported:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK034",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"unknown scenario export format '{name}'; expected "
                            "json, csv, or xlsx"
                        ),
                        span=statement.span,
                    )
                )

    def _check_sensitivity_parameters(
        self,
        parameters: BlockNode,
        symbols: _ModelSymbols,
    ) -> None:
        seen_names: dict[str, StatementNode] = {}
        for item in parameters.body:
            if not isinstance(item, StatementNode) or len(item.tokens) < 3:
                self._problem(
                    "CHECK056", "invalid sensitivity parameter entry", item.span
                )
                continue
            if item.tokens[1].kind is not TokenKind.EQUAL:
                self._problem(
                    "CHECK011", "expected `parameter = [lower, upper]`", item.span
                )
                continue
            parameter_name = item.tokens[0].text
            if parameter_name in seen_names:
                self._duplicate_name(parameter_name, "sensitivity parameter", item)
            else:
                seen_names[parameter_name] = item
            if parameter_name not in symbols.parameters:
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK005",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            "sensitivity parameter "
                            f"'{parameter_name}' is not a model parameter"
                        ),
                        span=item.span,
                        suggested_fixes=_target_suggestion(
                            parameter_name, set(symbols.parameters)
                        ),
                    )
                )
            bound_expressions = _sensitivity_interval_bounds(item.tokens[2:])
            if bound_expressions is None:
                interval = _uniform_interval_text(item.tokens[2:])
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK011",
                        severity=DiagnosticSeverity.ERROR,
                        message="expected a sensitivity interval `= [lower, upper]`",
                        span=item.span,
                        suggested_fixes=()
                        if interval is None
                        else (
                            SuggestedFix(
                                "Write the interval form.",
                                interval[0],
                                interval[1],
                                FixApplicability.MACHINE_APPLICABLE,
                            ),
                        ),
                    )
                )
                continue
            parameter_unit = symbols.value_units.get(parameter_name)
            if parameter_unit is not None:
                checker = DimensionChecker(
                    _dimension_symbols(symbols, self.unit_system), self.unit_system
                )
                for bound in bound_expressions:
                    result = checker.infer(bound)
                    self.diagnostics.extend(result.diagnostics)
                    if result.status is not DimensionStatus.INVALID:
                        compatibility = checker.require_compatible(
                            result.unit,
                            parameter_unit,
                            span_message=(
                                "sensitivity bound for parameter "
                                f"'{parameter_name}' has wrong dimension"
                            ),
                            span_expression=bound,
                        )
                        self.diagnostics.extend(compatibility)
            if (
                isinstance(bound_expressions[0], NumberIR)
                and isinstance(bound_expressions[1], NumberIR)
                and self._sensitivity_bounds_inverted(
                    bound_expressions[0], bound_expressions[1]
                )
            ):
                lower_text = _describe_number(bound_expressions[0])
                upper_text = _describe_number(bound_expressions[1])
                self.diagnostics.append(
                    Diagnostic(
                        code="CHECK018",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"sensitivity parameter '{parameter_name}' has a "
                            "uniform lower bound that is not less than its upper "
                            f"bound ({lower_text} >= {upper_text})"
                        ),
                        span=item.span,
                    )
                )

    def _sensitivity_bounds_inverted(self, lower: NumberIR, upper: NumberIR) -> bool:
        # Comparing raw literal values is only correct when both bounds are
        # written in the same unit. uniform(50 [mg], 0.1 [g]) is NOT
        # inverted (50 mg < 100 mg) even though 50 >= 0.1 -- and the reverse
        # combination can equally mask a genuine inversion. Reconcile scale
        # via the unit system before comparing whenever both bounds carry a
        # unit; a mismatched dimensioned/dimensionless pair, or genuinely
        # incompatible units, isn't this check's responsibility to diagnose.
        if lower.unit is None and upper.unit is None:
            return lower.value >= upper.value
        if lower.unit is None or upper.unit is None:
            return False
        try:
            lower_unit = self.unit_system.parse(lower.unit)
            upper_unit = self.unit_system.parse(upper.unit)
            if not self.unit_system.compatible(lower_unit, upper_unit):
                return False
            scale, offset = self.unit_system.conversion_parameters(
                upper_unit, lower_unit
            )
            upper_in_lower_units = upper.value * scale + offset
        except UnitError:
            return False
        return lower.value >= upper_in_lower_units

    def _check_declared_name_rules(
        self, model: BlockNode, symbols: _ModelSymbols
    ) -> None:
        """Require ASCII identifiers that do not reuse keywords or functions."""
        declared: list[tuple[str, str, SourceSpan | None]] = [
            *(
                ("parameter", name, item.tokens[0].span)
                for name, item in symbols.parameters.items()
            ),
            *(
                ("derived value", name, item.tokens[0].span)
                for name, item in symbols.derived.items()
            ),
            *(
                ("state", name, symbols.state_unit_spans.get(name, model.span))
                for name in symbols.state_units
            ),
            *(
                ("compartment", name, item.span)
                for name, item in symbols.compartments.items()
            ),
            *(("event", name, item.span) for name, item in symbols.events.items()),
        ]
        seen: set[tuple[str, str]] = set()
        for label, name, span in declared:
            # Dotted state names such as `central.amount` are checked per segment.
            for segment in name.split("."):
                if (label, segment) in seen or segment in _RESERVED_STATEMENT_NAMES:
                    continue
                seen.add((label, segment))
                self._check_name_rules(label, segment, span)

    def _check_reserved_names(self, model: BlockNode, symbols: _ModelSymbols) -> None:
        # `time` is injected into the runtime environment on every RHS
        # evaluation (the current integration time), overwriting any
        # parameter/derived/flow/state declared under that name on every
        # solver step -- silently, since the declaration itself is
        # otherwise perfectly valid.
        #
        # Schedule and point-metric keywords are reserved because they
        # delimit time expressions.
        reserved = {
            "time": (
                "it is always overwritten by the current simulation time during solving"
            ),
            "t": (
                "it is the simulation-time symbol, set to the current solve time "
                "on every step"
            ),
            "every": (
                "it would be ambiguous with the `every` keyword in `report` statements"
            ),
            "until": (
                "it would be ambiguous with the `until` keyword in `report` statements"
            ),
            "at": (
                "it would be ambiguous with the `at` keyword in analysis/"
                "sensitivity metric expressions"
            ),
            "and": ("it is the boolean `and` connective in expressions"),
            "or": ("it is the boolean `or` connective in expressions"),
            "not": ("it is the boolean `not` operator in expressions"),
            "otherwise": (
                "it is the default-row keyword in a `select(...)` expression"
            ),
        }
        sources: list[tuple[str, dict[str, StatementNode]]] = [
            ("parameter", symbols.parameters),
            ("derived value", symbols.derived),
        ]
        for label, names in sources:
            for name, reason in reserved.items():
                statement = names.get(name)
                if statement is not None:
                    self.diagnostics.append(
                        Diagnostic(
                            code="CHECK016",
                            severity=DiagnosticSeverity.ERROR,
                            message=(
                                f"{label} {name!r} uses a reserved name: {reason}"
                            ),
                            span=statement.span,
                        )
                    )

        # A *state* named exactly one of these is just as dangerous as a
        # parameter or derived value using it.
        for block in model.body:
            if not isinstance(block, BlockNode) or block.kind != "dynamics":
                continue
            for item in block.body:
                if not isinstance(item, StatementNode):
                    continue
                state_name = _init_state_name(item)
                if state_name in reserved:
                    self.diagnostics.append(
                        Diagnostic(
                            code="CHECK016",
                            severity=DiagnosticSeverity.ERROR,
                            message=(
                                f"state {state_name!r} uses a reserved name: "
                                f"{reserved[state_name]}"
                            ),
                            span=item.span,
                        )
                    )

    def _check_static_expression_names(
        self,
        expression: ExpressionIR,
        symbols: _ModelSymbols,
        label: str,
        span: SourceSpan | None,
    ) -> None:
        for dependency in sorted(expression_dependencies(expression)):
            if dependency in symbols.parameters:
                continue
            self._problem(
                "CHECK100",
                f"{label} must use only static parameters; "
                f"'{dependency}' is dynamic or unavailable during initialization",
                span,
            )

    def _check_unused_declarations(
        self,
        model: BlockNode,
        symbols: _ModelSymbols,
        extra_used_names: set[str],
    ) -> None:
        used = self._collect_used_names(model) | extra_used_names
        # Name each declaration by the keyword that declares it (`param`,
        # `let`), so the warning reads like the source.
        for template, code, names in (
            ("`param {}`", "CHECK023", symbols.parameters),
            ("`let {}`", "CHECK024", symbols.derived),
        ):
            for name, statement in names.items():
                if name in used:
                    continue
                self.diagnostics.append(
                    Diagnostic(
                        code=code,
                        severity=DiagnosticSeverity.WARNING,
                        message=f"{template.format(name)} is declared but never used",
                        span=statement.span,
                    )
                )

    def _collect_used_names(self, model: BlockNode) -> set[str]:
        # Every place a parameter or derived value can legitimately
        # be referenced from, scanned independently of the checks above
        # (which validate *that* a reference resolves, not accumulate which
        # names got referenced) so this stays correct even if one of those
        # checks changes shape later. Missing a site here means a false
        # "unused" warning on a name that's actually load-bearing, which is
        # worse than missing a genuinely dead declaration -- so this errs
        # toward scanning too much rather than too little.
        used: set[str] = set()

        def collect(tokens: tuple[Token, ...]) -> None:
            expression_result = parse_expression(tokens)
            if expression_result.value is not None:
                used.update(expression_dependencies(expression_result.value))

        for block in model.body:
            if not isinstance(block, BlockNode):
                continue
            if block.header_text == "generated dynamics":
                continue
            match block.kind:
                case "parameters" | "derived":
                    for item in block.body:
                        if (
                            isinstance(item, StatementNode)
                            and assignment_equals_index(item) is not None
                        ):
                            collect(assignment_rhs_tokens(item))
                case "dynamics":
                    self._collect_used_names_in_dynamics(block, collect)
                case "events" | "root_events" | "discrete" | "event":
                    # Event properties take several statement shapes (`value =`,
                    # `repeat = every ... for ...`, `add x = ...`, nested resets),
                    # so every identifier on a right-hand side counts as a use.
                    used.update(_right_hand_identifiers(block))
                case "outputs":
                    for item in block.body:
                        if isinstance(item, StatementNode):
                            collect(assignment_rhs_tokens(item))
                case "compartments":
                    for item in block.body:
                        if not isinstance(item, BlockNode):
                            continue
                        volume_statement = compartment_volume_statement(item)
                        if volume_statement is not None:
                            collect(assignment_rhs_tokens(volume_statement))
        return used

    def _collect_used_names_in_dynamics(
        self,
        block: BlockNode,
        collect: Callable[[tuple[Token, ...]], None],
    ) -> None:
        for item in block.body:
            if isinstance(item, BlockNode):
                continue
            statement = item
            parsed = parse_derivative_statement(statement)
            if parsed is not None:
                collect(parsed[2])
                continue
            init_parsed = parse_init_statement(statement)
            if init_parsed is not None:
                collect(init_parsed[1])

    def _duplicate_name(
        self,
        name: str,
        label: str,
        node: BlockNode | StatementNode,
    ) -> None:
        self.diagnostics.append(
            Diagnostic(
                code="CHECK004",
                severity=DiagnosticSeverity.ERROR,
                message=f"duplicate {label} declaration '{name}'",
                span=node.span,
            )
        )

    def _check_duplicate_child_blocks(
        self, block: BlockNode, singleton_kinds: set[str]
    ) -> None:
        seen: set[str] = set()
        for child in block.body:
            if not isinstance(child, BlockNode) or child.kind not in singleton_kinds:
                continue
            if child.kind in seen:
                self._duplicate_name(child.kind, "block", child)
            else:
                seen.add(child.kind)

    def _check_duplicate_properties(self, block: BlockNode) -> None:
        seen: set[str] = set()
        for statement in block.body:
            if not isinstance(statement, StatementNode) or len(statement.tokens) < 3:
                continue
            if statement.tokens[1].text != "=":
                continue
            name = statement.tokens[0].text
            if name in seen:
                self._duplicate_name(name, "property", statement)
            else:
                seen.add(name)


def _block_properties(block: BlockNode) -> dict[str, str]:
    properties: dict[str, str] = {}
    for item in block.body:
        if not isinstance(item, StatementNode) or len(item.tokens) < 3:
            continue
        if item.tokens[1].text != "=":
            continue
        name = item.tokens[0].text
        if name == "target":
            expression = parse_expression(item.tokens[2:]).value
            if isinstance(expression, NameIR):
                properties[name] = ".".join(expression.parts)
                continue
        properties[name] = " ".join(token.text for token in item.tokens[2:])
    return properties


def _first_child_block(block: BlockNode, kind: str) -> BlockNode | None:
    for item in block.body:
        if isinstance(item, BlockNode) and item.kind == kind:
            return item
    return None


def _block_has_statements(block: BlockNode) -> bool:
    """Return True if the block contains at least one statement."""
    return any(isinstance(item, StatementNode) for item in block.body)


def _dynamics_statements(block: BlockNode) -> tuple[StatementNode, ...]:
    return tuple(item for item in block.body if isinstance(item, StatementNode))


def _metric_referenced_names(item: StatementNode) -> set[str]:
    """Names referenced by one `metrics { }` entry -- both metric forms, and
    past any `name [unit] =` result-unit prefix."""
    names: set[str] = set()
    parsed = metric_expression_tokens(item)
    if parsed is not None:
        for tokens in parsed:
            value = parse_expression(tokens).value
            if value is not None:
                names.update(expression_dependencies(value))
        return names
    function_tokens = metric_function_tokens(item)
    if function_tokens is None:
        return names
    call = parse_expression(function_tokens).value
    if isinstance(call, FunctionCallIR):
        for argument in call.arguments:
            names.update(expression_dependencies(argument))
    return names


def _sensitivity_referenced_names(task: BlockNode) -> set[str]:
    names: set[str] = set()
    parameters = _first_child_block(task, "parameters")
    if parameters is not None:
        for item in parameters.body:
            if (
                not isinstance(item, StatementNode)
                or len(item.tokens) < 3
                or item.tokens[1].kind is not TokenKind.EQUAL
            ):
                continue
            names.add(item.tokens[0].text)
            bounds = _sensitivity_interval_bounds(item.tokens[2:])
            if bounds is not None:
                for bound in bounds:
                    names.update(expression_dependencies(bound))
    metrics = _first_child_block(task, "metrics")
    if metrics is not None:
        for item in metrics.body:
            if isinstance(item, StatementNode) and len(item.tokens) >= 3:
                names.update(_metric_referenced_names(item))
    return names


def _montecarlo_referenced_names(task: BlockNode) -> set[str]:
    names: set[str] = set()
    vary = _first_child_block(task, "vary")
    if vary is not None:
        for item in vary.body:
            if not isinstance(item, StatementNode) or not item.tokens:
                continue
            tokens = tuple(token for token in item.tokens if token.text.strip())
            tilde = next(
                (i for i, token in enumerate(tokens) if token.kind is TokenKind.TILDE),
                None,
            )
            if tilde is None or tilde == 0:
                continue
            names.add(tokens[0].text)
            result = parse_expression(tokens[tilde + 1 :])
            if result.value is not None:
                names.update(expression_dependencies(result.value))
    metrics = _first_child_block(task, "metrics")
    if metrics is not None:
        for item in metrics.body:
            if isinstance(item, StatementNode) and len(item.tokens) >= 3:
                names.update(_metric_referenced_names(item))
    return names


def _scenario_referenced_names(task: BlockNode) -> set[str]:
    names: set[str] = set()
    overrides = _first_child_block(task, "overrides")
    if overrides is not None:
        for item in overrides.body:
            if not isinstance(item, StatementNode):
                continue
            assignment = parse_named_assignment(item)
            if assignment is None:
                continue
            name, tokens = assignment
            names.add(name)
            expression = parse_expression(tokens).value
            if expression is not None:
                names.update(expression_dependencies(expression))
    metrics = _first_child_block(task, "metrics")
    if metrics is not None:
        for item in metrics.body:
            if isinstance(item, StatementNode) and len(item.tokens) >= 3:
                names.update(_metric_referenced_names(item))
    plots = _first_child_block(task, "plots")
    if plots is not None:
        for item in plots.body:
            if not isinstance(item, StatementNode) or len(item.tokens) < 3:
                continue
            if item.tokens[1].text != "=":
                continue
            expression = parse_expression(item.tokens[2:]).value
            if not isinstance(expression, FunctionCallIR):
                continue
            for argument in expression.arguments:
                names.update(expression_dependencies(argument))
    return names


def _statement_words(statement: StatementNode) -> list[str]:
    return [token.text for token in statement.tokens if token.text.strip()]


def _first_statement_named(block: BlockNode, keyword: str) -> StatementNode | None:
    for item in likelihood_statements(block):
        words = _statement_words(item)
        if words and words[0] == keyword:
            return item
    return None


def _repeat_interval_tokens(event: BlockNode) -> tuple[Token, ...] | None:
    for item in event.body:
        if not isinstance(item, StatementNode) or len(item.tokens) < 3:
            continue
        if item.tokens[0].text != "repeat" or item.tokens[1].text != "=":
            continue
        tokens = tuple(token for token in item.tokens[2:] if token.text.strip())
        if not tokens or tokens[0].text != "every":
            return None
        stop_words = {"for", "until"}
        interval_end = next(
            (
                index
                for index, token in enumerate(tokens[1:], start=1)
                if token.text in stop_words
            ),
            len(tokens),
        )
        return tokens[1:interval_end]
    return None


def _repeat_until_tokens(event: BlockNode) -> tuple[Token, ...] | None:
    for item in event.body:
        if not isinstance(item, StatementNode) or len(item.tokens) < 3:
            continue
        if item.tokens[0].text != "repeat" or item.tokens[1].text != "=":
            continue
        tokens = tuple(token for token in item.tokens[2:] if token.text.strip())
        texts = [token.text for token in tokens]
        try:
            until_index = texts.index("until")
        except ValueError:
            return None
        until_tokens = tokens[until_index + 1 :]
        return until_tokens or None
    return None


#: Dimension-mismatch diagnostics that `units = none` turns off. Malformed
#: unit text (UNIT001) is still an error.
_DIMENSION_CODES = frozenset({"UNIT002", "UNIT003", "UNIT006", "UNIT007", "UNIT008"})


def _numeric_literal(expression: ExpressionIR) -> float | None:
    """The value of a bare, unit-less number such as `0.2` or `-1`."""
    if isinstance(expression, UnaryOpIR) and expression.operator in {
        UnaryOperator.MINUS,
        UnaryOperator.PLUS,
    }:
        value = _numeric_literal(expression.operand)
        if value is None:
            return None
        return -value if expression.operator is UnaryOperator.MINUS else value
    if isinstance(expression, NumberIR) and expression.unit is None:
        return expression.value
    return None


def _event_property_tokens(event: BlockNode, name: str) -> tuple[Token, ...] | None:
    for item in event.body:
        if (
            isinstance(item, StatementNode)
            and len(item.tokens) >= 3
            and item.tokens[0].text == name
            and item.tokens[1].kind is TokenKind.EQUAL
        ):
            return tuple(t for t in item.tokens[2:] if t.kind is not TokenKind.NEWLINE)
    return None


def _block_header_span(block: BlockNode) -> SourceSpan:
    """The span of a block's header line, for errors about the block as a whole."""
    if not block.header:
        return block.span
    first, last = block.header[0].span, block.header[-1].span
    return SourceSpan(first.filename, first.start, last.end)


def _right_hand_identifiers(block: BlockNode) -> set[str]:
    """Collect identifiers after the first `=` of each statement in a block tree."""
    names: set[str] = set()
    for item in block.body:
        if isinstance(item, BlockNode):
            names.update(_right_hand_identifiers(item))
            continue
        tokens = item.tokens
        equals = next(
            (
                index
                for index, token in enumerate(tokens)
                if token.kind is TokenKind.EQUAL
            ),
            None,
        )
        if equals is None:
            continue
        names.update(
            token.text
            for token in tokens[equals + 1 :]
            if token.kind is TokenKind.IDENT
        )
    return names


def _find_property_statement(block: BlockNode, name: str) -> StatementNode | None:
    for item in block.body:
        if not isinstance(item, StatementNode) or len(item.tokens) < 3:
            continue
        if item.tokens[0].text == name and item.tokens[1].text == "=":
            return item
    return None


def _state_unit_location(
    symbols: _ModelSymbols, name: str
) -> tuple[RelatedLocation, ...]:
    span = symbols.state_unit_spans.get(name)
    return (
        () if span is None else (RelatedLocation(f"Declared unit of '{name}'", span),)
    )


def _init_state_name(statement: StatementNode) -> str | None:
    parsed = parse_init_statement(statement)
    if parsed is None:
        return None
    return parsed[0]


def _dangling_state_names(model: BlockNode, symbols: _ModelSymbols) -> set[str]:
    # State names whose dotted `<compartment>.<field>` prefix names a
    # compartment that is not declared. `init centrl.amount` still
    # registers `centrl.amount` in symbols.state_units (and therefore in the
    # known-name set), so without pulling these back out every downstream
    # derivative/output that references the typo'd state would resolve
    # cleanly. Callers subtract this set from the known names so the cascade
    # of references also reports CHECK005/CHECK035.
    declared = set(symbols.compartments)
    dangling: set[str] = set()
    for block in model.body:
        if not isinstance(block, BlockNode) or block.kind != "dynamics":
            continue
        for statement in block.body:
            if not isinstance(statement, StatementNode):
                continue
            state_name = _init_state_name(statement)
            if state_name is None or "." not in state_name:
                continue
            compartment = state_name.rsplit(".", maxsplit=1)[0]
            if compartment not in declared:
                dangling.add(state_name)
    return dangling


def _dimension_symbols(
    symbols: _ModelSymbols,
    unit_system: UnitSystem,
) -> dict[str, Unit]:
    dimension_symbols: dict[str, Unit] = dict(symbols.state_units)
    dimension_symbols["t"] = symbols.time_unit or unit_system.parse("h")
    dimension_symbols.update(symbols.value_units)
    dimension_symbols.update(symbols.volume_units)
    for state_name, state_unit in symbols.state_units.items():
        if "." in state_name and state_name.endswith(".amount"):
            compartment = state_name.removesuffix(".amount")
            volume_unit = symbols.volume_units.get(f"{compartment}.volume")
            if volume_unit is not None:
                dimension_symbols[f"{compartment}.conc"] = unit_system.divide(
                    state_unit, volume_unit
                )
    return dimension_symbols


def _known_expression_names(
    symbols: _ModelSymbols,
    unit_system: UnitSystem,
) -> frozenset[str]:
    return frozenset(
        set(symbols.parameters)
        | set(symbols.derived)
        | {f"{name}.conc" for name in symbols.compartments}
        | set(_dimension_symbols(symbols, unit_system))
        # `t` is the simulation-time symbol available to every expression;
        # both backends inject its value on each RHS evaluation. It is not a
        # declared name, so it is added here rather than in the symbol
        # tables (and is reserved against declaration in
        # `_check_reserved_names`).
        | {"t"}
    )


def _constant_environment(
    statements: dict[str, StatementNode],
    *,
    unit_system: UnitSystem | None = None,
    value_units: Mapping[str, Unit] | None = None,
) -> dict[str, float]:
    # Fold every parameter/flow whose right-hand side reduces to a literal
    # constant into a name -> value map, iterating to a fixpoint so a constant
    # defined in terms of earlier constants (`b = a / 2`) also resolves. Names
    # that never fold (they depend on a state, `t`, or a non-constant call) are
    # simply absent, leaving expressions that reference them unfoldable.
    expressions = {
        name: parse_expression(assignment_rhs_tokens(statement)).value
        for name, statement in statements.items()
        if assignment_equals_index(statement) is not None
    }
    environment: dict[str, float] = {}
    progress = True
    while progress:
        progress = False
        for name, expression in expressions.items():
            if name in environment or expression is None:
                continue
            try:
                if unit_system is None or value_units is None:
                    value = _fold_constant(expression, environment)
                else:
                    quantity = _fold_constant_quantity(
                        expression, environment, value_units, unit_system
                    )
                    value = None
                    if quantity is not None:
                        value, source_unit = quantity
                        target_unit = value_units.get(name)
                        if source_unit is not None and target_unit is not None:
                            scale, offset = unit_system.conversion_parameters(
                                source_unit, target_unit
                            )
                            value = value * scale + offset
            except (ArithmeticError, TypeError, ValueError):
                value = None
            if value is not None:
                environment[name] = value
                progress = True
    return environment


def _fold_constant_quantity(
    expression: ExpressionIR,
    environment: Mapping[str, float],
    value_units: Mapping[str, Unit],
    unit_system: UnitSystem,
) -> tuple[float, Unit | None] | None:
    if isinstance(expression, NumberIR):
        unit = None
        if expression.unit is not None:
            unit = unit_system.parse(expression.unit)
        return expression.value, unit
    if isinstance(expression, NameIR):
        name = ".".join(expression.parts)
        value = environment.get(name)
        return None if value is None else (value, value_units.get(name))
    if isinstance(expression, UnaryOpIR):
        operand = _fold_constant_quantity(
            expression.operand, environment, value_units, unit_system
        )
        if operand is None:
            return None
        value, unit = operand
        return (
            -value if expression.operator is UnaryOperator.MINUS else value,
            unit,
        )
    if not isinstance(expression, BinaryOpIR):
        return None
    left = _fold_constant_quantity(
        expression.left, environment, value_units, unit_system
    )
    right = _fold_constant_quantity(
        expression.right, environment, value_units, unit_system
    )
    if left is None or right is None:
        return None
    left_value, left_unit = left
    right_value, right_unit = right
    if expression.operator in {BinaryOperator.ADD, BinaryOperator.SUBTRACT}:
        if left_unit is not None and right_unit is not None:
            scale, offset = unit_system.conversion_parameters(right_unit, left_unit)
            right_value = right_value * scale + offset
        value = (
            left_value + right_value
            if expression.operator is BinaryOperator.ADD
            else left_value - right_value
        )
        return value, left_unit or right_unit
    if expression.operator is BinaryOperator.MULTIPLY:
        unit = (
            right_unit
            if left_unit is None
            else left_unit
            if right_unit is None
            else unit_system.multiply(left_unit, right_unit)
        )
        return left_value * right_value, unit
    if expression.operator is BinaryOperator.DIVIDE:
        unit = (
            None
            if left_unit is None and right_unit is None
            else left_unit
            if right_unit is None
            else unit_system.divide(
                left_unit or unit_system.parse("unitless"), right_unit
            )
        )
        return left_value / right_value, unit
    if expression.operator is BinaryOperator.POWER and right_unit is None:
        unit = None if left_unit is None else unit_system.power(left_unit, right_value)
        return float(left_value**right_value), unit
    return None


def _fold_constant(
    expression: ExpressionIR,
    environment: Mapping[str, float] | None = None,
) -> float | None:
    """Reduce a purely-literal expression to a float, or None if it is not
    one -- an unsupported construct, or a name reference not resolvable in
    `environment`, makes it unfoldable.

    `environment` maps model-constant names (parameters already folded
    to literals) to their values, so a schedule time written as a parameter
    (`piecewise(a -> ..., b -> ...)`) can be ordered at compile time rather
    than silently misbehaving at solve time. A bare name (no environment) is
    unfoldable, as is `t`, whose value is not known until the model is solved.

    Invalid constant arithmetic raises; the events checker reports CHECK012.

    Handles number literals, a leading sign (`-24 [h]` parses as a UnaryOpIR
    wrapping a NumberIR, not a negative NumberIR -- the lexer/parser never
    fold a sign into the literal), and +/-/*// / ** arithmetic between
    foldable operands, which covers the constant expressions that actually
    show up in events-interval declarations (e.g. `24 [h] / 2`).
    """
    if isinstance(expression, NumberIR):
        return expression.value
    if isinstance(expression, NameIR):
        if environment is None:
            return None
        return environment.get(".".join(expression.parts))
    if isinstance(expression, UnaryOpIR):
        operand = _fold_constant(expression.operand, environment)
        if operand is None:
            return None
        return -operand if expression.operator is UnaryOperator.MINUS else operand
    if isinstance(expression, BinaryOpIR):
        left = _fold_constant(expression.left, environment)
        right = _fold_constant(expression.right, environment)
        if left is None or right is None:
            return None
        match expression.operator:
            case BinaryOperator.ADD:
                return left + right
            case BinaryOperator.SUBTRACT:
                return left - right
            case BinaryOperator.MULTIPLY:
                return left * right
            case BinaryOperator.DIVIDE:
                return left / right
            case BinaryOperator.POWER:
                return float(left**right)
    return None


def _describe_number(number: NumberIR) -> str:
    if number.unit is None:
        return repr(number.value)
    return f"{number.value!r} [{number.unit}]"


#: Words users reach for that name an existing event property.
_EVENT_PROPERTY_SYNONYMS = {
    "amount": "value",
    "dose": "value",
    "at": "time",
    "every": "repeat",
}


def _target_suggestion(
    target: str,
    candidates: Collection[str],
) -> tuple[SuggestedFix, ...]:
    best = _closest(target, candidates)
    if best is None:
        return ()
    return (SuggestedFix(message=f"Did you mean '{best}'?"),)


def _closest(target: str, candidates: Collection[str]) -> str | None:
    if not candidates:
        return None
    folded = [item for item in candidates if item.lower() == target.lower()]
    if folded:
        return folded[0]
    # One edit turns any one- or two-letter name into another (`a` -> `t`),
    # so short names are only matched when they differ by case.
    if len(target) <= 2:
        return None
    best = min(candidates, key=lambda candidate: _edit_distance(target, candidate))
    distance = _edit_distance(target, best)
    # A "did you mean" suggestion whose closest candidate is still wildly
    # different from the misspelled name is confusing UX, not a plausible
    # typo fix -- cap the distance relative to the target's own length so a
    # suggestion is only attached for near-misses.
    if distance > max(1, len(target) // 2):
        return None
    return best


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for index_left, char_left in enumerate(left, start=1):
        current = [index_left]
        for index_right, char_right in enumerate(right, start=1):
            substitution_cost = 0 if char_left == char_right else 1
            current.append(
                min(
                    previous[index_right] + 1,
                    current[index_right - 1] + 1,
                    previous[index_right - 1] + substitution_cost,
                )
            )
        previous = current
    return previous[-1]
