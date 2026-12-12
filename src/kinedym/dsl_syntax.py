"""Authored block and statement vocabulary shared by the checker and editors."""

from dataclasses import dataclass

ANALYSIS_TASK_KEYWORDS = frozenset(
    {"ensemble", "estimation", "montecarlo", "scenario", "sensitivity"}
)
TOP_LEVEL_BLOCK_KEYWORDS = ANALYSIS_TASK_KEYWORDS | {"function", "model"}
ANALYSIS_TARGET_KEYWORD = "for"
MODEL_BLOCK_KEYWORDS = frozenset({"discrete"})
MODEL_SECTION_REPLACEMENTS = {
    "compartments": "`compartment` blocks",
    "derived": "`let` declarations",
    "dynamics": "`state` declarations and `d(x)/dt = ...` balances",
    "outputs": "`output` declarations",
    "parameters": "`param` declarations",
    "tissues": (
        "`compartment` blocks, `state` declarations, and explicit transfer balances"
    ),
}
MODEL_SETTINGS = frozenset({"time_unit", "units"})
_READOUT_BLOCKS = frozenset({"export", "metrics", "plots"})
# Hierarchical parameter blocks have author-defined names.
BLOCK_CHILD_KEYWORDS = {
    "model": MODEL_BLOCK_KEYWORDS | {"compartment", "event"},
    "event": frozenset({"at"}),
    "at": frozenset({"col_mapping"}),
    "scenario": _READOUT_BLOCKS | {"overrides", "report"},
    "montecarlo": _READOUT_BLOCKS | {"vary"},
    "ensemble": _READOUT_BLOCKS | {"parameters", "vary"},
    "sensitivity": _READOUT_BLOCKS | {"design", "groups", "parameters"},
    "estimation": frozenset(
        {
            "coordinates",
            "covariates",
            "data",
            "hierarchical",
            "latent",
            "likelihood",
            "priors",
        }
    ),
    "data": frozenset({"source"}),
    "likelihood": frozenset({"output"}),
}
SENSITIVITY_DESIGN_OPTIONS = {
    "sobol": frozenset({"base_samples", "scrambles", "second_order", "seed"}),
    "morris": frozenset(
        {"trajectories", "levels", "optimal_trajectories", "local_optimization", "seed"}
    ),
}
MODEL_DECLARATION_KEYWORDS = frozenset(
    {"compartment", "let", "output", "param", "state"}
)
NAMED_BLOCK_KEYWORDS = TOP_LEVEL_BLOCK_KEYWORDS | {"event", "compartment"}
LOGICAL_OPERATORS = frozenset({"and", "not", "or"})
BOOLEAN_LITERALS = frozenset({"false", "true"})
EVENT_ACTIONS = {"add": "Add", "set": "Replace", "multiply": "Multiply"}
EVENT_ACTION_KEYWORDS = frozenset(EVENT_ACTIONS)
EVENT_CONDITION_KEYWORDS = frozenset({"condition", "direction", "terminal"})
SOURCE_BINDING_KEYWORDS = frozenset({"observe", "id"})
_FORWARD_SETTINGS = frozenset({"integration", "metric_grid", "metric_times"})
MORRIS_CONFIRMATION_KEYWORDS = frozenset(
    {"confirmation_trajectories", "confirmation_batches"}
)
STATEMENT_KEYWORDS = {
    "model": (MODEL_DECLARATION_KEYWORDS - {"compartment"}) | MODEL_SETTINGS,
    "compartment": frozenset({"volume"}),
    "function": frozenset({"return"}),
    "event": EVENT_ACTION_KEYWORDS | EVENT_CONDITION_KEYWORDS | {"at"},
    "discrete": frozenset({"every", "next"}),
    "scenario": _FORWARD_SETTINGS | {"report", "times"},
    "report": frozenset({"times"}),
    "montecarlo": _FORWARD_SETTINGS | {"samples", "seed"},
    "ensemble": _FORWARD_SETTINGS | {"parameters", "seed"},
    "sensitivity": _FORWARD_SETTINGS | {"bootstrap_resamples", "confidence_level"},
    "estimation": frozenset({"integration", "sampler"}),
    "source": SOURCE_BINDING_KEYWORDS | {"time"},
    "parameters": frozenset({"param"}),
    "likelihood": frozenset({"error", "noise", "noise_proportional"}),
    "hierarchical": frozenset({"nested"}),
    "export": frozenset({"formats"}),
}

# Contextual words are highlighted because they introduce syntax in some blocks.
# Only unconditionally reserved declaration words participate in name checking.
RESERVED_DECLARATION_KEYWORDS = (
    NAMED_BLOCK_KEYWORDS
    | MODEL_BLOCK_KEYWORDS
    | MODEL_DECLARATION_KEYWORDS
    | BOOLEAN_LITERALS
    | EVENT_ACTION_KEYWORDS
    | {
        "as",
        "condition",
        "direction",
        ANALYSIS_TARGET_KEYWORD,
        "from",
        "init",
        "next",
        "parameters",
        "report",
        "return",
        "schedule",
        "time_unit",
        "times",
        "use",
    }
)
CONTROL_KEYWORDS = LOGICAL_OPERATORS | {
    "at",
    "end",
    "every",
    ANALYSIS_TARGET_KEYWORD,
    "from",
    "in",
    "occurrences",
    "otherwise",
    "select",
    "until",
}
LITERAL_KEYWORDS = BOOLEAN_LITERALS | {"fraction", "t", "unitless"}
STRUCTURAL_KEYWORDS = (
    (
        (RESERVED_DECLARATION_KEYWORDS - {"init", "schedule"})
        | frozenset(word for words in BLOCK_CHILD_KEYWORDS.values() for word in words)
        | frozenset(word for words in STATEMENT_KEYWORDS.values() for word in words)
        | MORRIS_CONFIRMATION_KEYWORDS
        | frozenset(SENSITIVITY_DESIGN_OPTIONS)
        | frozenset(
            word for options in SENSITIVITY_DESIGN_OPTIONS.values() for word in options
        )
    )
    - CONTROL_KEYWORDS
    - LITERAL_KEYWORDS
    - NAMED_BLOCK_KEYWORDS
)
EDITOR_KEYWORDS = (
    NAMED_BLOCK_KEYWORDS | CONTROL_KEYWORDS | LITERAL_KEYWORDS | STRUCTURAL_KEYWORDS
)


def keyword_alternation(words: frozenset[str]) -> str:
    """Return a regex alternation for a group of identifier keywords."""
    return "|".join(sorted(words))


@dataclass(frozen=True, slots=True)
class CompletionRole:
    """Patterns usable by both Python and JavaScript on incomplete source."""

    prefix: str
    declarations: str


_LINE_START = r"(?:^|\{)\s*"
_PARTIAL_TARGET = r"([A-Za-z_0-9.]*)$"
_TARGET = r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)"
_STATE_ACTIONS = keyword_alternation(EVENT_ACTION_KEYWORDS | {"next"})
DECLARATION_NAME_PREFIX = (
    rf"^\s*(?:{keyword_alternation(NAMED_BLOCK_KEYWORDS | MODEL_DECLARATION_KEYWORDS)})"
    r"\s+([A-Za-z_]\w*)\b"
)
COMPLETION_ROLES = {
    "state": CompletionRole(
        rf"{_LINE_START}(?:d\(\s*|(?:{_STATE_ACTIONS})\s+){_PARTIAL_TARGET}",
        rf"{_LINE_START}state\s+{_TARGET}",
    ),
    "observation": CompletionRole(
        rf"{_LINE_START}observe\s+{_PARTIAL_TARGET}",
        rf"{_LINE_START}(?:state|output)\s+{_TARGET}",
    ),
}
