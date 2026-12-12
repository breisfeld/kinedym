"""Study choices shared by argument parsing and persisted records."""

from enum import StrEnum


class HistoryOrder(StrEnum):
    """Keyset orders supported by bounded history queries."""

    NEWEST = "newest"
    OLDEST = "oldest"
    NAME = "name"


class AnalysisKind(StrEnum):
    SCENARIO = "scenario"
    ENSEMBLE = "ensemble"
    MONTE_CARLO = "montecarlo"
    SENSITIVITY = "sensitivity"
    ESTIMATION = "estimation"
    POSTERIOR_PREDICTIVE = "posterior_predictive"


class RunState(StrEnum):
    CREATED = "created"
    QUEUED = "queued"
    VALIDATING = "validating"
    RUNNING = "running"
    STAGING = "staging"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"
