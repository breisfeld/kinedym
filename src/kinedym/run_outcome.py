"""One outcome per run: a status, its reasons, and the exit code derived from them.

Every command reports exactly one verdict so automation never has to reconcile
separate execution, quality, and qualification flags:

- ``succeeded``: the run completed and nothing blocks using its result.
- ``unqualified``: the run completed, but its inference did not pass the
  convergence qualification. The result is kept for review.
- ``failed``: the run did not produce a usable result.

The exit code is 0 for ``succeeded``, 1 for ``failed``, and 1 for
``unqualified`` under the strict health policy (0 under the advisory policy).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from kinedym.estimation_qualification import SamplerHealth

HealthPolicy = Literal["strict", "advisory"]


class OutcomeStatus(StrEnum):
    SUCCEEDED = "succeeded"
    UNQUALIFIED = "unqualified"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class RunOutcome:
    status: OutcomeStatus
    reasons: tuple[str, ...] = ()

    def exit_code(self, policy: HealthPolicy = "strict") -> int:
        if self.status is OutcomeStatus.SUCCEEDED:
            return 0
        if self.status is OutcomeStatus.UNQUALIFIED and policy == "advisory":
            return 0
        return 1

    def to_json(self, policy: HealthPolicy | None = None) -> dict[str, object]:
        """Serialize the verdict; ``policy`` is recorded for qualified runs only."""
        return {
            "status": self.status.value,
            "reasons": list(self.reasons),
            **({} if policy is None else {"health_policy": policy}),
            "exit_code": self.exit_code(policy or "strict"),
        }

    @classmethod
    def succeeded(cls, reasons: Iterable[str] = ()) -> RunOutcome:
        return cls(OutcomeStatus.SUCCEEDED, tuple(reasons))

    @classmethod
    def failed(cls, reasons: Iterable[str]) -> RunOutcome:
        return cls(OutcomeStatus.FAILED, tuple(reasons) or ("the run failed",))


def estimation_outcome(
    health: SamplerHealth | None,
    *,
    quality_status: str | None = None,
    quality_warnings: Iterable[str] = (),
) -> RunOutcome:
    """Derive one estimation verdict from sampler health and the quality screen.

    The strict sampler-health decision qualifies inference. The advisory quality
    screen contributes its warnings as reasons, and a screen that could not
    assess the fit at all (``failed``) keeps the run from counting as succeeded.
    """
    from kinedym.estimation_qualification import health_failed

    reasons: list[str] = []
    for reason in (*(() if health is None else health.reasons), *quality_warnings):
        if reason not in reasons:
            reasons.append(reason)
    if health_failed(health) or quality_status == "failed":
        return RunOutcome(
            OutcomeStatus.UNQUALIFIED,
            tuple(reasons) or ("convergence qualification failed",),
        )
    if health is None:
        reasons.insert(0, "inference qualification was not assessed")
    return RunOutcome.succeeded(reasons)
