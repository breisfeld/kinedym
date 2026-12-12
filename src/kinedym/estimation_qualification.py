"""Shared estimation qualification: diagnostics, health, and the CLI flag.

Kernel runners import this module so health, adaptive stop, and
``inference_qualified`` cannot silently diverge. Public result types still
re-export ``SamplerHealth`` from ``kinedym.hierarchical``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, Protocol

import numpy as np

from kinedym.ir import ModelIR

DEFAULT_CONSECUTIVE_PRECISION_PASSES = 2
PRECISION_ALIASES = (
    ("r_hat_threshold", "convergence_rhat_max"),
    ("ess_threshold", "convergence_ess_min"),
    ("mcse_sd_ratio_threshold", "convergence_mcse_sd_max"),
)


class InferenceQualification(StrEnum):
    """Outcome of the convergence checks for a completed estimation."""

    QUALIFIED = "qualified"
    UNQUALIFIED = "unqualified"
    UNASSESSED = "unassessed"

    @classmethod
    def from_flag(cls, qualified: bool | None) -> InferenceQualification:
        if qualified is None:
            return cls.UNASSESSED
        return cls.QUALIFIED if qualified else cls.UNQUALIFIED

    @property
    def label(self) -> str:
        return f"Inference {self.value}"


class QualifiedFlag(Protocol):
    """A precision checkpoint or any object with a boolean ``qualified`` flag."""

    @property
    def qualified(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class PrecisionDecision:
    draws_per_chain: int
    qualified: bool

    def to_json(self) -> dict[str, object]:
        return {"draws_per_chain": self.draws_per_chain, "qualified": self.qualified}


def precision_stop_reason(draws: int, cap: int | None) -> str:
    if cap is None:
        return "fixed_budget"
    return "draw_cap" if draws >= cap else "precision_met"


@dataclass(frozen=True, slots=True)
class SamplerHealth:
    """Explicit convergence decision retained with an estimation result."""

    status: str
    reasons: tuple[str, ...]
    max_r_hat: float | None
    min_bulk_ess: float | None
    min_tail_ess: float | None
    max_mcse_sd_ratio: float | None
    divergences: int | None
    max_tree_depth_saturations: int | None
    r_hat_threshold: float = 1.01
    ess_threshold: float = 400.0
    mcse_sd_ratio_threshold: float = 0.05
    #: Random-walk only: fraction of proposals (across all sweeps) rejected
    #: for a non-finite density -- an ODE solve failure or a prior-support
    #: violation. ``None`` for NUTS/HMC, where this concept doesn't apply.
    nonfinite_proposal_rate: float | None = None
    nonfinite_proposal_rate_threshold: float = 0.5
    min_retained_block_acceptance: float | None = None
    max_retained_block_acceptance: float | None = None
    low_block_acceptance_threshold: float = 0.05
    high_block_acceptance_threshold: float = 0.95
    event_occupancy: Mapping[str, int] = field(default_factory=dict)
    tail_ess_threshold: float | None = None


@dataclass(frozen=True, slots=True)
class _ConvergenceDiagnostics:
    r_hat: Mapping[str, float]
    bulk_ess: Mapping[str, float]
    tail_ess: Mapping[str, float]
    mcse_mean: Mapping[str, float]


def consecutive_precision_met(
    checkpoints: Sequence[QualifiedFlag | bool],
    *,
    required: int = DEFAULT_CONSECUTIVE_PRECISION_PASSES,
) -> bool:
    """Whether the last ``required`` precision checks all passed."""
    if required < 1:
        raise ValueError("required consecutive precision passes must be at least 1")
    if len(checkpoints) < required:
        return False
    recent = checkpoints[-required:]
    flags: list[bool] = []
    for item in recent:
        flags.append(item if isinstance(item, bool) else item.qualified)
    return all(flags)


def align_precision_protocol(result: dict[str, int | float | bool | str]) -> None:
    """Keep health thresholds and adaptive-stop gates on one protocol."""
    for health_name, stop_name in PRECISION_ALIASES:
        health = result.get(health_name)
        stop = result.get(stop_name)
        if health is not None and stop is not None and health != stop:
            raise ValueError(
                f"{health_name} and {stop_name} must match; "
                "use the convergence_* precision protocol"
            )
        if health is not None and stop is None:
            result[stop_name] = health
        elif stop is not None and health is None:
            result[health_name] = stop
    if "convergence_ess_min" in result and "convergence_tail_ess_min" not in result:
        result["convergence_tail_ess_min"] = result["convergence_ess_min"]
    elif "ess_threshold" in result and "convergence_tail_ess_min" not in result:
        result["convergence_tail_ess_min"] = result["ess_threshold"]


def health_failed(health: SamplerHealth | None) -> bool:
    """Whether a health record should fail a strict CLI health gate."""
    return health is not None and health.status == "fail"


def inference_qualified(health: SamplerHealth | None) -> bool | None:
    """CLI ``inference_qualified``: health is present and did not fail."""
    if health is None:
        return None
    return not health_failed(health)


def flatten_site_diagnostic_samples(
    site_samples: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Split per-site draws into scalar-chain arrays on the reported scale.

    Positive sites are already exponentiated by the caller. Vector eta sites
    become ``name[i]`` entries so R-hat, ESS, and MCSE match the values a
    scientist reads on the result, not the sampler's unconstrained ``q``.
    """
    diagnostic_samples: dict[str, np.ndarray] = {}
    posterior_sd: dict[str, float] = {}
    for name, samples in site_samples.items():
        coordinates = samples.shape[2] if samples.ndim == 3 else 1
        for coordinate in range(coordinates):
            coordinate_samples = (
                samples[:, :, coordinate] if samples.ndim == 3 else samples
            )
            diagnostic_name = name if coordinates == 1 else f"{name}[{coordinate}]"
            diagnostic_samples[diagnostic_name] = coordinate_samples
            posterior_sd[diagnostic_name] = float(np.std(coordinate_samples, ddof=1))
    return diagnostic_samples, posterior_sd


def arviz_diagnostics(
    samples: Mapping[str, np.ndarray],
) -> _ConvergenceDiagnostics:
    """Calculate all scalar-chain diagnostics from one ``InferenceData``."""
    from kinedym.inference_data import build_inference_data, require_arviz

    if not samples:
        return _ConvergenceDiagnostics({}, {}, {}, {})
    values = {name: np.asarray(array, dtype=float) for name, array in samples.items()}
    invalid_dimensions = {
        name: array.shape for name, array in values.items() if array.ndim != 2
    }
    if invalid_dimensions:
        raise ValueError(
            "convergence diagnostics require (chain, draw) values; got "
            f"{invalid_dimensions}"
        )
    shapes = {array.shape for array in values.values()}
    if len(shapes) != 1:
        raise ValueError(
            "all convergence-diagnostic variables must share chain/draw shape"
        )
    chain_count, draws = next(iter(shapes))
    if chain_count < 2 or draws < 4:
        return _ConvergenceDiagnostics({}, {}, {}, {})

    # ArviZ reports NaN R-hat and a nominal full ESS for a constant array.
    # Preserve Kinedym's established failed-health meaning for this degenerate
    # input while delegating every nondegenerate calculation to ArviZ.
    constant_names = {
        name
        for name, array in values.items()
        if np.all(np.isfinite(array)) and np.ptp(array) == 0.0
    }
    arviz_values = {
        name: array for name, array in values.items() if name not in constant_names
    }
    diagnostics: dict[str, dict[str, float]] = {
        "r_hat": {name: float("inf") for name in constant_names},
        "bulk_ess": dict.fromkeys(constant_names, 0.0),
        "tail_ess": dict.fromkeys(constant_names, 0.0),
        "mcse_mean": {},
    }
    if arviz_values:
        inference_data = build_inference_data(posterior=arviz_values)
        az = require_arviz()
        datasets = {
            "r_hat": az.rhat(inference_data, method="rank"),
            "bulk_ess": az.ess(inference_data, method="bulk"),
            "tail_ess": az.ess(inference_data, method="tail"),
            "mcse_mean": az.mcse(inference_data, method="mean"),
        }
        for diagnostic_name, dataset in datasets.items():
            diagnostics[diagnostic_name].update(
                {name: float(np.asarray(dataset[name]).item()) for name in arviz_values}
            )
    return _ConvergenceDiagnostics(
        r_hat=diagnostics["r_hat"],
        bulk_ess=diagnostics["bulk_ess"],
        tail_ess=diagnostics["tail_ess"],
        mcse_mean=diagnostics["mcse_mean"],
    )


def assess_sampler_health(
    r_hat: Mapping[str, float],
    bulk_ess: Mapping[str, float],
    tail_ess: Mapping[str, float],
    mcse_mean: Mapping[str, float],
    posterior_sd: Mapping[str, float],
    *,
    divergences: int | None,
    max_tree_depth_saturations: Sequence[int] | np.ndarray | None,
    sampler: str,
    nonfinite_proposals: int | None = None,
    total_proposals: int | None = None,
    retained_block_acceptance: Sequence[Sequence[float]] | np.ndarray | None = None,
    r_hat_threshold: float = 1.01,
    ess_threshold: float = 400.0,
    tail_ess_threshold: float | None = None,
    mcse_sd_ratio_threshold: float = 0.05,
    nonfinite_proposal_rate_threshold: float = 0.5,
    low_block_acceptance_threshold: float = 0.05,
    high_block_acceptance_threshold: float = 0.95,
    hierarchical: bool = False,
    declared_root_events: Sequence[str] | None = None,
    terminal_root_events: Sequence[str] | None = None,
    event_occupancy: Mapping[str, int] | None = None,
    event_occupancy_reason: str | None = None,
) -> SamplerHealth:
    """Turn sampler diagnostics into a conservative, reproducible decision."""
    failures: list[str] = []
    warnings: list[str] = []
    effective_tail_threshold = (
        ess_threshold if tail_ess_threshold is None else tail_ess_threshold
    )
    if any(
        not np.isfinite(value)
        for mapping in (r_hat, bulk_ess, tail_ess, mcse_mean)
        for value in mapping.values()
    ):
        # A non-finite diagnostic (a collapsed or fully divergent chain) makes
        # every threshold comparison below meaningless -- max()/min() over a
        # NaN-containing collection can silently pick a finite value and
        # report a misleadingly healthy status. Fail explicitly instead.
        return SamplerHealth(
            status="fail",
            reasons=("convergence diagnostics contain non-finite values",),
            max_r_hat=None,
            min_bulk_ess=None,
            min_tail_ess=None,
            max_mcse_sd_ratio=None,
            divergences=divergences,
            max_tree_depth_saturations=None,
            r_hat_threshold=r_hat_threshold,
            ess_threshold=ess_threshold,
            tail_ess_threshold=effective_tail_threshold,
            mcse_sd_ratio_threshold=mcse_sd_ratio_threshold,
            nonfinite_proposal_rate_threshold=nonfinite_proposal_rate_threshold,
        )
    max_r_hat = max(r_hat.values()) if r_hat else None
    min_bulk_ess = min(bulk_ess.values()) if bulk_ess else None
    min_tail_ess = min(tail_ess.values()) if tail_ess else None
    ratios = {
        name: mcse / posterior_sd[name]
        for name, mcse in mcse_mean.items()
        if name in posterior_sd
        and np.isfinite(posterior_sd[name])
        and posterior_sd[name] > 0.0
    }
    max_mcse_sd_ratio = max(ratios.values()) if ratios else None
    saturation_count = (
        sum(int(value) for value in max_tree_depth_saturations)
        if max_tree_depth_saturations is not None
        else None
    )

    if max_r_hat is None:
        failures.append(
            "R-hat is unavailable; use at least two sufficiently long chains"
        )
    elif max_r_hat > r_hat_threshold:
        failures.append(f"maximum R-hat {max_r_hat:.4g} exceeds {r_hat_threshold:.4g}")
    if min_bulk_ess is None:
        failures.append("bulk ESS is unavailable")
    elif min_bulk_ess < ess_threshold:
        failures.append(
            f"minimum bulk ESS {min_bulk_ess:.4g} is below {ess_threshold:.4g}"
        )
    if min_tail_ess is None:
        failures.append("tail ESS is unavailable")
    elif min_tail_ess < effective_tail_threshold:
        failures.append(
            f"minimum tail ESS {min_tail_ess:.4g} is below "
            f"{effective_tail_threshold:.4g}"
        )
    if max_mcse_sd_ratio is None:
        failures.append("MCSE relative to posterior SD is unavailable")
    elif max_mcse_sd_ratio > mcse_sd_ratio_threshold:
        failures.append(
            "maximum MCSE/posterior-SD ratio "
            f"{max_mcse_sd_ratio:.4g} exceeds {mcse_sd_ratio_threshold:.4g}"
        )
    if divergences is not None and divergences > 0:
        failures.append(f"{divergences} divergent transition(s) detected")
    if saturation_count is not None and saturation_count > 0:
        warnings.append(
            f"{saturation_count} transition(s) reached the maximum tree depth"
        )
    if hierarchical and sampler in {"random_walk", "demetropolisz"}:
        warnings.append(
            f"native hierarchical {sampler} calibration remains experimental"
        )
    occupancy = dict(event_occupancy) if event_occupancy is not None else {}
    if event_occupancy_reason is not None:
        warnings.append(f"root event evidence unavailable. {event_occupancy_reason}")
    if declared_root_events is not None and event_occupancy is not None:
        terminal = set(terminal_root_events or ())
        for name in declared_root_events:
            if name in terminal:
                continue
            if occupancy.get(name, 0) <= 0:
                warnings.append(
                    f"declared root event {name!r} was not observed "
                    "in the replayed retained draws"
                )
    block_acceptance = (
        np.asarray(retained_block_acceptance, dtype=float).reshape(-1)
        if retained_block_acceptance is not None
        else np.asarray([], dtype=float)
    )
    block_acceptance = block_acceptance[np.isfinite(block_acceptance)]
    min_block_acceptance = (
        float(np.min(block_acceptance)) if block_acceptance.size else None
    )
    max_block_acceptance = (
        float(np.max(block_acceptance)) if block_acceptance.size else None
    )
    if (
        min_block_acceptance is not None
        and min_block_acceptance < low_block_acceptance_threshold
    ):
        warnings.append(
            "minimum retained block acceptance "
            f"{min_block_acceptance:.1%} is below the gross-pathology threshold "
            f"{low_block_acceptance_threshold:.1%}"
        )
    if (
        max_block_acceptance is not None
        and max_block_acceptance > high_block_acceptance_threshold
    ):
        warnings.append(
            "maximum retained block acceptance "
            f"{max_block_acceptance:.1%} exceeds the gross-pathology threshold "
            f"{high_block_acceptance_threshold:.1%}"
        )
    nonfinite_proposal_rate = (
        nonfinite_proposals / total_proposals
        if nonfinite_proposals is not None and total_proposals
        else None
    )
    if (
        nonfinite_proposal_rate is not None
        and nonfinite_proposal_rate > nonfinite_proposal_rate_threshold
    ):
        warnings.append(
            f"{nonfinite_proposals} of {total_proposals} proposals "
            f"({nonfinite_proposal_rate:.1%}) were rejected for a non-finite "
            "density (an ODE solve failure or a prior-support violation)"
        )

    reasons = (*failures, *warnings)
    status = "fail" if failures else "warning" if warnings else "pass"
    return SamplerHealth(
        status=status,
        reasons=reasons,
        max_r_hat=max_r_hat,
        min_bulk_ess=min_bulk_ess,
        min_tail_ess=min_tail_ess,
        max_mcse_sd_ratio=max_mcse_sd_ratio,
        divergences=divergences,
        max_tree_depth_saturations=saturation_count,
        r_hat_threshold=r_hat_threshold,
        ess_threshold=ess_threshold,
        tail_ess_threshold=effective_tail_threshold,
        mcse_sd_ratio_threshold=mcse_sd_ratio_threshold,
        nonfinite_proposal_rate=nonfinite_proposal_rate,
        nonfinite_proposal_rate_threshold=nonfinite_proposal_rate_threshold,
        min_retained_block_acceptance=min_block_acceptance,
        max_retained_block_acceptance=max_block_acceptance,
        low_block_acceptance_threshold=low_block_acceptance_threshold,
        high_block_acceptance_threshold=high_block_acceptance_threshold,
        event_occupancy=occupancy,
    )


EventSignatureRecorder = Callable[[int, tuple[str, ...]], None]


@dataclass(frozen=True, slots=True)
class EventOccupancyEvidence:
    """Root coverage for a deterministic slice of fitted group trajectories."""

    status: Literal["observed", "unsampled", "unavailable"]
    draw_indices: tuple[int, ...]
    chain_count: int
    group_labels: tuple[str, ...]
    trajectory_count: int
    counts: Mapping[str, int]
    reason: str | None = None
    by_group: Mapping[str, Mapping[str, int]] = field(default_factory=dict)

    def to_json(self) -> dict[str, object]:
        return {
            "status": self.status,
            "draw_indices": list(self.draw_indices),
            "chain_count": self.chain_count,
            "group_labels": list(self.group_labels),
            "trajectory_count": self.trajectory_count,
            "counts": dict(self.counts),
            "reason": self.reason,
            "by_group": {
                group: dict(counts) for group, counts in self.by_group.items()
            },
        }


def posterior_root_event_occupancy(
    model: ModelIR,
    positions: np.ndarray,
    group_indices: tuple[int, ...],
    group_labels: tuple[str, ...],
    replay: Callable[[np.ndarray, EventSignatureRecorder], bool],
) -> EventOccupancyEvidence | None:
    """Count root presence once per replayed chain/draw/group trajectory."""
    if not model.root_events:
        return None
    chains, draws = positions.shape[:2]
    if not chains or not draws or not group_indices:
        return EventOccupancyEvidence(
            "unsampled", (), chains, group_labels, 0, {}, "no fitted trajectories"
        )
    # Bound the extra solver work for long chains and include both endpoints.
    indices = tuple(int(index) for index in np.linspace(0, draws - 1, min(8, draws)))
    counts = {event.name: 0 for event in model.root_events}
    group_counts = {group: counts.copy() for group in group_indices}
    trajectory_count = 0
    for chain in range(chains):
        for draw in indices:
            group_signatures: dict[int, tuple[str, ...]] = {}
            valid = replay(positions[chain, draw], group_signatures.__setitem__)
            if not valid or any(
                group not in group_signatures for group in group_indices
            ):
                return EventOccupancyEvidence(
                    "unavailable",
                    indices,
                    chains,
                    group_labels,
                    trajectory_count,
                    {},
                    f"could not replay fitted root evidence at "
                    f"chain {chain}, draw {draw}",
                )
            for group in group_indices:
                for name in set(group_signatures[group]):
                    group_counts[group][name] += 1
                    counts[name] += 1
                trajectory_count += 1
    return EventOccupancyEvidence(
        "observed",
        indices,
        chains,
        group_labels,
        trajectory_count,
        counts,
        by_group={
            label: group_counts[group]
            for label, group in zip(group_labels, group_indices, strict=True)
        },
    )


# Private names used by hierarchical estimation and sampling.
_arviz_diagnostics = arviz_diagnostics
_assess_sampler_health = assess_sampler_health
_flatten_site_diagnostic_samples = flatten_site_diagnostic_samples
