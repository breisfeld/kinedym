"""Transport-neutral serial execution adapter (plan task E15).

Section 4.4 of the complex-ODE estimation acceleration handoff
(``code_reviews/complex_ode_estimation_acceleration_handoff_20260915.md``)
defines a logical, transport-neutral protocol -- ``prepare`` /
``evaluate_batch`` / ``commit`` / ``discard`` / ``close`` -- so a future
local-process (E16) or MPI (E17) adapter can dispatch independent
*group*-level ODE solves the same way this serial one does, without embedding
MPI (or any transport) in the numerical target, the sampler's math, or the
solver ABI. This module implements **only** the serial adapter: a same-process
executor whose "worker" is this process, dispatching each task through the
same production primitive (``_native_predictions``)
``_estimate_random_walk``'s own group-prediction cache uses -- not a
reimplementation of it.

Deliberately out of scope here: an abstract scheduler framework, any actual
distribution, and any change to sampler transitions or acceptance math (rule
9 of the handoff: "Keep the sampler coordinator authoritative for proposal
generation, acceptance decisions and accepted-state versions"). This executor
holds no acceptance logic and no candidate cache of its own; it only answers
"solve this group at these parameters," stateless per call except for the
version bookkeeping described below.

No ``mpi4py`` import appears anywhere in this module, in the numerical
target, or in the solver ABI.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from kinedym.backends.native_ode import dataset_predictions
from kinedym.hierarchical import (
    HierarchicalDataset,
    PreparedEstimationTask,
    _native_predictions,
)

__all__ = [
    "CheckpointState",
    "CommitAck",
    "CommitRequest",
    "DiscardAck",
    "DiscardRequest",
    "EvaluateBatchReply",
    "EvaluateBatchRequest",
    "GroupResult",
    "GroupTask",
    "GroupTaskID",
    "InfrastructureError",
    "PrepareAck",
    "SerialExecutor",
    "StaleVersionError",
    "WorkerConfiguration",
    "group_tasks_for_proposal",
    "manifest_identity",
    "validate_reply",
]


class InfrastructureError(RuntimeError):
    """A protocol/transport-level failure (bad request, closed executor,
    mismatched manifest, unknown group). Never a numerical result -- section
    4.4: "Worker crashes, network errors, missing tasks and timeouts cannot
    become ``log_target = -inf``." Distinct from a numerically failed
    proposal, which is always a normal ``GroupResult`` with ``status ==
    "solver_failed"``, never an exception.
    """


class StaleVersionError(InfrastructureError):
    """Raised when a request's ``accepted_state_version`` does not match the
    executor's current committed version -- a coordination bug to surface
    immediately, not silently reinterpret as a numerical failure.
    """


@dataclass(frozen=True, slots=True)
class WorkerConfiguration:
    """Resource caps for one worker. Serial execution has exactly one worker;
    the field still exists so E16/E17 share this dataclass unchanged.
    """

    blas_threads: int = 1
    solver_threads: int = 1
    worker_id: int = 0

    def __post_init__(self) -> None:
        if self.blas_threads < 1 or self.solver_threads < 1:
            raise ValueError("thread caps must be at least 1")


@dataclass(frozen=True, slots=True)
class PrepareAck:
    """Capability/hash acknowledgement returned by ``prepare``."""

    manifest_id: str
    worker_id: int
    ready: bool


@dataclass(frozen=True, slots=True)
class GroupTaskID:
    """Stable task identity: never re-derived from list position or arrival
    order, so a reply can always be matched back to its request by key.
    """

    run_id: str
    chain: int
    proposal_id: int
    group: int


@dataclass(frozen=True, slots=True)
class GroupTask:
    """One independent group ODE solve at fixed physical parameters.

    ``parameters`` holds the group's already-assembled physical parameter
    values (one float per active effect, e.g. ``{"ka": 1.2, "ke": 0.2}``) --
    the coordinator (not this executor) owns prior/hierarchy assembly, per
    rule 9. Group-specific covariates are resolved from the prepared
    manifest's dataset using ``task_id.group``, not passed here, so a task
    cannot silently disagree with the manifest about which group it is.
    """

    task_id: GroupTaskID
    parameters: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class GroupResult:
    """One task's result. ``status == "solver_failed"`` is a normal,
    expected outcome (an infeasible proposal), never an exception; the
    identity fields always echo ``task_id`` so a reply is self-describing
    even out of order.
    """

    task_id: GroupTaskID
    status: str
    predictions: np.ndarray | None
    failure_message: str | None
    model_evaluations: int

    def __post_init__(self) -> None:
        if self.status not in {"ok", "solver_failed"}:
            raise ValueError(f"unknown group result status: {self.status!r}")


@dataclass(frozen=True, slots=True)
class EvaluateBatchRequest:
    """A batch of independent group tasks for one fixed proposal."""

    manifest_id: str
    accepted_state_version: int
    tasks: tuple[GroupTask, ...]

    def __post_init__(self) -> None:
        ids = [task.task_id for task in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate task id in one evaluate_batch request")


@dataclass(frozen=True, slots=True)
class EvaluateBatchReply:
    """Echoes the request's identity/version fields. ``results`` is keyed by
    ``GroupTaskID``, not positional, so a reordered/duplicated/incomplete
    reply is a dict-shape mismatch a caller can check directly (see
    ``validate_reply``), not a silent misalignment.
    """

    manifest_id: str
    accepted_state_version: int
    results: Mapping[GroupTaskID, GroupResult]


def validate_reply(request: EvaluateBatchRequest, reply: EvaluateBatchReply) -> None:
    """Raise ``InfrastructureError`` if ``reply`` does not answer exactly
    ``request`` -- every requested task id present exactly once, no extras,
    each result's own ``task_id`` agreeing with the dict key it is stored
    under (owner review, 2026-09-15: checking only the key *set* lets two
    results be silently swapped between their keys -- same set of keys,
    wrong data under each), and matching identity/version fields. A
    coordinator (E15's caller, or a future E16/E17 one) is expected to call
    this before trusting a reply.
    """
    if reply.manifest_id != request.manifest_id:
        raise InfrastructureError(
            f"reply manifest_id {reply.manifest_id!r} does not match "
            f"request manifest_id {request.manifest_id!r}"
        )
    if reply.accepted_state_version != request.accepted_state_version:
        raise InfrastructureError(
            "reply accepted_state_version does not match the request"
        )
    expected = {task.task_id for task in request.tasks}
    got = set(reply.results.keys())
    if got != expected:
        missing = expected - got
        extra = got - expected
        raise InfrastructureError(
            f"reply does not match request tasks: missing={missing} extra={extra}"
        )
    misassigned = [
        (key, result.task_id)
        for key, result in reply.results.items()
        if result.task_id != key
    ]
    if misassigned:
        raise InfrastructureError(
            f"reply result(s) stored under the wrong key: {misassigned}"
        )


@dataclass(frozen=True, slots=True)
class CommitRequest:
    version: int
    proposal_id: int


@dataclass(frozen=True, slots=True)
class CommitAck:
    version: int
    proposal_id: int


@dataclass(frozen=True, slots=True)
class DiscardRequest:
    version: int
    proposal_id: int


@dataclass(frozen=True, slots=True)
class DiscardAck:
    version: int
    proposal_id: int


#: ``CheckpointState.schema``'s only currently-defined value; bumped whenever
#: the checkpoint payload's shape changes incompatibly.
CHECKPOINT_SCHEMA = 1


@dataclass(frozen=True, slots=True)
class CheckpointState:
    """Schema and consistent boundary for a restartable serial-execution
    checkpoint (section 4.4: "Save accepted parameters, RNG state,
    adaptation/freeze state, chain position, retained output position,
    diagnostic accounting and source/data/settings identities.").

    This is a schema only: nothing in this module writes or reads one from
    ``_estimate_random_walk``, which does not checkpoint today and is not
    changed by this task (rule 9; "Add only the narrow state-export seam
    needed; do not redesign inference results or change transition
    mathematics."). Every field is plain, JSON-safe data -- never a live
    solver object, C pointer, or MPI communicator; native contexts must be
    rebuilt from ``source_manifest_id`` on restart, never pickled.

    Owner review (2026-09-15): an earlier version of this schema recorded
    ``kernel_frozen`` (a bare boolean) as its only adaptation-related field,
    which is not enough to resume the *same* transition kernel -- the
    adapted proposal scale/covariance the kernel actually uses were missing.
    ``adapted_proposal_scale``/``adapted_block_covariance``/
    ``proposal_blocks``/``covariance_fallback_by_block``/``warmup_schedule``
    below mirror ``HierarchicalEstimateResult``'s own already-public
    ``final_marginal_proposal_sd``/``final_block_covariance``/
    ``proposal_blocks``/``covariance_fallback_by_block``/``warmup_schedule``
    fields (same shapes, reused rather than reinvented), closing that gap.
    This still is not declared a *complete* or *final* schema: E16 is where
    checkpoint/restart is actually implemented and where any further
    ``sampling.py``-internal running-adaptation state this schema does not
    yet name would need to be added, once that implementation inspects the
    sampler's live adaptation state directly rather than only its settled
    per-chain result fields.
    """

    schema: int
    source_manifest_id: str
    accepted_positions: Mapping[int, tuple[float, ...]]
    rng_states: Mapping[int, Mapping[str, object]]
    chain_draw_position: Mapping[int, int]
    retained_output_position: Mapping[int, int]
    kernel_frozen: Mapping[int, bool]
    #: Per chain, marginal proposal SD per coordinate. Mirrors
    #: ``HierarchicalEstimateResult.final_marginal_proposal_sd``.
    adapted_proposal_scale: Mapping[int, tuple[float, ...]]
    #: Per chain: one covariance matrix per proposal block, each a tuple of
    #: rows of floats. Mirrors
    #: ``HierarchicalEstimateResult.final_block_covariance``.
    adapted_block_covariance: Mapping[int, tuple[tuple[tuple[float, ...], ...], ...]]
    #: Coordinate indices grouped into proposal blocks; shared across
    #: chains (the block structure is fixed by the coordinate space, not
    #: adapted per chain). Mirrors
    #: ``HierarchicalEstimateResult.proposal_blocks``.
    proposal_blocks: tuple[tuple[int, ...], ...]
    #: Per chain, one entry per block: ``None`` if that block's covariance
    #: adaptation used its normal estimate, else the recorded fallback
    #: reason. Mirrors
    #: ``HierarchicalEstimateResult.covariance_fallback_by_block``.
    covariance_fallback_by_block: Mapping[int, tuple[str | None, ...]]
    #: ``(warmup_sweeps, freeze_sweep, retained_sweeps)`` or ``None``.
    #: Mirrors ``HierarchicalEstimateResult.warmup_schedule``.
    warmup_schedule: tuple[int, int, int] | None
    diagnostic_counters: Mapping[str, int]

    def to_json(self) -> dict[str, object]:
        """A plain, ``json.dumps``-safe dict (dict keys become strings)."""
        return {
            "schema": self.schema,
            "source_manifest_id": self.source_manifest_id,
            "accepted_positions": {
                str(chain): list(position)
                for chain, position in self.accepted_positions.items()
            },
            "rng_states": {
                str(chain): dict(state) for chain, state in self.rng_states.items()
            },
            "chain_draw_position": {
                str(chain): value for chain, value in self.chain_draw_position.items()
            },
            "retained_output_position": {
                str(chain): value
                for chain, value in self.retained_output_position.items()
            },
            "kernel_frozen": {
                str(chain): value for chain, value in self.kernel_frozen.items()
            },
            "adapted_proposal_scale": {
                str(chain): list(scale)
                for chain, scale in self.adapted_proposal_scale.items()
            },
            "adapted_block_covariance": {
                str(chain): [[list(row) for row in block] for block in blocks]
                for chain, blocks in self.adapted_block_covariance.items()
            },
            "proposal_blocks": [list(block) for block in self.proposal_blocks],
            "covariance_fallback_by_block": {
                str(chain): list(fallback)
                for chain, fallback in self.covariance_fallback_by_block.items()
            },
            "warmup_schedule": (
                list(self.warmup_schedule) if self.warmup_schedule is not None else None
            ),
            "diagnostic_counters": dict(self.diagnostic_counters),
        }

    @staticmethod
    def from_json(payload: Mapping[str, object]) -> CheckpointState:
        schema = payload.get("schema")
        if schema != CHECKPOINT_SCHEMA:
            raise ValueError(
                f"unsupported checkpoint schema {schema!r}, expected "
                f"{CHECKPOINT_SCHEMA!r}"
            )
        source_manifest_id = payload.get("source_manifest_id")
        if not isinstance(source_manifest_id, str) or not source_manifest_id:
            raise ValueError("checkpoint.source_manifest_id must be a non-empty string")
        accepted_positions = _require_mapping(payload, "accepted_positions")
        rng_states = _require_mapping(payload, "rng_states")
        chain_draw_position = _require_mapping(payload, "chain_draw_position")
        retained_output_position = _require_mapping(payload, "retained_output_position")
        kernel_frozen = _require_mapping(payload, "kernel_frozen")
        adapted_proposal_scale = _require_mapping(payload, "adapted_proposal_scale")
        adapted_block_covariance = _require_mapping(payload, "adapted_block_covariance")
        proposal_blocks = _require_sequence(payload, "proposal_blocks")
        covariance_fallback_by_block = _require_mapping(
            payload, "covariance_fallback_by_block"
        )
        warmup_schedule_payload = payload.get("warmup_schedule")
        if warmup_schedule_payload is not None and not isinstance(
            warmup_schedule_payload, Sequence
        ):
            raise ValueError("checkpoint.warmup_schedule must be an array or null")
        diagnostic_counters = _require_mapping(payload, "diagnostic_counters")
        return CheckpointState(
            schema=schema,
            source_manifest_id=source_manifest_id,
            accepted_positions={
                int(chain): tuple(float(v) for v in cast("Sequence[float]", position))
                for chain, position in accepted_positions.items()
            },
            rng_states={
                int(chain): dict(cast("Mapping[str, object]", state))
                for chain, state in rng_states.items()
            },
            chain_draw_position={
                int(chain): int(cast(int, value))
                for chain, value in chain_draw_position.items()
            },
            retained_output_position={
                int(chain): int(cast(int, value))
                for chain, value in retained_output_position.items()
            },
            kernel_frozen={
                int(chain): bool(value) for chain, value in kernel_frozen.items()
            },
            adapted_proposal_scale={
                int(chain): tuple(float(v) for v in cast("Sequence[float]", scale))
                for chain, scale in adapted_proposal_scale.items()
            },
            adapted_block_covariance={
                int(chain): tuple(
                    tuple(tuple(float(v) for v in row) for row in block)
                    for block in cast("Sequence[Sequence[Sequence[float]]]", blocks)
                )
                for chain, blocks in adapted_block_covariance.items()
            },
            proposal_blocks=tuple(
                tuple(int(v) for v in cast("Sequence[int]", block))
                for block in proposal_blocks
            ),
            covariance_fallback_by_block={
                int(chain): tuple(cast("Sequence[str | None]", fallback))
                for chain, fallback in covariance_fallback_by_block.items()
            },
            warmup_schedule=(
                cast(
                    "tuple[int, int, int]",
                    tuple(
                        int(v) for v in cast("Sequence[int]", warmup_schedule_payload)
                    ),
                )
                if warmup_schedule_payload is not None
                else None
            ),
            diagnostic_counters={
                str(name): int(cast(int, value))
                for name, value in diagnostic_counters.items()
            },
        )


def _require_mapping(payload: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"checkpoint.{key} must be an object")
    return value


def _require_sequence(payload: Mapping[str, object], key: str) -> Sequence[object]:
    value = payload.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"checkpoint.{key} must be an array")
    return value


def _solver_options_identity(solver_options: Any) -> dict[str, object]:
    return {"type": type(solver_options).__name__, **dataclasses.asdict(solver_options)}


def manifest_identity(manifest: PreparedEstimationTask) -> str:
    """A stricter identity than ``manifest.cache_key`` for worker/task dispatch.

    ``cache_key`` (``kinedym.hierarchical.PreparedEstimationTask``) is
    deliberately coarse -- built for *compiled-artifact* reuse, it records
    array *shapes*, not values, and its own docstring says observation
    values are "omitted as well". It also has no field for covariates at
    all. Two manifests with the same structural shape but different
    covariate values -- or different grouping/index arrays -- therefore
    share a ``cache_key``, which is unsafe as a *worker* identity:
    ``evaluate_batch``'s only defense against a stale or wrong worker is
    comparing ``manifest_id``. Owner review (2026-09-15) reproduced two
    workers silently accepting each other's requests despite different
    ODE-driving covariates, producing different predictions under the same
    ``cache_key``. This hashes the actual data one group solve depends on
    (covariate values, the dataset's grouping/index arrays, solver settings)
    on top of ``cache_key`` itself, so a mismatch on any of them changes the
    identity a worker/request must agree on.
    """

    def values(array: object) -> list[object]:
        return cast("list[object]", np.asarray(array).tolist())

    dataset = manifest.dataset
    payload = {
        "cache_key": manifest.cache_key,
        "covariates": {
            name: values(array) for name, array in sorted(dataset.covariates.items())
        },
        "individual_of_observation": values(dataset.individual_of_observation),
        "time_index_of_observation": values(dataset.time_index_of_observation),
        "output_index_of_observation": values(dataset.output_index_of_observation),
        "unique_times": values(dataset.unique_times),
        "trials": values(dataset.trials) if dataset.trials is not None else None,
        "solver_options": _solver_options_identity(manifest.solver_options),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _frozen_array(values: np.ndarray) -> np.ndarray:
    copied = np.array(values, copy=True)
    copied.flags.writeable = False
    return copied


def _snapshot_dataset(dataset: HierarchicalDataset) -> HierarchicalDataset:
    """A worker-owned, mutation-proof copy of every solve-driving input.

    ``PreparedEstimationTask``/``HierarchicalDataset`` are frozen
    dataclasses, but frozen only blocks attribute *reassignment* -- it does
    not stop a caller from mutating a numpy array or dict *in place* after
    handing it to ``prepare()`` (owner review, 2026-09-15: a caller
    mutating a covariate array after prepare silently changed predictions,
    with the stale manifest_id computed at prepare time still accepted).
    Every array is copied and marked read-only (mutation raises, rather
    than silently succeeding against a copy nobody reads) so this
    executor's own state can never drift out from under the caller's
    object, in either direction.
    """
    return dataclasses.replace(
        dataset,
        times=_frozen_array(dataset.times),
        observations=_frozen_array(dataset.observations),
        individual_of_observation=_frozen_array(dataset.individual_of_observation),
        time_index_of_observation=_frozen_array(dataset.time_index_of_observation),
        unique_times=_frozen_array(dataset.unique_times),
        output_index_of_observation=_frozen_array(dataset.output_index_of_observation),
        trials=(None if dataset.trials is None else _frozen_array(dataset.trials)),
        covariates={
            name: _frozen_array(values) for name, values in dataset.covariates.items()
        },
        truth=dict(dataset.truth),
        noise_scales_by_output=dict(dataset.noise_scales_by_output),
    )


@dataclass
class SerialExecutor:
    """Same-process serial implementation of the section-4.4 protocol.

    A "worker" for this adapter is this process: ``prepare`` builds
    worker-local state (a prepared-RHS numeric plan, when requested) fresh
    from the manifest, never by capturing a live closure over
    ``_estimate_random_walk`` or its caches. Holds no candidate-prediction
    cache of its own -- accepted predictions and acceptance decisions stay
    with the coordinator (rule 9); this executor only tracks the committed
    ``accepted_state_version`` integer, so a request evaluated against a
    superseded version is caught as an infrastructure error rather than
    silently answered.

    ``prepare`` stores a frozen snapshot of the manifest's dataset
    (``_snapshot_dataset``), never the caller's own object -- see that
    function's docstring for why a frozen dataclass alone does not make
    this executor immune to the caller mutating its own arrays later.
    """

    _manifest: PreparedEstimationTask | None = field(default=None, init=False)
    _manifest_id: str | None = field(default=None, init=False)
    _numeric_plan: object | None = field(default=None, init=False)
    _native_model: Any | None = field(default=None, init=False)
    _configuration: WorkerConfiguration | None = field(default=None, init=False)
    _current_version: int = field(default=0, init=False)
    _current_proposal_id: int | None = field(default=None, init=False)
    _discarded_proposals: set[int] = field(default_factory=set, init=False)
    _closed: bool = field(default=False, init=False)

    def prepare(
        self,
        manifest: PreparedEstimationTask,
        configuration: WorkerConfiguration | None = None,
        *,
        native_model: object | None = None,
    ) -> PrepareAck:
        if self._closed:
            raise InfrastructureError("executor is closed")
        self._configuration = configuration or WorkerConfiguration()
        self._manifest = dataclasses.replace(
            manifest, dataset=_snapshot_dataset(manifest.dataset)
        )
        self._manifest_id = manifest_identity(self._manifest)
        self._native_model = native_model
        self._numeric_plan = None
        if self._manifest.sampler_options.get("use_prepared_rhs", False):
            from kinedym.backends.numeric_plan import build_prepared_rhs_plan

            self._numeric_plan = build_prepared_rhs_plan(self._manifest.model)
        self._current_version = 0
        self._current_proposal_id = None
        self._discarded_proposals.clear()
        return PrepareAck(
            manifest_id=self._manifest_id,
            worker_id=self._configuration.worker_id,
            ready=True,
        )

    def evaluate_batch(self, request: EvaluateBatchRequest) -> EvaluateBatchReply:
        if self._closed:
            raise InfrastructureError("executor is closed")
        if self._manifest is None or self._manifest_id is None:
            raise InfrastructureError(
                "prepare() must be called before evaluate_batch()"
            )
        if request.manifest_id != self._manifest_id:
            raise InfrastructureError(
                f"manifest mismatch: prepared for {self._manifest_id!r}, "
                f"request declares {request.manifest_id!r}"
            )
        if request.accepted_state_version != self._current_version:
            raise StaleVersionError(
                f"request accepted_state_version={request.accepted_state_version} "
                f"does not match the executor's current committed version "
                f"={self._current_version}"
            )
        finest_groups = self._manifest.dataset.finest_factor.num_groups
        results: dict[GroupTaskID, GroupResult] = {}
        for task in request.tasks:
            if not (0 <= task.task_id.group < finest_groups):
                raise InfrastructureError(
                    f"group index {task.task_id.group} out of range "
                    f"[0, {finest_groups}) for the prepared manifest"
                )
            results[task.task_id] = self._evaluate_one(task)
        return EvaluateBatchReply(
            manifest_id=self._manifest_id,
            accepted_state_version=request.accepted_state_version,
            results=results,
        )

    def _evaluate_one(self, task: GroupTask) -> GroupResult:
        assert self._manifest is not None
        dataset = self._manifest.dataset
        group = task.task_id.group
        parameters = {
            **{name: float(value) for name, value in task.parameters.items()},
            **{
                name: float(values[group])
                for name, values in dataset.covariates.items()
            },
        }
        if not all(np.isfinite(value) for value in parameters.values()):
            return GroupResult(
                task_id=task.task_id,
                status="solver_failed",
                predictions=None,
                failure_message="nonfinite model parameter",
                model_evaluations=1,
            )
        try:
            if self._native_model is not None:
                predictions = dataset_predictions(
                    self._native_model,
                    dataset,
                    parameters,
                )
            else:
                predictions = _native_predictions(
                    self._manifest.model,
                    dataset,
                    parameters,
                    self._manifest.solver_options,
                    self._numeric_plan,
                )
        except (ArithmeticError, FloatingPointError, RuntimeError) as error:
            return GroupResult(
                task_id=task.task_id,
                status="solver_failed",
                predictions=None,
                failure_message=str(error),
                model_evaluations=1,
            )
        return GroupResult(
            task_id=task.task_id,
            status="ok",
            predictions=predictions,
            failure_message=None,
            model_evaluations=1,
        )

    def commit(self, request: CommitRequest) -> CommitAck:
        """Promote ``request.version`` to the executor's current committed
        version. Idempotent re-commit of the exact same (version, proposal_id)
        pair is accepted (a retried acknowledgement, not a new state); any
        other request at a version that is not strictly newer than the
        current one is rejected -- including a *different* proposal_id
        claiming the same version number, which is a coordination bug, not a
        retry, and must not be silently absorbed as one.
        """
        if self._closed:
            raise InfrastructureError("executor is closed")
        if self._manifest is None:
            raise InfrastructureError("prepare() must be called before commit()")
        if (
            request.version == self._current_version
            and request.proposal_id == self._current_proposal_id
        ):
            return CommitAck(version=request.version, proposal_id=request.proposal_id)
        if request.version <= self._current_version:
            raise StaleVersionError(
                f"cannot commit version {request.version} (proposal "
                f"{request.proposal_id}); executor is already at version "
                f"{self._current_version} (proposal {self._current_proposal_id})"
            )
        self._current_version = request.version
        self._current_proposal_id = request.proposal_id
        return CommitAck(version=request.version, proposal_id=request.proposal_id)

    def discard(self, request: DiscardRequest) -> DiscardAck:
        """No candidate state to actually release (this executor keeps none),
        but the call is still accepted and recorded, idempotently, so a
        coordinator's discard/commit bookkeeping is exercised identically on
        every adapter.
        """
        if self._closed:
            raise InfrastructureError("executor is closed")
        if self._manifest is None:
            raise InfrastructureError("prepare() must be called before discard()")
        self._discarded_proposals.add(request.proposal_id)
        return DiscardAck(version=request.version, proposal_id=request.proposal_id)

    def close(self) -> None:
        """Idempotent; safe to call after partial or no initialization."""
        self._manifest = None
        self._manifest_id = None
        self._numeric_plan = None
        self._native_model = None
        self._configuration = None
        self._closed = True


def group_tasks_for_proposal(
    manifest: PreparedEstimationTask,
    *,
    run_id: str,
    chain: int,
    proposal_id: int,
    parameters_by_group: Sequence[Mapping[str, float]],
) -> tuple[GroupTask, ...]:
    """Build one ``GroupTask`` per finest group for a fixed proposal.

    ``parameters_by_group[g]`` is group ``g``'s already-assembled physical
    parameter values (the coordinator's job, per rule 9 -- this helper does
    no prior/hierarchy assembly of its own). A thin convenience only; callers
    may build ``GroupTask`` tuples directly instead.
    """
    finest_groups = manifest.dataset.finest_factor.num_groups
    if len(parameters_by_group) != finest_groups:
        raise ValueError(
            f"expected {finest_groups} groups' parameters, got "
            f"{len(parameters_by_group)}"
        )
    return tuple(
        GroupTask(
            task_id=GroupTaskID(
                run_id=run_id, chain=chain, proposal_id=proposal_id, group=group
            ),
            parameters=parameters,
        )
        for group, parameters in enumerate(parameters_by_group)
    )
