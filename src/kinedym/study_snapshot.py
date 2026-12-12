"""Resolved configuration and immutable input snapshots for Study Runs."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from uuid import UUID

from kinedym.compiler.source_context import SOURCE_CLOSURE_PATH, capture_source_closure
from kinedym.reproducibility import (
    ReproducibilityEnvironment,
    environment_digest,
)
from kinedym.result_bundle import canonical_json_bytes, sha256_bytes, sha256_file
from kinedym.source import SourceFile
from kinedym.study_models import (
    AnalysisKind,
    ConfigurationValue,
    StudyModelError,
)
from kinedym.study_objects import (
    store_input_object,
    sync_input_directory,
    write_input_file,
)
from kinedym.study_repository import StudyRepository

RESOLVED_EXECUTION_SCHEMA = "kinedym.resolved-execution/v2"
RUN_INPUT_MANIFEST_SCHEMA = "kinedym.run-input-manifest/v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class SnapshotError(RuntimeError):
    """Inputs cannot be snapshotted or no longer match their declaration."""


class InputRole(StrEnum):
    MODEL_SOURCE = "model_source"
    INCLUDE = "include"
    DATASET = "dataset"
    ARTIFACT = "artifact"


@dataclass(frozen=True, slots=True)
class TaskSelection:
    kind: AnalysisKind
    name: str
    model: str

    def __post_init__(self) -> None:
        _nonempty(self.name, "task name")
        _nonempty(self.model, "model name")

    def to_json(self) -> dict[str, object]:
        return {"kind": self.kind.value, "name": self.name, "model": self.model}

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> TaskSelection:
        _fields(payload, {"kind", "name", "model"}, "task selection")
        kind_text = _string(payload, "kind", "task selection")
        try:
            kind = AnalysisKind(kind_text)
        except ValueError as error:
            raise StudyModelError(f"unsupported analysis kind {kind_text!r}") from error
        return cls(
            kind=kind,
            name=_string(payload, "name", "task selection"),
            model=_string(payload, "model", "task selection"),
        )


@dataclass(frozen=True, slots=True)
class EngineSelection:
    #: The implementation that solves the model (see ``RunSolver``).
    solver: str
    integrator: str | None
    sampler: str | None
    options: tuple[ConfigurationValue, ...]

    def __post_init__(self) -> None:
        _nonempty(self.solver, "engine solver")
        if self.integrator is not None:
            _nonempty(self.integrator, "integrator")
        if self.sampler is not None:
            _nonempty(self.sampler, "sampler")
        _unique_values(self.options, "engine option")

    def to_json(self) -> dict[str, object]:
        return {
            "solver": self.solver,
            "integrator": self.integrator,
            "sampler": self.sampler,
            "options": [option.to_json() for option in self.options],
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> EngineSelection:
        context = "engine selection"
        _fields(payload, {"solver", "integrator", "sampler", "options"}, context)
        return cls(
            solver=_string(payload, "solver", context),
            integrator=_optional_string(payload, "integrator", context),
            sampler=_optional_string(payload, "sampler", context),
            options=_configuration_values(payload, "options", context),
        )


@dataclass(frozen=True, slots=True)
class RandomnessSelection:
    algorithm: str | None
    seed: int | None
    streams: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.algorithm is None:
            if self.seed is not None or self.streams:
                raise StudyModelError(
                    "deterministic execution cannot declare a seed or RNG streams"
                )
            return
        _nonempty(self.algorithm, "RNG algorithm")
        if self.seed is None or isinstance(self.seed, bool) or self.seed < 0:
            raise StudyModelError("stochastic execution requires a non-negative seed")
        for stream in self.streams:
            _nonempty(stream, "RNG stream")
        if len(self.streams) != len(set(self.streams)):
            raise StudyModelError("RNG stream names must be unique")

    def to_json(self) -> dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "seed": self.seed,
            "streams": list(self.streams),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> RandomnessSelection:
        context = "randomness selection"
        _fields(payload, {"algorithm", "seed", "streams"}, context)
        seed_value = payload.get("seed")
        if seed_value is not None and (
            isinstance(seed_value, bool) or not isinstance(seed_value, int)
        ):
            raise StudyModelError(f"{context}.seed must be an integer or null")
        return cls(
            algorithm=_optional_string(payload, "algorithm", context),
            seed=seed_value,
            streams=_string_array(payload, "streams", context),
        )


@dataclass(frozen=True, slots=True)
class ResolvedExecutionConfiguration:
    configuration_id: str
    model_revision_id: str
    dataset_revision_ids: tuple[str, ...]
    task: TaskSelection
    engine: EngineSelection
    randomness: RandomnessSelection
    outputs: tuple[str, ...]
    values: tuple[ConfigurationValue, ...]
    schema: str = RESOLVED_EXECUTION_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, RESOLVED_EXECUTION_SCHEMA, "resolved execution")
        _uuid(self.configuration_id, "configuration_id")
        _uuid(self.model_revision_id, "model_revision_id")
        for revision_id in self.dataset_revision_ids:
            _uuid(revision_id, "dataset_revision_id")
        if len(self.dataset_revision_ids) != len(set(self.dataset_revision_ids)):
            raise StudyModelError("dataset revision IDs must be unique")
        for output in self.outputs:
            _nonempty(output, "output format")
        if len(self.outputs) != len(set(self.outputs)):
            raise StudyModelError("output formats must be unique")
        _unique_values(self.values, "resolved configuration value")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "configuration_id": self.configuration_id,
            "model_revision_id": self.model_revision_id,
            "dataset_revision_ids": list(self.dataset_revision_ids),
            "task": self.task.to_json(),
            "engine": self.engine.to_json(),
            "randomness": self.randomness.to_json(),
            "outputs": list(self.outputs),
            "values": [value.to_json() for value in self.values],
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ResolvedExecutionConfiguration:
        context = "resolved execution"
        _fields(
            payload,
            {
                "schema",
                "configuration_id",
                "model_revision_id",
                "dataset_revision_ids",
                "task",
                "engine",
                "randomness",
                "outputs",
                "values",
            },
            context,
        )
        return cls(
            schema=_string(payload, "schema", context),
            configuration_id=_string(payload, "configuration_id", context),
            model_revision_id=_string(payload, "model_revision_id", context),
            dataset_revision_ids=_string_array(
                payload, "dataset_revision_ids", context
            ),
            task=TaskSelection.from_json(_object(payload, "task", context)),
            engine=EngineSelection.from_json(_object(payload, "engine", context)),
            randomness=RandomnessSelection.from_json(
                _object(payload, "randomness", context)
            ),
            outputs=_string_array(payload, "outputs", context),
            values=_configuration_values(payload, "values", context),
        )


@dataclass(frozen=True, slots=True)
class SnapshotSource:
    logical_path: str
    source_path: Path
    role: InputRole
    revision_id: str | None = None

    def __post_init__(self) -> None:
        _safe_relative_path(self.logical_path, "logical input path")
        if self.role is InputRole.INCLUDE:
            if self.revision_id is not None:
                raise StudyModelError("include snapshots do not have revision IDs")
        elif self.revision_id is None:
            raise StudyModelError(f"{self.role.value} requires a revision ID")
        else:
            _uuid(self.revision_id, "snapshot revision_id")


@dataclass(frozen=True, slots=True)
class SnapshottedFile:
    logical_path: str
    snapshot_path: str
    role: InputRole
    revision_id: str | None
    byte_count: int
    sha256: str

    def __post_init__(self) -> None:
        _safe_relative_path(self.logical_path, "logical input path")
        _safe_relative_path(self.snapshot_path, "snapshot path")
        if isinstance(self.byte_count, bool) or self.byte_count < 0:
            raise StudyModelError("snapshot byte_count must be non-negative")
        _digest(self.sha256, "snapshot sha256")

    def to_json(self) -> dict[str, object]:
        return {
            "logical_path": self.logical_path,
            "snapshot_path": self.snapshot_path,
            "role": self.role.value,
            "revision_id": self.revision_id,
            "byte_count": self.byte_count,
            "sha256": self.sha256,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> SnapshottedFile:
        context = "snapshotted file"
        _fields(
            payload,
            {
                "logical_path",
                "snapshot_path",
                "role",
                "revision_id",
                "byte_count",
                "sha256",
            },
            context,
        )
        role_text = _string(payload, "role", context)
        try:
            role = InputRole(role_text)
        except ValueError as error:
            raise StudyModelError(f"unsupported input role {role_text!r}") from error
        byte_count = payload.get("byte_count")
        if isinstance(byte_count, bool) or not isinstance(byte_count, int):
            raise StudyModelError(f"{context}.byte_count must be an integer")
        return cls(
            logical_path=_string(payload, "logical_path", context),
            snapshot_path=_string(payload, "snapshot_path", context),
            role=role,
            revision_id=_optional_string(payload, "revision_id", context),
            byte_count=byte_count,
            sha256=_string(payload, "sha256", context),
        )


@dataclass(frozen=True, slots=True)
class RunInputManifest:
    run_id: str
    resolved_configuration_path: str
    resolved_configuration_sha256: str
    environment_path: str
    environment_sha256: str
    files: tuple[SnapshottedFile, ...]
    input_digest: str
    reproducibility_digest: str
    schema: str = RUN_INPUT_MANIFEST_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, RUN_INPUT_MANIFEST_SCHEMA, "Run input manifest")
        _uuid(self.run_id, "run_id")
        _safe_relative_path(
            self.resolved_configuration_path, "resolved configuration path"
        )
        _digest(
            self.resolved_configuration_sha256,
            "resolved configuration sha256",
        )
        _safe_relative_path(self.environment_path, "environment path")
        _digest(self.environment_sha256, "environment sha256")
        _digest(self.input_digest, "input_digest")
        _digest(self.reproducibility_digest, "reproducibility_digest")
        logical_paths = [item.logical_path for item in self.files]
        if len(logical_paths) != len(set(logical_paths)):
            raise StudyModelError("snapshot logical paths must be unique")
        if sum(item.role is InputRole.MODEL_SOURCE for item in self.files) != 1:
            raise StudyModelError("snapshot requires exactly one model source")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "resolved_configuration_path": self.resolved_configuration_path,
            "resolved_configuration_sha256": self.resolved_configuration_sha256,
            "environment_path": self.environment_path,
            "environment_sha256": self.environment_sha256,
            "files": [item.to_json() for item in self.files],
            "input_digest": self.input_digest,
            "reproducibility_digest": self.reproducibility_digest,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> RunInputManifest:
        context = "Run input manifest"
        _fields(
            payload,
            {
                "schema",
                "run_id",
                "resolved_configuration_path",
                "resolved_configuration_sha256",
                "environment_path",
                "environment_sha256",
                "files",
                "input_digest",
                "reproducibility_digest",
            },
            context,
        )
        files: list[SnapshottedFile] = []
        for index, value in enumerate(_array(payload, "files", context)):
            if not isinstance(value, Mapping):
                raise StudyModelError(f"{context}.files[{index}] must be an object")
            files.append(SnapshottedFile.from_json(value))
        return cls(
            schema=_string(payload, "schema", context),
            run_id=_string(payload, "run_id", context),
            resolved_configuration_path=_string(
                payload, "resolved_configuration_path", context
            ),
            resolved_configuration_sha256=_string(
                payload, "resolved_configuration_sha256", context
            ),
            environment_path=_string(payload, "environment_path", context),
            environment_sha256=_string(payload, "environment_sha256", context),
            files=tuple(files),
            input_digest=_string(payload, "input_digest", context),
            reproducibility_digest=_string(payload, "reproducibility_digest", context),
        )


@dataclass(frozen=True, slots=True)
class DeclaredInputGuard:
    """Runtime allowlist tied to the exact bytes captured by a snapshot."""

    entries: tuple[tuple[Path, str], ...]

    def require(self, path: str | Path) -> Path:
        candidate = _validated_source_path(Path(path))
        expected = dict(self.entries).get(candidate)
        if expected is None:
            raise SnapshotError(f"undeclared input read: {candidate}")
        if sha256_file(candidate) != expected:
            raise SnapshotError(f"declared input changed after snapshot: {candidate}")
        return candidate


class InputSnapshotService:
    def __init__(self, repository: StudyRepository):
        self._repository = repository

    def snapshot(
        self,
        run_id: str,
        configuration: ResolvedExecutionConfiguration,
        sources: Sequence[SnapshotSource],
        environment: ReproducibilityEnvironment,
    ) -> tuple[RunInputManifest, DeclaredInputGuard]:
        _uuid(run_id, "run_id")
        self._verify_revisions(configuration)
        if not sources:
            raise SnapshotError("at least one declared source is required")
        if sum(source.role is InputRole.MODEL_SOURCE for source in sources) != 1:
            raise SnapshotError("exactly one declared model source is required")
        if not any(source.logical_path == SOURCE_CLOSURE_PATH for source in sources):
            primary = next(s for s in sources if s.role is InputRole.MODEL_SOURCE)
            revision_id = configuration.model_revision_id
            while base_id := self._repository.model_run_snapshot_base(revision_id):
                revision_id = base_id
            revision = self._repository.get_model_revision(revision_id)
            if revision is None:
                raise SnapshotError("source revision is unavailable")
            closure = capture_source_closure(
                SourceFile(
                    str(self._repository.root / revision.source_path),
                    _validated_source_path(primary.source_path)
                    .read_bytes()
                    .decode("utf-8"),
                )
            )
            if closure is not None:
                sources = (
                    *sources,
                    SnapshotSource(
                        SOURCE_CLOSURE_PATH,
                        store_input_object(self._repository.root, closure),
                        InputRole.INCLUDE,
                    ),
                )
        logical_paths = [source.logical_path for source in sources]
        if len(logical_paths) != len(set(logical_paths)):
            raise SnapshotError("declared logical paths must be unique")

        resolved_sources = tuple(
            sorted(
                (
                    (source, _validated_source_path(source.source_path))
                    for source in sources
                ),
                key=lambda item: (item[0].role.value, item[0].logical_path),
            )
        )
        physical_paths = [path for _, path in resolved_sources]
        if len(physical_paths) != len(set(physical_paths)):
            raise SnapshotError("a physical input file may be declared only once")
        self._verify_declarations(
            configuration, tuple(source for source, _ in resolved_sources)
        )
        staging = self._repository.root / ".staging" / run_id / "inputs"
        if staging.exists() and any(staging.iterdir()):
            raise SnapshotError(f"Run input staging directory is not empty: {staging}")
        staging.mkdir(parents=True, exist_ok=True)

        files: list[SnapshottedFile] = []
        guard_entries: list[tuple[Path, str]] = []
        for index, (source, resolved_source) in enumerate(resolved_sources, start=1):
            relative = _snapshot_relative_path(run_id, source, index)
            destination = _staging_path(self._repository.root, run_id, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            digest, byte_count = _copy_verified(resolved_source, destination)
            files.append(
                SnapshottedFile(
                    logical_path=source.logical_path,
                    snapshot_path=relative,
                    role=source.role,
                    revision_id=source.revision_id,
                    byte_count=byte_count,
                    sha256=digest,
                )
            )
            self._verify_revision_bytes(source, digest, byte_count)
            guard_entries.append((resolved_source, digest))

        configuration_bytes = canonical_json_bytes(configuration.to_json())
        configuration_relative = f"runs/{run_id}/inputs/resolved-configuration.json"
        write_input_file(
            _staging_path(self._repository.root, run_id, configuration_relative),
            configuration_bytes + b"\n",
        )
        configuration_digest = sha256_bytes(configuration_bytes)
        environment_bytes = canonical_json_bytes(environment.to_json())
        environment_relative = f"runs/{run_id}/inputs/environment.json"
        write_input_file(
            _staging_path(self._repository.root, run_id, environment_relative),
            environment_bytes + b"\n",
        )
        environment_sha256 = environment_digest(environment)
        input_digest, reproducibility_digest = run_input_digests(
            configuration, files, environment_sha256
        )
        manifest = RunInputManifest(
            run_id=run_id,
            resolved_configuration_path=configuration_relative,
            resolved_configuration_sha256=configuration_digest,
            environment_path=environment_relative,
            environment_sha256=environment_sha256,
            files=tuple(files),
            input_digest=input_digest,
            reproducibility_digest=reproducibility_digest,
        )
        manifest_path = staging / "manifest.json"
        write_input_file(
            manifest_path, canonical_json_bytes(manifest.to_json()) + b"\n"
        )
        for parent in (
            staging,
            staging.parent,
            staging.parent.parent,
            self._repository.root,
        ):
            sync_input_directory(parent)
        return manifest, DeclaredInputGuard(tuple(guard_entries))

    def verify_captured_inputs(
        self,
        configuration: ResolvedExecutionConfiguration,
        manifest: RunInputManifest,
    ) -> None:
        """Validate historical declarations against registered revision identities."""
        self._verify_revisions(configuration)
        self._verify_declarations(configuration, manifest.files)
        for captured in manifest.files:
            self._verify_revision_bytes(captured, captured.sha256, captured.byte_count)

    def _verify_revisions(self, configuration: ResolvedExecutionConfiguration) -> None:
        if self._repository.get_model_revision(configuration.model_revision_id) is None:
            raise SnapshotError(
                f"unknown model revision {configuration.model_revision_id}"
            )
        missing = [
            revision_id
            for revision_id in configuration.dataset_revision_ids
            if self._repository.get_dataset_revision(revision_id) is None
        ]
        if missing:
            raise SnapshotError(f"unknown dataset revisions: {', '.join(missing)}")

    def _verify_declarations(
        self,
        configuration: ResolvedExecutionConfiguration,
        sources: Sequence[SnapshotSource | SnapshottedFile],
    ) -> None:
        model_sources = [
            source for source in sources if source.role is InputRole.MODEL_SOURCE
        ]
        if model_sources[0].revision_id != configuration.model_revision_id:
            raise SnapshotError("model source revision does not match configuration")
        declared_datasets = {
            source.revision_id for source in sources if source.role is InputRole.DATASET
        }
        if declared_datasets != set(configuration.dataset_revision_ids):
            raise SnapshotError(
                "declared dataset revisions do not match resolved configuration"
            )

    def _verify_revision_bytes(
        self, source: SnapshotSource | SnapshottedFile, digest: str, byte_count: int
    ) -> None:
        if source.role is InputRole.INCLUDE:
            return
        if source.revision_id is None:
            raise SnapshotError("revision-backed input is missing its revision ID")
        if source.role is InputRole.MODEL_SOURCE:
            revision = self._repository.get_model_revision(source.revision_id)
            expected = (
                None if revision is None else (revision.sha256, revision.byte_count)
            )
        elif source.role is InputRole.DATASET:
            dataset = self._repository.get_dataset_revision(source.revision_id)
            expected = None if dataset is None else (dataset.sha256, dataset.byte_count)
        else:
            artifact = self._repository.get_artifact(source.revision_id)
            if artifact is None:
                from kinedym.posterior_transfer import imported_artifact

                artifact = imported_artifact(self._repository.root, source.revision_id)
            expected = (
                None if artifact is None else (artifact.sha256, artifact.byte_count)
            )
        if expected is None:
            raise SnapshotError(f"unknown input revision {source.revision_id}")
        if expected != (digest, byte_count):
            raise SnapshotError(
                f"input bytes do not match registered revision {source.revision_id}"
            )


def _snapshot_relative_path(run_id: str, source: SnapshotSource, index: int) -> str:
    category = "model" if source.role is InputRole.MODEL_SOURCE else "declared"
    filename = PurePosixPath(source.logical_path).name
    return f"runs/{run_id}/inputs/{category}/{index:03d}-{filename}"


def _staging_path(root: Path, run_id: str, published_path: str) -> Path:
    relative = PurePosixPath(published_path)
    expected_prefix = ("runs", run_id)
    if relative.parts[:2] != expected_prefix:
        raise SnapshotError(f"snapshot path is outside Run {run_id}: {published_path}")
    return root / ".staging" / run_id / Path(*relative.parts[2:])


def _copy_verified(source: Path, destination: Path) -> tuple[str, int]:
    before = source.stat()
    digest = hashlib.sha256()
    byte_count = 0
    with source.open("rb") as source_handle, destination.open("xb") as target_handle:
        while chunk := source_handle.read(1024 * 1024):
            target_handle.write(chunk)
            digest.update(chunk)
            byte_count += len(chunk)
        target_handle.flush()
        os.fsync(target_handle.fileno())
    after = source.stat()
    if (
        before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or byte_count != after.st_size
    ):
        destination.unlink(missing_ok=True)
        raise SnapshotError(f"input changed while being snapshotted: {source}")
    sync_input_directory(destination.parent)
    return digest.hexdigest(), byte_count


def _validated_source_path(path: Path) -> Path:
    expanded = path.expanduser().absolute()
    for candidate in (expanded, *expanded.parents):
        if candidate.is_symlink():
            raise SnapshotError(f"input path traverses a symlink: {path}")
    if not expanded.is_file():
        raise SnapshotError(f"declared input file does not exist: {path}")
    return expanded.resolve(strict=True)


def run_input_digests(
    configuration: ResolvedExecutionConfiguration,
    files: Sequence[SnapshottedFile],
    environment_sha256: str,
) -> tuple[str, str]:
    """Compute the existing v1 scientific and environment-bound input identities."""
    content = {
        "schema": RUN_INPUT_MANIFEST_SCHEMA,
        "resolved_configuration": configuration.to_json(),
        "files": [
            {
                "logical_path": item.logical_path,
                "role": item.role.value,
                "revision_id": item.revision_id,
                "byte_count": item.byte_count,
                "sha256": item.sha256,
            }
            for item in files
        ],
    }
    input_digest = sha256_bytes(canonical_json_bytes(content))
    reproducibility_digest = sha256_bytes(
        canonical_json_bytes(
            {"input_digest": input_digest, "environment_sha256": environment_sha256}
        )
    )
    return input_digest, reproducibility_digest


def _fields(payload: Mapping[str, object], required: set[str], context: str) -> None:
    actual = set(payload)
    missing = sorted(required - actual)
    unknown = sorted(actual - required)
    if missing:
        raise StudyModelError(f"{context} is missing fields: {', '.join(missing)}")
    if unknown:
        raise StudyModelError(f"{context} has unknown fields: {', '.join(unknown)}")


def _object(
    payload: Mapping[str, object], key: str, context: str
) -> Mapping[str, object]:
    value = payload.get(key)
    if not isinstance(value, Mapping) or not all(
        isinstance(item, str) for item in value
    ):
        raise StudyModelError(f"{context}.{key} must be an object")
    return value


def _string(payload: Mapping[str, object], key: str, context: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise StudyModelError(f"{context}.{key} must be a string")
    return value


def _optional_string(
    payload: Mapping[str, object], key: str, context: str
) -> str | None:
    value = payload.get(key)
    if value is not None and not isinstance(value, str):
        raise StudyModelError(f"{context}.{key} must be a string or null")
    return value


def _array(payload: Mapping[str, object], key: str, context: str) -> Sequence[object]:
    value = payload.get(key)
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(f"{context}.{key} must be an array")
    return value


def _string_array(
    payload: Mapping[str, object], key: str, context: str
) -> tuple[str, ...]:
    values = _array(payload, key, context)
    if not all(isinstance(value, str) for value in values):
        raise StudyModelError(f"{context}.{key} must contain only strings")
    return tuple(value for value in values if isinstance(value, str))


def _configuration_values(
    payload: Mapping[str, object], key: str, context: str
) -> tuple[ConfigurationValue, ...]:
    values: list[ConfigurationValue] = []
    for index, value in enumerate(_array(payload, key, context)):
        if not isinstance(value, Mapping):
            raise StudyModelError(f"{context}.{key}[{index}] must be an object")
        values.append(ConfigurationValue.from_json(value))
    return tuple(values)


def _schema(actual: str, expected: str, context: str) -> None:
    if actual != expected:
        raise StudyModelError(
            f"unsupported {context} schema {actual!r}; expected {expected!r}"
        )


def _uuid(value: str, field: str) -> None:
    try:
        parsed = UUID(value)
    except ValueError as error:
        raise StudyModelError(f"{field} must be a UUID") from error
    if str(parsed) != value:
        raise StudyModelError(f"{field} must use canonical lowercase UUID syntax")


def _digest(value: str, field: str) -> None:
    if _SHA256.fullmatch(value) is None:
        raise StudyModelError(f"{field} must be a lowercase SHA-256 digest")


def _nonempty(value: str, field: str) -> None:
    if not value or value != value.strip():
        raise StudyModelError(f"{field} must be non-empty without outer whitespace")


def _unique_values(values: Sequence[ConfigurationValue], label: str) -> None:
    names = [value.name for value in values]
    if len(names) != len(set(names)):
        raise StudyModelError(f"{label} names must be unique")


def _safe_relative_path(value: str, field: str) -> None:
    if "\\" in value:
        raise StudyModelError(f"{field} must use POSIX separators")
    path = PurePosixPath(value)
    if not value or path.is_absolute() or "." in path.parts or ".." in path.parts:
        raise StudyModelError(f"unsafe Study-relative {field} {value!r}")
    if path.as_posix() != value:
        raise StudyModelError(f"{field} is not canonical: {value!r}")


__all__ = [
    "RESOLVED_EXECUTION_SCHEMA",
    "RUN_INPUT_MANIFEST_SCHEMA",
    "DeclaredInputGuard",
    "EngineSelection",
    "InputRole",
    "InputSnapshotService",
    "RandomnessSelection",
    "ResolvedExecutionConfiguration",
    "RunInputManifest",
    "SnapshotError",
    "SnapshotSource",
    "SnapshottedFile",
    "TaskSelection",
]
