"""Resolved Study configuration for checked estimation tasks."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from kinedym.analysis_registry import _load_program
from kinedym.estimation_preflight import (
    EstimationPreflight,
    prepare_estimation_preflight,
)
from kinedym.estimation_registry import (
    EstimationAnalysisDescriptor,
    EstimationRegistry,
)
from kinedym.estimation_validation import validate_estimation_workers
from kinedym.hierarchical import PreparedEstimationTask
from kinedym.ir import ProgramIR
from kinedym.native_chain_kernels import (
    HMC_GEOMETRY_REQUIRED,
    LEGACY_HMC_TRAJECTORY_LENGTH,
)
from kinedym.result_bundle import canonical_json_bytes, sha256_bytes
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisKind,
    ConfigurationValue,
    DatasetRevision,
    SnapshotStatus,
)
from kinedym.study_repository import StudyRepository, StudyRepositoryError
from kinedym.study_snapshot import (
    EngineSelection,
    InputRole,
    RandomnessSelection,
    ResolvedExecutionConfiguration,
    SnapshotSource,
    TaskSelection,
)
from kinedym.study_submission import require_same_resolution, transient_configuration

_HMC_DEFAULT_SETTING = "execution.hmc_default_trajectory_length"
CHECKPOINT_SETTING = "execution.checkpoint_every"
"""Captured at submission, not resolution: it schedules a Run, so it does not
identify which configuration the Run belongs to."""


ESTIMATION_WORKERS_SETTING = "execution.workers"


def _worker_count(setting: ConfigurationValue | None) -> int | None:
    if setting is None:
        return None
    value = setting.value
    if (
        setting.unit is not None
        or isinstance(value, bool)
        or not isinstance(value, int)
        or value < 1
    ):
        raise StudyRepositoryError("workers must be a positive dimensionless integer")
    return value


def _checkpoint_interval(values: tuple[ConfigurationValue, ...]) -> int | None:
    value = next(
        (item.value for item in values if item.name == CHECKPOINT_SETTING),
        None,
    )
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise StudyRepositoryError(
            "captured checkpoint interval must be at least two draws"
        )
    return value


@dataclass(frozen=True, slots=True)
class EstimationAnalysisPreview:
    descriptor: EstimationAnalysisDescriptor
    configuration: ResolvedExecutionConfiguration
    sources: tuple[SnapshotSource, ...]
    canonical_json: str

    @property
    def implicit_hmc_trajectory_length(self) -> float | None:
        """Recover the captured fallback, including pre-policy legacy Runs."""
        if self.descriptor.sampler != "hmc" or any(
            name in {"num_steps", "trajectory_length"}
            for name, _value in self.descriptor.sampler_options
        ):
            return None
        value = next(
            (
                item.value
                for item in self.configuration.values
                if item.name == _HMC_DEFAULT_SETTING
            ),
            LEGACY_HMC_TRAJECTORY_LENGTH,
        )
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise StudyRepositoryError(
                "captured HMC trajectory length must be finite and positive"
            )
        return float(value)

    @property
    def workers(self) -> int | None:
        return _worker_count(
            next(
                (
                    item
                    for item in self.configuration.values
                    if item.name == ESTIMATION_WORKERS_SETTING
                ),
                None,
            )
        )

    @property
    def checkpoint_interval(self) -> int | None:
        return _checkpoint_interval(self.configuration.values)

    def with_checkpoint_interval(self, interval: int) -> EstimationAnalysisPreview:
        if isinstance(interval, bool) or not isinstance(interval, int) or interval < 2:
            raise StudyRepositoryError("checkpoint interval must be at least two draws")
        configuration = replace(
            self.configuration,
            values=(
                *(
                    item
                    for item in self.configuration.values
                    if item.name != CHECKPOINT_SETTING
                ),
                ConfigurationValue(CHECKPOINT_SETTING, interval),
            ),
        )
        return replace(
            self,
            configuration=configuration,
            canonical_json=canonical_json_bytes(configuration.to_json()).decode(
                "utf-8"
            ),
        )


def prepare_resolved_estimation(
    program: ProgramIR,
    preview: EstimationAnalysisPreview,
    data_root: Path,
) -> tuple[PreparedEstimationTask, EstimationPreflight]:
    selection = preview.configuration.task
    tasks = tuple(
        task for task in program.estimation_tasks if task.name == selection.name
    )
    models = tuple(model for model in program.models if model.name == selection.model)
    if len(tasks) != 1 or len(models) != 1 or tasks[0].model != selection.model:
        raise StudyRepositoryError("resolved estimation task or model disappeared")
    trajectory_length = preview.implicit_hmc_trajectory_length
    return prepare_estimation_preflight(
        tasks[0],
        models[0],
        data_root=data_root,
        dataset_revisions={
            source.logical_path: source.revision_id
            for source in preview.sources
            if source.role is InputRole.DATASET and source.revision_id is not None
        },
        sampler_overrides=None
        if trajectory_length is None
        else {"trajectory_length": trajectory_length},
        workers=preview.workers,
        legacy_implicit_scipy=preview.descriptor.solver == "scipy",
    )


class EstimationAnalysisConfigurationService:
    """Resolve an estimation task and bind every imported dataset revision."""

    def __init__(self, registry: EstimationRegistry | None = None) -> None:
        self._registry = registry or EstimationRegistry()

    def resolve(
        self, study_root: str | Path, configuration_id: str
    ) -> EstimationAnalysisPreview:
        return self.resolve_inputs(study_root, configuration_id)

    def inspect_inputs(
        self,
        study_root: str | Path,
        configuration_id: str,
        *,
        source_text: str | None = None,
        expected_generation: int | None = None,
        run_overrides: tuple[ConfigurationValue, ...] = (),
    ) -> EstimationPreflight:
        """Validate selected Study snapshots with the same preparation as a Run."""
        return self.inspect_resolved_inputs(
            study_root,
            configuration_id,
            source_text=source_text,
            expected_generation=expected_generation,
            run_overrides=run_overrides,
        )[1]

    def inspect_resolved_inputs(
        self,
        study_root: str | Path,
        configuration_id: str,
        *,
        source_text: str | None = None,
        expected_generation: int | None = None,
        run_overrides: tuple[ConfigurationValue, ...] = (),
    ) -> tuple[EstimationAnalysisPreview, EstimationPreflight]:
        """Return the reviewed settings together with their validated input plan."""
        with StudyRepository.open(study_root) as repository:
            draft = repository.get_analysis_draft(
                configuration_id, expected_generation=expected_generation
            )
            inspection = self._inspect_configuration(
                repository,
                transient_configuration(draft.configuration, run_overrides),
                source_text=source_text,
            )
            repository.require_configuration_generation(
                configuration_id, draft.generation
            )
            return inspection

    def inspect_configuration(
        self,
        repository: StudyRepository,
        configuration: AnalysisConfiguration,
        *,
        source_text: str | None = None,
    ) -> EstimationPreflight:
        """Validate bindings before an estimation configuration is saved."""
        return self._inspect_configuration(
            repository, configuration, source_text=source_text
        )[1]

    def _inspect_configuration(
        self,
        repository: StudyRepository,
        configuration: AnalysisConfiguration,
        *,
        source_text: str | None,
    ) -> tuple[EstimationAnalysisPreview, EstimationPreflight]:
        if configuration.kind is not AnalysisKind.ESTIMATION:
            raise StudyRepositoryError("configuration is not an estimation")
        preview = self._resolve_configuration(repository, configuration, source_text)
        program = _load_program(
            repository.root, configuration.model_revision_id, source_text=source_text
        )
        with TemporaryDirectory(prefix="kinedym-estimation-preflight-") as directory:
            root = Path(directory)
            for source in preview.sources:
                if source.role is not InputRole.DATASET or source.revision_id is None:
                    continue
                dataset = repository.get_dataset_revision(source.revision_id)
                if dataset is None:
                    raise StudyRepositoryError(
                        f"unknown dataset revision: {source.revision_id}"
                    )
                data = self._verify_dataset(
                    dataset, source.logical_path, source.source_path
                )
                destination = root / source.logical_path
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
            _, plan = prepare_resolved_estimation(program, preview, root)
        return preview, plan

    def resolve_inputs(
        self,
        study_root: str | Path,
        configuration_id: str,
        *,
        source_text: str | None = None,
        run_overrides: tuple[ConfigurationValue, ...] = (),
    ) -> EstimationAnalysisPreview:
        with StudyRepository.open(study_root) as repository:
            configuration = repository.get_configuration(configuration_id)
            if configuration is None:
                raise StudyRepositoryError(
                    f"unknown analysis configuration: {configuration_id}"
                )
            if configuration.kind is not AnalysisKind.ESTIMATION:
                raise StudyRepositoryError("configuration is not an estimation")
            configuration = transient_configuration(configuration, run_overrides)
            return self._resolve_configuration(
                repository,
                transient_configuration(configuration, run_overrides),
                source_text,
            )

    def resolve_frozen(
        self,
        study_root: str | Path,
        captured: ResolvedExecutionConfiguration,
        dataset_bindings: tuple[tuple[str, str], ...],
        source_text: str,
        *,
        captured_dataset_paths: Mapping[str, Path] | None = None,
    ) -> EstimationAnalysisPreview:
        """Re-resolve a captured estimation from its frozen source and datasets.

        ``dataset_bindings`` pairs each logical path with its dataset revision.
        Replay supplies the files captured by the source Run. The resolved
        configuration must equal ``captured``.
        """
        paths = {path for path, _ in dataset_bindings}
        if len(paths) != len(dataset_bindings) or (
            captured_dataset_paths is not None
            and captured_dataset_paths.keys() != paths
        ):
            raise StudyRepositoryError("invalid captured estimation dataset bindings")
        with StudyRepository.open(study_root) as repository:
            stored = repository.get_configuration(captured.configuration_id)
            if stored is None:
                raise StudyRepositoryError("the captured analysis no longer exists")
            values = (
                ConfigurationValue("task", captured.task.name),
                *(
                    item
                    for item in captured.values
                    if item.name == ESTIMATION_WORKERS_SETTING
                ),
                *(
                    ConfigurationValue(f"dataset_revision_id:{path}", revision_id)
                    for path, revision_id in dataset_bindings
                ),
            )
            preview = self._resolve_configuration(
                repository,
                replace(
                    stored,
                    kind=captured.task.kind,
                    model_revision_id=captured.model_revision_id,
                    values=values,
                ),
                source_text,
                allow_legacy_implicit_hmc=True,
                legacy_implicit_scipy=captured.engine.solver == "scipy",
                captured_dataset_paths=captured_dataset_paths,
            )
        captured_interval = _checkpoint_interval(captured.values)
        if preview.implicit_hmc_trajectory_length is not None:
            # Source declares no geometry. Old Runs predate the explicit
            # capture and therefore mean 2*pi; newer Runs keep their own value
            # even if a future release chooses another default.
            captured_geometry = tuple(
                item for item in captured.values if item.name == _HMC_DEFAULT_SETTING
            )
            configuration = replace(
                preview.configuration,
                values=(
                    *(
                        item
                        for item in preview.configuration.values
                        if item.name != _HMC_DEFAULT_SETTING
                    ),
                    *captured_geometry,
                ),
            )
            preview = replace(
                preview,
                configuration=configuration,
                canonical_json=canonical_json_bytes(configuration.to_json()).decode(
                    "utf-8"
                ),
            )
            # Validate the recovered value before accepting the resolution.
            if preview.implicit_hmc_trajectory_length is None:
                raise StudyRepositoryError("frozen HMC geometry is unavailable")
        if captured_interval is not None:
            preview = preview.with_checkpoint_interval(captured_interval)
        require_same_resolution(preview.configuration, captured)
        return preview

    def _resolve_configuration(
        self,
        repository: StudyRepository,
        configuration: AnalysisConfiguration,
        source_text: str | None,
        *,
        allow_legacy_implicit_hmc: bool = False,
        legacy_implicit_scipy: bool = False,
        captured_dataset_paths: Mapping[str, Path] | None = None,
    ) -> EstimationAnalysisPreview:
        values = {value.name: value for value in configuration.values}
        workers_setting = values.pop(ESTIMATION_WORKERS_SETTING, None)
        workers = _worker_count(workers_setting)
        task = values.pop("task", None)
        if task is None or not isinstance(task.value, str) or not task.value:
            raise StudyRepositoryError("estimation requires text setting 'task'")
        descriptor = self._registry.select(
            repository.root,
            configuration.model_revision_id,
            task.value,
            source_text=source_text,
            legacy_implicit_scipy=legacy_implicit_scipy,
        )
        if workers is not None:
            try:
                validate_estimation_workers(workers, dict(descriptor.sampler_options))
            except ValueError as error:
                raise StudyRepositoryError(str(error)) from error
        if (
            descriptor.sampler == "hmc"
            and not {"num_steps", "trajectory_length"}.intersection(
                name for name, _value in descriptor.sampler_options
            )
            and not allow_legacy_implicit_hmc
        ):
            raise StudyRepositoryError(HMC_GEOMETRY_REQUIRED)
        model = repository.get_model_revision(configuration.model_revision_id)
        if model is None:
            raise StudyRepositoryError(
                f"missing model revision: {configuration.model_revision_id}"
            )
        sources = [
            SnapshotSource(
                "model.kdym",
                repository.root / model.source_path,
                InputRole.MODEL_SOURCE,
                model.revision_id,
            )
        ]
        dataset_ids: list[str] = []
        for path in descriptor.dataset_paths:
            setting_name = f"dataset_revision_id:{path}"
            setting = values.pop(setting_name, None)
            if setting is None and len(descriptor.dataset_paths) == 1:
                setting = values.pop("dataset_revision_id", None)
            dataset_id = self._text_setting(setting, setting_name)
            dataset = repository.get_dataset_revision(dataset_id)
            if dataset is None:
                raise StudyRepositoryError(f"unknown dataset revision: {dataset_id}")
            source_path = (
                repository.root / dataset.source_path
                if captured_dataset_paths is None
                else captured_dataset_paths[path]
            )
            self._verify_dataset(dataset, path, source_path)
            if dataset.revision_id in dataset_ids:
                raise StudyRepositoryError(
                    f"select a distinct dataset revision for estimation input {path!r}"
                )
            dataset_ids.append(dataset.revision_id)
            sources.append(
                SnapshotSource(
                    path,
                    source_path,
                    InputRole.DATASET,
                    dataset.revision_id,
                )
            )
        if values:
            raise StudyRepositoryError(
                "unsupported estimation settings: " + ", ".join(sorted(values))
            )
        options = tuple(
            ConfigurationValue(name, value)
            for name, value in descriptor.sampler_options
        )
        resolved_values = (
            ConfigurationValue("task", descriptor.name),
            *((workers_setting,) if workers_setting is not None else ()),
            *(
                ConfigurationValue(f"sampler.{item.name}", item.value)
                for item in options
            ),
            *(
                (
                    ConfigurationValue(
                        "integration.native_numerics", descriptor.native_numerics_json
                    ),
                )
                if descriptor.native_numerics_json is not None
                else ()
            ),
        )
        resolved = ResolvedExecutionConfiguration(
            configuration.configuration_id,
            configuration.model_revision_id,
            tuple(dataset_ids),
            TaskSelection(AnalysisKind.ESTIMATION, descriptor.name, descriptor.model),
            EngineSelection(
                descriptor.solver,
                descriptor.integrator,
                descriptor.sampler,
                options
                if workers is None
                else (*options, ConfigurationValue("workers", workers)),
            ),
            RandomnessSelection(
                "SeedSequence/PCG64",
                descriptor.seed,
                ("independent child streams by chain and inference stage",),
            ),
            ("application/json", "application/x-npz"),
            resolved_values,
        )
        return EstimationAnalysisPreview(
            descriptor,
            resolved,
            tuple(sources),
            canonical_json_bytes(resolved.to_json()).decode("utf-8"),
        )

    @staticmethod
    def _text_setting(value: ConfigurationValue | None, name: str) -> str:
        if value is None or not isinstance(value.value, str) or not value.value:
            raise StudyRepositoryError(
                f"estimation requires a selected Study dataset revision in {name!r}"
            )
        return value.value

    @staticmethod
    def _verify_dataset(
        dataset: DatasetRevision, logical_path: str, source_path: Path
    ) -> bytes:
        if dataset.snapshot_status is not SnapshotStatus.SNAPSHOTTED:
            raise StudyRepositoryError("estimation input must be an immutable snapshot")
        expected = PurePosixPath(logical_path).name
        if Path(dataset.source_path).name != expected:
            raise StudyRepositoryError(
                f"estimation source {logical_path!r} requires filename {expected!r}"
            )
        data = source_path.read_bytes()
        if len(data) != dataset.byte_count or sha256_bytes(data) != dataset.sha256:
            raise StudyRepositoryError(
                f"dataset revision checksum mismatch for {logical_path!r}: "
                f"{source_path}"
            )
        return data
