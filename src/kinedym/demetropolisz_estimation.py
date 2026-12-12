"""Model-facing DEMetropolisZ estimation using the shared native target."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from time import perf_counter, process_time
from typing import TYPE_CHECKING

import cloudpickle
import numpy as np

from kinedym.demetropolisz import DEMetropolisZRun, run_demetropolisz
from kinedym.estimation_qualification import (
    PrecisionDecision,
    consecutive_precision_met,
    precision_stop_reason,
)

if TYPE_CHECKING:
    from kinedym.backends.native_ode import NativeOdeModel, NativeValueSolverOptions
    from kinedym.backends.scipy import ScipySolverOptions
    from kinedym.estimation_validation import ResolvedInferenceProfile
    from kinedym.hierarchical import (
        HierarchicalDataset,
        HierarchicalEstimateResult,
        PriorSpec,
        RandomEffectSpec,
        _NativeOdeWorkerSpec,
    )
    from kinedym.ir import ErrorModelKind, ModelIR


@dataclass(frozen=True, slots=True)
class _ChainRequest:
    task_bytes: bytes
    inference: ResolvedInferenceProfile
    draws: int
    tune: int
    seed: int
    stream: np.random.SeedSequence
    start: np.ndarray
    previous: DEMetropolisZRun | None
    use_prepared_target: bool
    optimize_target: bool
    compile_target: bool
    native_ode: _NativeOdeWorkerSpec | None
    convergence_rhat_max: float
    convergence_ess_min: float
    convergence_tail_ess_min: float
    convergence_mcse_sd_max: float


@dataclass(frozen=True, slots=True)
class _ChainOutput:
    run: DEMetropolisZRun
    process_id: int
    cpu_seconds: float


def _run_chain(request: _ChainRequest) -> _ChainOutput:
    from kinedym.backends.native_ode import NativeOdeModel
    from kinedym.backends.numeric_plan import build_numeric_plan
    from kinedym.hierarchical import PreparedEstimationTask

    task = cloudpickle.loads(request.task_bytes)
    if not isinstance(task, PreparedEstimationTask):
        raise ValueError("DEMetropolisZ worker task is invalid")
    started = process_time()

    def sample(
        native_model: NativeOdeModel | None,
    ) -> HierarchicalEstimateResult | DEMetropolisZRun:
        return estimate_demetropolisz(
            task.model,
            task.dataset,
            task.effects,
            task.solver_options,
            draws=(
                request.draws
                + (
                    request.previous.samples.shape[1]
                    if request.previous is not None
                    else 0
                )
            ),
            tune=request.tune,
            chains=1,
            workers=1,
            seed=request.seed,
            noise=task.noise,
            error_model=task.error_model,
            noise_proportional=task.noise_proportional,
            inference=request.inference,
            initial_positions=None,
            initialize_from_map=False,
            use_prepared_target=request.use_prepared_target,
            optimize_target=request.optimize_target,
            compile_target=request.compile_target,
            native_model=native_model,
            max_draws=None,
            convergence_rhat_max=request.convergence_rhat_max,
            convergence_ess_min=request.convergence_ess_min,
            convergence_tail_ess_min=request.convergence_tail_ess_min,
            convergence_mcse_sd_max=request.convergence_mcse_sd_max,
            retain_log_likelihood=False,
            checkpoint_state=request.previous,
            checkpoint_every=None,
            checkpoint_callback=None,
            _worker_chain_streams=(request.stream,)
            if request.previous is None
            else None,
            _worker_initial_positions=request.start[None, :]
            if request.previous is None
            else None,
            _return_raw=True,
        )

    if request.native_ode is None:
        run = sample(None)
    else:
        options = request.native_ode
        with NativeOdeModel(
            task.model,
            build_numeric_plan(
                task.model, allow_scheduled_jumps=True, allow_root_events=True
            ),
            rtol=options.rtol,
            atol=options.atol,
            sensitivity_rtol=options.sensitivity_rtol,
            sensitivity_atol=options.sensitivity_atol,
            max_num_steps=options.max_num_steps,
            max_step=options.max_step,
            forward_sensitivities=options.forward_sensitivities,
            state_jacobian=options.state_jacobian,
            output_mode=options.output_mode,
            sensitivity_parameter_ids=options.sensitivity_parameter_ids,
            sensitivity_linear_solver=options.sensitivity_linear_solver,
            cache_root=options.artifact_cache_root,
            compiler=options.compiler,
        ) as native:
            run = sample(native)
    if not isinstance(run, DEMetropolisZRun):
        raise RuntimeError("DEMetropolisZ worker did not return sampler state")
    return _ChainOutput(run, os.getpid(), process_time() - started)


def _single_chain(run: DEMetropolisZRun, index: int) -> DEMetropolisZRun:
    return replace(
        run,
        samples=run.samples[index : index + 1],
        accepted_by_draw=run.accepted_by_draw[index : index + 1],
        acceptance_rate_by_chain=run.acceptance_rate_by_chain[index : index + 1],
        warmup_acceptance_rate_by_chain=run.warmup_acceptance_rate_by_chain[
            index : index + 1
        ],
        nonfinite_proposals=run.nonfinite_proposals[index : index + 1],
        logdensity_evaluations_by_chain=run.logdensity_evaluations_by_chain[
            index : index + 1
        ],
        model_evaluations_by_chain=(
            run.model_evaluations_by_chain[index : index + 1]
            if run.model_evaluations_by_chain is not None
            else None
        ),
        model_cache_hits_by_chain=(
            run.model_cache_hits_by_chain[index : index + 1]
            if run.model_cache_hits_by_chain is not None
            else None
        ),
        solver_failures_by_chain=(
            run.solver_failures_by_chain[index : index + 1]
            if run.solver_failures_by_chain is not None
            else None
        ),
        noise_scale_by_chain=run.noise_scale_by_chain[index : index + 1],
        history_by_chain=(run.history_by_chain[index],),
        current_logdensity_by_chain=run.current_logdensity_by_chain[index : index + 1],
        rng_by_chain=(run.rng_by_chain[index],),
    )


def _combine_chains(
    runs: Sequence[DEMetropolisZRun], elapsed_seconds: float
) -> DEMetropolisZRun:
    first = runs[0]

    def concatenate_optional(values: Sequence[np.ndarray | None]) -> np.ndarray | None:
        if any(value is None for value in values):
            return None
        return np.concatenate([value for value in values if value is not None])

    return replace(
        first,
        samples=np.concatenate([run.samples for run in runs]),
        accepted_by_draw=np.concatenate([run.accepted_by_draw for run in runs]),
        acceptance_rate_by_chain=np.concatenate(
            [run.acceptance_rate_by_chain for run in runs]
        ),
        warmup_acceptance_rate_by_chain=np.concatenate(
            [run.warmup_acceptance_rate_by_chain for run in runs]
        ),
        nonfinite_proposals=np.concatenate([run.nonfinite_proposals for run in runs]),
        logdensity_evaluations_by_chain=np.concatenate(
            [run.logdensity_evaluations_by_chain for run in runs]
        ),
        model_evaluations_by_chain=concatenate_optional(
            [run.model_evaluations_by_chain for run in runs]
        ),
        model_cache_hits_by_chain=concatenate_optional(
            [run.model_cache_hits_by_chain for run in runs]
        ),
        solver_failures_by_chain=concatenate_optional(
            [run.solver_failures_by_chain for run in runs]
        ),
        noise_scale_by_chain=np.concatenate([run.noise_scale_by_chain for run in runs]),
        history_by_chain=tuple(run.history_by_chain[0] for run in runs),
        current_logdensity_by_chain=np.concatenate(
            [run.current_logdensity_by_chain for run in runs]
        ),
        rng_by_chain=tuple(run.rng_by_chain[0] for run in runs),
        elapsed_seconds=elapsed_seconds,
        chain_method="spawn_processes",
    )


def estimate_demetropolisz(
    model: ModelIR,
    dataset: HierarchicalDataset,
    effects: Sequence[RandomEffectSpec],
    solver_options: ScipySolverOptions | NativeValueSolverOptions,
    *,
    draws: int,
    tune: int,
    chains: int,
    workers: int,
    seed: int,
    noise: PriorSpec | float | None,
    error_model: ErrorModelKind,
    noise_proportional: PriorSpec | float | None,
    inference: ResolvedInferenceProfile,
    initial_positions: np.ndarray | None,
    initialize_from_map: bool,
    use_prepared_target: bool,
    optimize_target: bool,
    compile_target: bool,
    native_model: NativeOdeModel | None,
    max_draws: int | None,
    convergence_rhat_max: float,
    convergence_ess_min: float,
    convergence_tail_ess_min: float,
    convergence_mcse_sd_max: float,
    retain_log_likelihood: bool,
    checkpoint_state: DEMetropolisZRun | None,
    checkpoint_every: int | None,
    checkpoint_callback: Callable[[DEMetropolisZRun], None] | None,
    _worker_chain_streams: tuple[np.random.SeedSequence, ...] | None = None,
    _worker_initial_positions: np.ndarray | None = None,
    _return_raw: bool = False,
) -> HierarchicalEstimateResult | DEMetropolisZRun:
    """Fit a prepared continuous target with a resumable DE history kernel."""
    from kinedym.backends.compiled_target import CompiledTarget
    from kinedym.backends.target_codegen import UnsupportedTargetError
    from kinedym.hierarchical import (
        HierarchicalEstimateResult,
        InitializationDiagnostics,
        _arviz_diagnostics,
        _assess_sampler_health,
        _build_target_layout,
        _ess_per_second,
        _flatten_site_diagnostic_samples,
        _hierarchical_node_posteriors,
        _hierarchy_coordinates,
        _positive_coordinate_indices,
        _random_walk_coordinate_converged,
        _summarize,
        _validate_effect_support,
        _value_target_root_occupancy,
        evaluate_target,
    )
    from kinedym.joint_diagnostics import joint_diagnostic_samples
    from kinedym.prepared_target import PreparedTargetInputs
    from kinedym.target_cache import GroupTargetCache

    native_ode_spec = None
    if workers > 1 and native_model is not None:
        from kinedym.backends.native_ode import NativeOdeModel
        from kinedym.hierarchical import _NativeOdeWorkerSpec

        if not isinstance(native_model, NativeOdeModel):
            raise ValueError("parallel DEMetropolisZ requires a native ODE model")
        native_ode_spec = _NativeOdeWorkerSpec(
            artifact_cache_root=native_model.share_compilation_cache(),
            compiler=native_model.compiler_spec.choice,
            rtol=native_model.rtol,
            atol=native_model.atol,
            sensitivity_rtol=(
                native_model.sensitivity_rtol
                if native_model.forward_sensitivities
                else None
            ),
            sensitivity_atol=(
                native_model.sensitivity_atol
                if native_model.forward_sensitivities
                else None
            ),
            max_num_steps=native_model.max_num_steps,
            max_step=native_model.max_step,
            forward_sensitivities=native_model.forward_sensitivities,
            state_jacobian=native_model.state_jacobian_requested,
            output_mode=native_model.output_mode,
            sensitivity_parameter_ids=(
                native_model.sensitivity_parameter_ids
                if native_model.forward_sensitivities
                else None
            ),
            sensitivity_linear_solver=native_model.sensitivity_linear_solver,
        )
    if max_draws is not None and max_draws < draws:
        raise ValueError("max_draws must be at least draws (the round size)")
    _validate_effect_support(effects)
    streams = np.random.SeedSequence(seed).spawn(3)
    seed_streams = {
        name: int(stream.generate_state(1)[0])
        for name, stream in zip(
            ("initialization", "chains", "predictive"), streams, strict=True
        )
    }
    layout = _build_target_layout(
        effects,
        dataset,
        noise=noise,
        noise_proportional=noise_proportional,
        error_model=error_model,
        centered_effects=False,
    )
    if initial_positions is not None:
        starts_array = np.asarray(initial_positions, dtype=float)
        if starts_array.shape != (chains, layout.initial.size) or not np.all(
            np.isfinite(starts_array)
        ):
            raise ValueError(
                "initial_positions must be finite with shape (chains, dimensions)"
            )
        if initialize_from_map:
            raise ValueError(
                "initial_positions cannot be combined with MAP initialization"
            )
    preparation_started = perf_counter()
    prepared = (
        PreparedTargetInputs(
            model,
            dataset,
            effects,
            layout,
            solver_options,
            native_model=native_model,
            fast_densities=optimize_target,
        )
        if use_prepared_target
        else None
    )
    if prepared is not None:
        model, dataset, effects, layout = (
            prepared.model,
            prepared.dataset,
            prepared.effects,
            prepared.layout,
        )
    positive_coordinate_indices = _positive_coordinate_indices(layout)
    cache: GroupTargetCache | CompiledTarget | None = (
        GroupTargetCache(prepared) if prepared is not None and optimize_target else None
    )
    compiled_target: CompiledTarget | None = None
    compiled_fallback: str | None = None
    compiled_artifact: dict[str, object] | None = None
    try:
        if compile_target:
            if prepared is None or not optimize_target:
                compiled_fallback = "compiled target requires prepared optimized inputs"
            elif native_model is None:
                compiled_fallback = "compiled target requires a native ODE model"
            else:
                try:
                    compiled_target = CompiledTarget(prepared)
                except UnsupportedTargetError as error:
                    compiled_fallback = str(error)
                else:
                    cache = compiled_target
                    compiled_artifact = compiled_target.artifact_manifest()
        preparation_seconds = perf_counter() - preparation_started
        model_evaluations = 0
        model_cache_hits = 0
        solver_failures = 0
        first_in_chain = False

        def start_chain(_position: np.ndarray) -> None:
            nonlocal first_in_chain
            first_in_chain = True
            if cache is not None:
                cache.reset()

        def logdensity(position: np.ndarray) -> float:
            nonlocal \
                model_evaluations, \
                model_cache_hits, \
                solver_failures, \
                first_in_chain
            if compiled_target is not None:
                from kinedym.backends.native_ode import NativeOdeNumericalError

                try:
                    density = compiled_target.evaluate(position)
                    if first_in_chain and np.isfinite(density):
                        compiled_target.commit(position)
                    first_in_chain = False
                    return density
                except NativeOdeNumericalError:
                    solver_failures += 1
                    first_in_chain = False
                    return -np.inf
                finally:
                    model_evaluations += compiled_target.last_model_evaluations
                    if compiled_target.status in (0, 2):
                        model_cache_hits += (
                            layout.finest_groups
                            - compiled_target.last_model_evaluations
                        )
            evaluation = evaluate_target(
                model,
                dataset,
                effects,
                layout,
                position,
                solver_options,
                native_model=native_model,
                prepared_inputs=prepared,
                target_cache=cache,
            )
            model_evaluations += evaluation.model_evaluations
            model_cache_hits += evaluation.cache_hits
            if evaluation.status == "solver_failed":
                solver_failures += 1
            if first_in_chain:
                if cache is not None and evaluation.status == "ok":
                    cache.commit(position)
                first_in_chain = False
            return evaluation.log_density

        def observe(proposal: np.ndarray, accepted: bool) -> None:
            if cache is not None:
                if accepted:
                    cache.commit(proposal)
                else:
                    cache.discard()

        initialization = None
        starts = (
            _worker_initial_positions
            if _worker_initial_positions is not None
            else initial_positions
        )
        if initialize_from_map and checkpoint_state is None:
            from scipy.optimize import minimize

            started = perf_counter()
            before_model = model_evaluations
            evaluations = 0

            def objective(position: np.ndarray) -> float:
                nonlocal evaluations
                evaluations += 1
                value = logdensity(position)
                return -value if np.isfinite(value) else 1e100

            optimum = minimize(
                objective,
                layout.initial,
                method="L-BFGS-B",
                options={"maxiter": 100, "ftol": 1e-8, "gtol": 1e-5},
            )
            map_position = (
                np.asarray(optimum.x, dtype=float)
                if optimum.success
                and np.isfinite(optimum.fun)
                and np.all(np.isfinite(optimum.x))
                else layout.initial
            )
            starts = np.tile(map_position, (chains, 1))
            starts += np.random.default_rng(streams[0]).normal(
                0.0, 0.03, size=starts.shape
            )
            for index, position in enumerate(starts):
                if not np.isfinite(logdensity(position)):
                    starts[index] = map_position
            initialization = InitializationDiagnostics(
                method="L-BFGS-B",
                success=bool(optimum.success),
                status=int(optimum.status),
                message=str(optimum.message),
                objective_evaluations=int(optimum.nfev),
                logdensity_evaluations=evaluations + chains,
                model_evaluations=model_evaluations - before_model,
                elapsed_seconds=perf_counter() - started,
                gradient_source="finite_difference",
            )
            if cache is not None:
                cache.reset()

        run = checkpoint_state
        worker_process_ids: list[int] = []
        worker_cpu_seconds: list[float] = []
        history = () if run is None else run.precision_history
        budget = draws if max_draws is None else max_draws
        round_size = draws if checkpoint_every is None else checkpoint_every
        if run is not None and run.samples.shape[1] > budget:
            raise ValueError("checkpoint exceeds requested draw count")
        while run is None or (
            run.samples.shape[1] < budget and not consecutive_precision_met(history)
        ):
            completed = 0 if run is None else run.samples.shape[1]
            next_draws = min(round_size, budget - completed)
            if budget - completed - next_draws == 1:
                next_draws += 1
            if workers > 1:
                from kinedym.chain_workers import map_chain_processes
                from kinedym.hierarchical import PreparedEstimationTask

                task = PreparedEstimationTask(
                    model=model,
                    dataset=dataset,
                    effects=tuple(effects),
                    sampler="demetropolisz",
                    solver_options=solver_options,
                    noise=noise,
                    noise_proportional=noise_proportional,
                    error_model=error_model,
                    sampler_options={},
                )
                task_bytes = cloudpickle.dumps(task)
                chain_streams = np.random.SeedSequence(seed_streams["chains"]).spawn(
                    chains
                )
                requests = [
                    _ChainRequest(
                        task_bytes=task_bytes,
                        inference=inference,
                        draws=next_draws,
                        tune=tune if run is None else 0,
                        seed=seed_streams["chains"],
                        stream=chain_streams[index],
                        start=starts[index] if starts is not None else layout.initial,
                        previous=_single_chain(run, index) if run is not None else None,
                        use_prepared_target=use_prepared_target,
                        optimize_target=optimize_target,
                        compile_target=compile_target,
                        native_ode=native_ode_spec,
                        convergence_rhat_max=convergence_rhat_max,
                        convergence_ess_min=convergence_ess_min,
                        convergence_tail_ess_min=convergence_tail_ess_min,
                        convergence_mcse_sd_max=convergence_mcse_sd_max,
                    )
                    for index in range(chains)
                ]
                started = perf_counter()
                partial = map_chain_processes(_run_chain, requests, workers=workers)
                process_ids = [output.process_id for output in partial]
                if len(set(process_ids)) != chains:
                    raise ValueError("DEMetropolisZ chains did not use fresh processes")
                worker_process_ids.extend(process_ids)
                worker_cpu_seconds.extend(output.cpu_seconds for output in partial)
                elapsed = (
                    (run.elapsed_seconds if run is not None else 0.0)
                    + perf_counter()
                    - started
                )
                run = _combine_chains([output.run for output in partial], elapsed)
            else:
                run = run_demetropolisz(
                    logdensity,
                    layout.initial,
                    draws=next_draws,
                    tune=tune if run is None else 0,
                    chains=chains,
                    seed=seed_streams["chains"],
                    initial_positions=starts if run is None else None,
                    continue_from=run,
                    model_evaluation_count=lambda: model_evaluations,
                    model_cache_hit_count=lambda: model_cache_hits,
                    solver_failure_count=lambda: solver_failures,
                    chain_start=start_chain,
                    proposal_observer=observe,
                    _chain_streams=_worker_chain_streams if run is None else None,
                )
            completed = run.samples.shape[1]
            if max_draws is not None:
                history = (
                    *history,
                    PrecisionDecision(
                        completed,
                        _random_walk_coordinate_converged(
                            run.samples,
                            positive_coordinate_indices=positive_coordinate_indices,
                            rhat_max=convergence_rhat_max,
                            ess_min=convergence_ess_min,
                            tail_ess_min=convergence_tail_ess_min,
                            mcse_sd_max=convergence_mcse_sd_max,
                        ),
                    ),
                )
            stopped = completed >= budget or consecutive_precision_met(history)
            run = replace(
                run,
                precision_history=history,
                precision_draw_cap=max_draws,
                precision_stop_reason=(
                    precision_stop_reason(completed, max_draws) if stopped else None
                ),
            )
            if checkpoint_every is not None:
                if checkpoint_callback is None:
                    raise RuntimeError("checkpoint callback is missing")
                checkpoint_callback(run)
        if run is None:
            raise RuntimeError("DEMetropolisZ produced no draws")
        if _return_raw:
            return run

        samples = {
            name: np.exp(run.samples[:, :, layout.slices[name]][:, :, 0])
            for name, _ in layout.positive_sites
        }
        samples.update(
            {
                name: run.samples[:, :, layout.slices[name]][:, :, 0]
                for name, _ in layout.real_sites
            }
        )
        samples.update(
            {
                name: run.samples[:, :, layout.slices[name]]
                for name, _ in layout.eta_sites
            }
        )
        population = tuple(
            _summarize(
                effect.parameter, "population", samples[f"{effect.parameter}_mu"]
            )
            for effect in effects
            if effect.mu_prior is not None
        )
        omega = tuple(
            _summarize(
                effect.parameter,
                level.factor,
                samples[f"{effect.parameter}_omega_{level.factor}"]
                if level.variability_parameter is None
                else np.sqrt(samples[f"{level.variability_parameter}_mu"]),
            )
            for effect in effects
            for level in effect.levels
            if level.conditional is None
        )
        diagnostic_samples, _ = _flatten_site_diagnostic_samples(samples)
        joint = joint_diagnostic_samples(diagnostic_samples)
        posterior_sd = joint.posterior_sd
        diagnostics = _arviz_diagnostics(joint.samples)
        r_hat = diagnostics.r_hat
        ess = diagnostics.bulk_ess
        tail_ess = diagnostics.tail_ess
        mcse_mean = diagnostics.mcse_mean
        occupancy_evidence = _value_target_root_occupancy(
            model,
            dataset,
            effects,
            layout,
            run.samples,
            solver_options,
            native_model=native_model,
            prepared_inputs=prepared,
        )
        occupancy = (
            occupancy_evidence.counts if occupancy_evidence is not None else None
        )
        health = _assess_sampler_health(
            r_hat,
            ess,
            tail_ess,
            mcse_mean,
            posterior_sd,
            divergences=None,
            max_tree_depth_saturations=None,
            sampler="demetropolisz",
            nonfinite_proposals=int(np.sum(run.nonfinite_proposals)),
            total_proposals=int(np.sum(run.logdensity_evaluations_by_chain)),
            r_hat_threshold=inference.r_hat_threshold,
            ess_threshold=inference.ess_threshold,
            tail_ess_threshold=inference.tail_ess_threshold,
            mcse_sd_ratio_threshold=inference.mcse_sd_ratio_threshold,
            hierarchical=any(effect.levels for effect in effects),
            declared_root_events=(
                tuple(event.name for event in model.root_events) if occupancy else None
            ),
            terminal_root_events=tuple(
                event.name for event in model.root_events if event.terminal
            ),
            event_occupancy=occupancy,
            event_occupancy_reason=occupancy_evidence.reason
            if occupancy_evidence is not None
            else None,
        )
        noise_by_output = {
            output: _summarize(site, output, samples[site])
            for output, site in layout.noise_site_by_output.items()
            if site in samples
        }
        noise_proportional_by_output = {
            output: _summarize(site, output, samples[site])
            for output, site in layout.proportional_noise_site_by_output.items()
            if site in samples
        }
        pointwise = None
        if retain_log_likelihood:
            chains_pointwise = []
            for chain in run.samples:
                draws_pointwise = []
                for position in chain:
                    if compiled_target is not None:
                        density = compiled_target.evaluate(position)
                        if not np.isfinite(density):
                            raise ValueError(
                                "retained DEMetropolisZ draw has invalid "
                                "compiled density"
                            )
                        draws_pointwise.append(
                            compiled_target.pointwise_values(pending=True)
                        )
                        compiled_target.discard()
                        continue
                    replay = evaluate_target(
                        model,
                        dataset,
                        effects,
                        layout,
                        position,
                        solver_options,
                        native_model=native_model,
                        prepared_inputs=prepared,
                    )
                    if replay.pointwise_log_likelihood is None:
                        raise ValueError(
                            "retained DEMetropolisZ draw cannot be replayed"
                        )
                    draws_pointwise.append(replay.pointwise_log_likelihood)
                chains_pointwise.append(np.stack(draws_pointwise))
            pointwise = {"observed": np.stack(chains_pointwise)}
        total_evaluations = int(np.sum(run.logdensity_evaluations_by_chain))
        assert run.solver_failures_by_chain is not None
        assert run.model_evaluations_by_chain is not None
        failure_count = int(np.sum(run.solver_failures_by_chain))
        return HierarchicalEstimateResult(
            precision_checkpoints=tuple(decision.to_json() for decision in history),
            precision_draw_cap=max_draws,
            precision_stop_reason=run.precision_stop_reason,
            proportional_likelihood_semantics=dataset.proportional_likelihood_semantics(
                error_model
            ),
            population=population,
            omega=omega,
            nodes=_hierarchical_node_posteriors(
                effects, dataset, samples, centered=False
            ),
            hierarchy_coordinates=_hierarchy_coordinates(
                model, dataset, effects, centered=False, slices=layout.slices
            ),
            joint_diagnostics=joint.summary,
            r_hat=r_hat,
            ess=ess,
            divergences=None,
            noise=(
                _summarize("sigma", "observation", samples["sigma"])
                if "sigma" in samples
                else None
            ),
            noise_proportional=(
                _summarize(
                    "sigma_proportional", "observation", samples["sigma_proportional"]
                )
                if "sigma_proportional" in samples
                else None
            ),
            noise_by_output=noise_by_output,
            noise_proportional_by_output=noise_proportional_by_output,
            sampler="demetropolisz",
            seed_streams=seed_streams,
            acceptance_rate=tuple(
                float(value) for value in run.acceptance_rate_by_chain
            ),
            warmup_acceptance_rate=tuple(
                float(value) for value in run.warmup_acceptance_rate_by_chain
            ),
            demetropolisz_noise_scale=tuple(
                float(value) for value in run.noise_scale_by_chain
            ),
            demetropolisz_history_size=tuple(
                len(history) for history in run.history_by_chain
            ),
            nonfinite_proposals=tuple(int(value) for value in run.nonfinite_proposals),
            model_evaluations=tuple(
                int(value) for value in run.model_evaluations_by_chain
            ),
            model_cache_hits=(
                tuple(int(value) for value in run.model_cache_hits_by_chain)
                if run.model_cache_hits_by_chain is not None
                else None
            ),
            logdensity_evaluations=tuple(
                int(value) for value in run.logdensity_evaluations_by_chain
            ),
            initialization=initialization,
            tail_ess=tail_ess,
            mcse_mean=mcse_mean,
            health=health,
            event_occupancy=occupancy or {},
            event_occupancy_evidence=occupancy_evidence,
            noise_scale_source=(
                "not_applicable"
                if layout.discrete_error
                else "declared_fixed"
                if isinstance(noise, int | float)
                else "declared_prior"
                if noise is not None
                else dataset.sigma_source
            ),
            noise_scale_by_output=dataset.sigma_by_output,
            chain_method=run.chain_method,
            sample_stats={"accepted": run.accepted_by_draw},
            solver_failures=failure_count,
            solver_failure_rate=(
                failure_count / total_evaluations if total_evaluations else None
            ),
            log_likelihood=pointwise,
            target_preparation={
                "integration_backend": "lsoda" if native_model is not None else "scipy",
                "enabled": prepared is not None,
                "optimized": cache is not None,
                "compiled": compiled_target is not None,
                "compiled_fallback": compiled_fallback,
                "compiled_artifact": compiled_artifact,
                "elapsed_seconds": preparation_seconds,
                "workers": workers,
                "worker_process_ids": tuple(worker_process_ids),
                "worker_chain_cpu_seconds": tuple(worker_cpu_seconds),
            },
            sampling_seconds=run.elapsed_seconds,
            bulk_ess_per_second=_ess_per_second(ess, run.elapsed_seconds),
            tail_ess_per_second=_ess_per_second(tail_ess, run.elapsed_seconds),
            inference=inference,
        )
    finally:
        if compiled_target is not None:
            compiled_target.close()
