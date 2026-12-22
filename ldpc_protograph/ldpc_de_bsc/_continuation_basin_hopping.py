"""Search binary BSC protographs with tau-continuation and basin-hopping (edge flips + Adam)."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
import math
from multiprocessing import get_context

import numpy as np
import torch

from ._basin_hopping import _accept, _mutate
from ._optimization import (
    DECODERS as DECODERS,
    Candidate,
    _get_decoder,
    _tau_ber_rank,
    _validate_continuation_params,
    minimize,
)


@dataclass
class ContinuationChainResult:
    best: Candidate
    best_tau: float
    best_passed: bool
    best_round: int
    final_tau: float
    tau_switches: int
    current_ber_history: list[float]
    best_ber_history: list[float]
    tau_history: list[float]
    best_tau_history: list[float]
    accepted_moves: int
    uphill_moves: int
    de_evaluations: int


@dataclass
class ContinuationBasinHoppingResult:
    initial_tau: float
    initial_ber: float
    initial_binary_ber: float
    start_tau: float
    chains: list[ContinuationChainResult]
    best_chain: int
    de_evaluations: int

    @property
    def best(self):
        return self.chains[self.best_chain].best

    @property
    def best_tau(self):
        return self.chains[self.best_chain].best_tau

    @property
    def best_passed(self):
        return self.chains[self.best_chain].best_passed


def _evaluate_candidate(candidate, *, decoder_type, tau, iterations):
    with torch.no_grad():
        relaxed_ber = decoder_type(candidate.weights, tau, iterations).de()[-1].item()
        if np.array_equal(candidate.binary, candidate.weights):
            binary_ber = relaxed_ber
            evals = 1
        else:
            binary_ber = decoder_type(candidate.binary, tau, iterations).de()[-1].item()
            evals = 2
    return (
        Candidate(
            candidate.binary,
            candidate.weights,
            binary_ber,
            relaxed_ber,
            candidate.adam_step,
        ),
        evals,
    )


def _advance_tau(
    candidate,
    *,
    decoder_type,
    current_tau,
    tau_step,
    tau_max,
    ber_threshold,
    iterations,
    best,
    best_tau,
    best_passed,
    best_rank,
    best_round,
    round_number,
):
    switches = 0
    evaluations = 0

    cand_passed = candidate.relaxed_ber <= ber_threshold
    cand_rank = _tau_ber_rank(cand_passed, current_tau, candidate.relaxed_ber)
    if cand_rank <= best_rank:
        best, best_tau, best_passed, best_rank, best_round = (
            candidate,
            current_tau,
            cand_passed,
            cand_rank,
            round_number,
        )

    while candidate.relaxed_ber <= ber_threshold and current_tau < tau_max:
        current_tau = min(current_tau + float(tau_step), float(tau_max))
        switches += 1
        candidate, step_evals = _evaluate_candidate(
            candidate, decoder_type=decoder_type, tau=current_tau, iterations=iterations
        )
        evaluations += step_evals
        cand_passed = candidate.relaxed_ber <= ber_threshold
        cand_rank = _tau_ber_rank(cand_passed, current_tau, candidate.relaxed_ber)
        if cand_rank <= best_rank:
            best, best_tau, best_passed, best_rank, best_round = (
                candidate,
                current_tau,
                cand_passed,
                cand_rank,
                round_number,
            )

    return candidate, current_tau, switches, evaluations, best, best_tau, best_passed, best_rank, best_round


def _run_chain(
    seed,
    *,
    start,
    start_tau,
    best_start,
    best_start_tau,
    best_start_passed,
    tau_step,
    tau_max,
    ber_threshold,
    decoder_type,
    iterations,
    temperatures,
    flip_counts,
    adam_steps,
    learning_rate,
    use_logits,
):
    rng = np.random.default_rng(seed)
    current = start
    current_tau = float(start_tau)
    best = best_start
    best_tau = float(best_start_tau)
    best_passed = bool(best_start_passed)
    best_rank = _tau_ber_rank(best_passed, best_tau, best.relaxed_ber)
    best_round = accepted = uphill = evaluations = tau_switches = 0

    current_history = [current.relaxed_ber]
    best_history = [best.relaxed_ber]
    tau_history = [current_tau]
    best_tau_history = [best_tau]

    for round_number, (temperature, count) in enumerate(zip(temperatures, flip_counts), start=1):
        if current_tau >= tau_max and best_tau >= tau_max and best.relaxed_ber == 0:
            break

        local = minimize(
            _mutate(current, count, rng),
            decoder=decoder_type,
            tau=current_tau,
            iterations=iterations,
            adam_steps=adam_steps,
            learning_rate=learning_rate,
            use_logits=use_logits,
        )
        evaluations += local.de_evaluations
        proposal = local.best

        if proposal.relaxed_ber <= ber_threshold and current_tau < tau_max:
            accepted += 1
            (
                current,
                current_tau,
                step_switches,
                step_evals,
                best,
                best_tau,
                best_passed,
                best_rank,
                best_round,
            ) = _advance_tau(
                proposal,
                decoder_type=decoder_type,
                current_tau=current_tau,
                tau_step=tau_step,
                tau_max=tau_max,
                ber_threshold=ber_threshold,
                iterations=iterations,
                best=best,
                best_tau=best_tau,
                best_passed=best_passed,
                best_rank=best_rank,
                best_round=best_round,
                round_number=round_number,
            )
            tau_switches += step_switches
            evaluations += step_evals
        else:
            cand_passed = proposal.relaxed_ber <= ber_threshold
            cand_rank = _tau_ber_rank(cand_passed, current_tau, proposal.relaxed_ber)
            if cand_rank <= best_rank:
                best, best_tau, best_passed, best_rank, best_round = (
                    proposal,
                    current_tau,
                    cand_passed,
                    cand_rank,
                    round_number,
                )

            if _accept(current.relaxed_ber, proposal.relaxed_ber, temperature, rng):
                accepted += 1
                uphill += int(proposal.relaxed_ber > current.relaxed_ber)
                current = proposal

        current_history.append(current.relaxed_ber)
        best_history.append(best.relaxed_ber)
        tau_history.append(current_tau)
        best_tau_history.append(best_tau)

    return ContinuationChainResult(
        best=best,
        best_tau=best_tau,
        best_passed=best_passed,
        best_round=best_round,
        final_tau=current_tau,
        tau_switches=tau_switches,
        current_ber_history=current_history,
        best_ber_history=best_history,
        tau_history=tau_history,
        best_tau_history=best_tau_history,
        accepted_moves=accepted,
        uphill_moves=uphill,
        de_evaluations=evaluations,
    )


def optimize_continuation_basin_hopping(
    protograph,
    *,
    tau_init=0.02,
    tau_step=0.002,
    tau_max=0.5,
    ber_threshold=1e-5,
    decoder="b",
    iterations=20,
    rounds=100,
    chains=4,
    workers=1,
    adam_steps=20,
    learning_rate=0.03,
    start_flips=6,
    end_flips=1,
    start_temperature=1.0,
    end_temperature=0.05,
    seed=40,
    parameterization="clip",
):
    """Run basin-hopping chains whose tau advances whenever relaxed DE BER clears ber_threshold."""
    _validate_continuation_params(tau_init, tau_step, tau_max, ber_threshold)
    if iterations < 1 or min(rounds, chains, workers) < 1 or adam_steps < 0:
        raise ValueError(
            "iterations, rounds, chains and workers must be positive, and adam_steps nonnegative"
        )
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if not 1 <= end_flips <= start_flips:
        raise ValueError("Flip counts must be positive and nonincreasing")
    if not 0 < end_temperature <= start_temperature < math.inf:
        raise ValueError("Temperatures must be positive, finite and nonincreasing")
    if parameterization not in ("clip", "logit"):
        raise ValueError("Parameterization must be 'clip' or 'logit'")

    decoder_type = _get_decoder(decoder)
    use_logits = parameterization == "logit"
    current_tau = float(tau_init)

    initial = minimize(
        protograph,
        decoder=decoder_type,
        tau=current_tau,
        iterations=iterations,
        adam_steps=adam_steps,
        learning_rate=learning_rate,
        use_logits=use_logits,
    )
    evaluations = initial.de_evaluations

    init_passed = initial.best.relaxed_ber <= ber_threshold
    init_rank = _tau_ber_rank(init_passed, current_tau, initial.best.relaxed_ber)
    start, start_tau, _, advance_evals, best_start, best_start_tau, best_start_passed, _, _ = (
        _advance_tau(
            initial.best,
            decoder_type=decoder_type,
            current_tau=current_tau,
            tau_step=tau_step,
            tau_max=float(tau_max),
            ber_threshold=ber_threshold,
            iterations=iterations,
            best=initial.best,
            best_tau=current_tau,
            best_passed=init_passed,
            best_rank=init_rank,
            best_round=0,
            round_number=0,
        )
    )
    evaluations += advance_evals

    temperatures = np.geomspace(start_temperature, end_temperature, rounds)
    flip_counts = np.rint(np.linspace(start_flips, end_flips, rounds)).astype(int)
    flip_counts = np.minimum(flip_counts, start.binary.size)
    seeds = np.random.SeedSequence(seed).spawn(chains)

    run_chain = partial(
        _run_chain,
        start=start,
        start_tau=start_tau,
        best_start=best_start,
        best_start_tau=best_start_tau,
        best_start_passed=best_start_passed,
        tau_step=float(tau_step),
        tau_max=float(tau_max),
        ber_threshold=float(ber_threshold),
        decoder_type=decoder_type,
        iterations=iterations,
        temperatures=temperatures,
        flip_counts=flip_counts,
        adam_steps=adam_steps,
        learning_rate=learning_rate,
        use_logits=use_logits,
    )

    process_count = min(workers, chains)
    if process_count == 1 or (start_tau >= tau_max and best_start_tau >= tau_max and best_start.relaxed_ber == 0):
        results = list(map(run_chain, seeds))
    else:
        with ProcessPoolExecutor(
            max_workers=process_count,
            mp_context=get_context("spawn"),
            initializer=torch.set_num_threads,
            initargs=(1,),
        ) as pool:
            results = list(pool.map(run_chain, seeds))

    best_chain = min(
        range(chains),
        key=lambda index: _tau_ber_rank(
            results[index].best_passed,
            results[index].best_tau,
            results[index].best.relaxed_ber,
        ),
    )
    evaluations += sum(result.de_evaluations for result in results)
    return ContinuationBasinHoppingResult(
        initial_tau=float(tau_init),
        initial_ber=initial.initial_ber,
        initial_binary_ber=initial.initial_binary_ber,
        start_tau=start_tau,
        chains=results,
        best_chain=best_chain,
        de_evaluations=evaluations,
    )
