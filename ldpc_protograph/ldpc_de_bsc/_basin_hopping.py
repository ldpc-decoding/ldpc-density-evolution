"""Search binary BSC protographs with edge flips and short Adam runs."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
import math
from multiprocessing import get_context

import numpy as np
import torch

from ._optimization import DECODERS as DECODERS, Candidate, _get_decoder, minimize


@dataclass
class ChainResult:
    best: Candidate
    best_round: int
    current_ber_history: list[float]
    best_ber_history: list[float]
    accepted_moves: int
    uphill_moves: int
    de_evaluations: int


@dataclass
class BasinHoppingResult:
    initial_ber: float
    initial_binary_ber: float
    chains: list[ChainResult]
    best_chain: int
    de_evaluations: int

    @property
    def best(self):
        return self.chains[self.best_chain].best


def _mutate(candidate, count, rng):
    weights = candidate.weights.copy()
    edges = rng.choice(weights.size, size=count, replace=False)
    # Put every chosen weight on the opposite side of the rounding threshold.
    weights.flat[edges] = np.where(candidate.binary.flat[edges] == 1, 0.25, 0.75)
    return weights


def _accept(current_ber, proposed_ber, temperature, rng):
    if proposed_ber <= current_ber:
        return True
    if current_ber <= 0:
        return False
    increase = math.log(proposed_ber) - math.log(current_ber)
    return rng.random() < math.exp(-increase / temperature)


def _run_chain(seed, *, start, temperatures, flip_counts, local_search):
    rng = np.random.default_rng(seed)
    current = best = start
    best_round = accepted = uphill = evaluations = 0
    current_history = [current.relaxed_ber]
    best_history = [best.relaxed_ber]

    for round_number, (temperature, count) in enumerate(zip(temperatures, flip_counts), start=1):
        if best.relaxed_ber == 0:
            break

        local = local_search(_mutate(current, count, rng))
        evaluations += local.de_evaluations
        proposal = local.best
        if _accept(current.relaxed_ber, proposal.relaxed_ber, temperature, rng):
            accepted += 1
            uphill += int(proposal.relaxed_ber > current.relaxed_ber)
            current = proposal
        if proposal.relaxed_ber <= best.relaxed_ber:
            best, best_round = proposal, round_number

        current_history.append(current.relaxed_ber)
        best_history.append(best.relaxed_ber)

    return ChainResult(best, best_round, current_history, best_history, accepted, uphill, evaluations)


def optimize_protograph(
    protograph, *, tau, decoder="a", iterations=50, rounds=100, chains=4, workers=1,
    adam_steps=20, learning_rate=0.03, start_flips=6, end_flips=1,
    start_temperature=1.0, end_temperature=0.05, seed=40, parameterization="clip",
):
    """Run independent chains from a common Adam start and keep the best binary protograph."""
    if not math.isfinite(tau) or not 0 < tau <= 0.5 or iterations < 1:
        raise ValueError("Expected finite tau in (0, 0.5] and at least one DE iteration")
    if min(rounds, chains, workers) < 1 or adam_steps < 0:
        raise ValueError("Rounds, chains and workers must be positive, and Adam steps nonnegative")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite")
    if not 1 <= end_flips <= start_flips:
        raise ValueError("Flip counts must be positive and nonincreasing")
    if not 0 < end_temperature <= start_temperature < math.inf:
        raise ValueError("Temperatures must be positive, finite and nonincreasing")
    if parameterization not in ("clip", "logit"):
        raise ValueError("Parameterization must be 'clip' or 'logit'")

    decoder_type = _get_decoder(decoder)
    local_search = partial(
        minimize, decoder=decoder_type, tau=tau, iterations=iterations,
        adam_steps=adam_steps, learning_rate=learning_rate, use_logits=parameterization == "logit",
    )
    initial = local_search(protograph)
    temperatures = np.geomspace(start_temperature, end_temperature, rounds)
    flip_counts = np.rint(np.linspace(start_flips, end_flips, rounds)).astype(int)
    flip_counts = np.minimum(flip_counts, initial.best.binary.size)
    seeds = np.random.SeedSequence(seed).spawn(chains)
    run_chain = partial(
        _run_chain, start=initial.best, temperatures=temperatures, flip_counts=flip_counts,
        local_search=local_search,
    )

    process_count = min(workers, chains)
    if process_count == 1 or initial.best.relaxed_ber == 0:
        results = list(map(run_chain, seeds))
    else:
        with ProcessPoolExecutor(
            max_workers=process_count, mp_context=get_context("spawn"),
            initializer=torch.set_num_threads, initargs=(1,),
        ) as pool:
            results = list(pool.map(run_chain, seeds))

    best_chain = min(range(chains), key=lambda index: results[index].best.relaxed_ber)
    evaluations = initial.de_evaluations + sum(result.de_evaluations for result in results)
    return BasinHoppingResult(initial.initial_ber, initial.initial_binary_ber, results, best_chain, evaluations)
