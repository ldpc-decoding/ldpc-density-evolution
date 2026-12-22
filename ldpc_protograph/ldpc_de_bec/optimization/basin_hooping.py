"""Ищет двоичный протограф методом basin-hopping.

Каждая цепь меняет несколько рёбер, уточняет веса методом Adam и принимает
предложение по правилу Метрополиса. Результат хранит лучшую матрицу и историю цепей.
"""

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

if __package__ == "optimization":
    from density_evolution import binary_log_ber
else:
    from ..density_evolution import binary_log_ber
from .optimize_protograph import DEFAULT_OUTPUT, read_weights
from .trainable_density_evolution import symbol_erasure


@dataclass
class Candidate:
    weights: np.ndarray
    binary: np.ndarray
    log_ber: float


@dataclass
class SearchResult:
    best: Candidate
    initial_log_ber: float
    # Row = chain, column = round (zero is the common Adam start).
    current_history: np.ndarray
    best_history: np.ndarray


@dataclass
class BasinHoppingOptimizer:
    epsilon: float = 0.45
    iterations: int = 20
    rounds: int = 20
    chains: int = 2
    adam_steps: int = 10
    learning_rate: float = 0.03
    start_flips: int = 4
    end_flips: int = 1
    start_temperature: float = 1.0
    end_temperature: float = 0.05
    seed: int = 40
    parameterization: str = "clip"

    def __post_init__(self):
        if not 0 < self.epsilon <= 1 or min(self.iterations, self.rounds, self.chains) < 1 or self.adam_steps < 0:
            raise ValueError("Check epsilon in (0, 1], positive search lengths and nonnegative Adam steps")
        if not 1 <= self.end_flips <= self.start_flips or not 0 < self.end_temperature <= self.start_temperature < np.inf:
            raise ValueError("Flip counts and temperatures must be positive and nonincreasing")
        if not 0 < self.learning_rate < np.inf or self.parameterization not in ("clip", "logit"):
            raise ValueError("Expected positive finite learning rate and clip or logit parameterization")

    def refine(self, weights):
        """Уточнить веса методом Adam и выбрать лучшую из округлённых матриц."""
        weights = torch.tensor(read_weights(weights), dtype=torch.float64)
        binary = (weights.numpy() >= 0.5).astype(np.uint8)
        score = binary_log_ber(binary, self.epsilon, self.iterations)
        best = Candidate(weights.numpy().copy(), binary, score)
        initial_score = score
        if not self.adam_steps or np.isneginf(score):
            return best, initial_score

        use_logits = self.parameterization == "logit"
        if use_logits:
            interior = torch.where(weights == 0, 0.001, torch.where(weights == 1, 0.999, weights))
            parameter = interior.logit().requires_grad_()
        else:
            parameter = weights.requires_grad_()
        optimizer = torch.optim.Adam([parameter], lr=self.learning_rate)

        for _ in range(self.adam_steps):
            optimizer.zero_grad()
            weights = parameter.sigmoid() if use_logits else parameter
            erasure = symbol_erasure(weights, self.epsilon, self.iterations).mean()
            if erasure.item() < torch.finfo(weights.dtype).tiny:
                break
            # The factor 1/2 for fair guesses drops out of the log-BER gradient.
            erasure.log().backward()
            if not torch.isfinite(parameter.grad).all():
                raise FloatingPointError("Nonfinite BEC gradient during local Adam search")
            optimizer.step()
            with torch.no_grad():
                weights = parameter.sigmoid() if use_logits else parameter.clamp_(0, 1)
                rounded = (weights.numpy() >= 0.5).astype(np.uint8)
                if not np.array_equal(rounded, binary):
                    binary = rounded
                    score = binary_log_ber(binary, self.epsilon, self.iterations)
                if score <= best.log_ber:
                    best = Candidate(weights.numpy().copy(), binary, score)
                if np.isneginf(score):
                    break
        return best, initial_score

    def optimize(self, initial):
        """Вернуть минимум двоичного log(BER) по всем шагам и цепям поиска."""
        initial = read_weights(initial)
        start, initial_score = self.refine(initial)
        temperatures = np.geomspace(self.start_temperature, self.end_temperature, self.rounds)
        flips = np.rint(np.linspace(self.start_flips, self.end_flips, self.rounds)).astype(int).clip(max=initial.size)
        current_history = np.full((self.chains, self.rounds + 1), start.log_ber)
        best_history = current_history.copy()
        winner = start
        for chain, child_seed in enumerate(np.random.SeedSequence(self.seed).spawn(self.chains)):
            rng = np.random.default_rng(child_seed)
            current = best = start
            for step, (temperature, count) in enumerate(zip(temperatures, flips), start=1):
                if np.isneginf(best.log_ber):
                    current_history[chain, step:] = best_history[chain, step:] = best.log_ber
                    break
                weights = current.weights.copy()
                positions = rng.choice(weights.size, count, replace=False)
                weights.flat[positions] = np.where(current.binary.flat[positions], 0.25, 0.75)
                proposal, _ = self.refine(weights)
                increase = proposal.log_ber - current.log_ber
                if increase <= 0 or rng.random() < np.exp(-increase / temperature):
                    current = proposal
                if current.log_ber < best.log_ber:
                    best = current
                current_history[chain, step] = current.log_ber
                best_history[chain, step] = best.log_ber
            if best.log_ber < winner.log_ber:
                winner = best
        return SearchResult(winner, initial_score, current_history, best_history)


def optimize_protograph(initial, *, epsilon=0.45, iterations=20, rounds=20, chains=2,
                        adam_steps=10, learning_rate=0.03, start_flips=4, end_flips=1,
                        start_temperature=1.0, end_temperature=0.05, seed=40,
                        parameterization="clip"):
    optimizer = BasinHoppingOptimizer(
        epsilon=epsilon, iterations=iterations, rounds=rounds, chains=chains,
        adam_steps=adam_steps, learning_rate=learning_rate, start_flips=start_flips,
        end_flips=end_flips, start_temperature=start_temperature,
        end_temperature=end_temperature, seed=seed, parameterization=parameterization,
    )
    return optimizer.optimize(initial)


def save_matrix(result, output_dir=DEFAULT_OUTPUT):
    """Atomically save the winning binary matrix in the BEC text format."""
    matrix = result.best.binary
    rows, cols = matrix.shape
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"basin_hooping_{rows}x{cols}_.txt"
    with NamedTemporaryFile(dir=directory, prefix="basin_hooping_", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savetxt(temporary, matrix, fmt="%d")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
