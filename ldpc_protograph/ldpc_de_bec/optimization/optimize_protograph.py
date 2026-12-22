"""Оптимизирует веса рёбер протографа проекционным градиентным спуском.

По мере обучения повышает вероятность стирания канала, затем перебирает
двоичные значения оставшихся дробных весов и выбирает минимум log(BER).
CLI сохраняет промежуточную матрицу для возобновления перебора.
"""

import argparse
from dataclasses import dataclass, fields
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

# Поддерживаем запуск скрипта и импорт из каталога ldpc_de_bec.
if __package__ == "optimization":
    from density_evolution import binary_log_ber
    from .trainable_density_evolution import symbol_erasure
elif __package__:
    from ..density_evolution import binary_log_ber
    from .trainable_density_evolution import symbol_erasure
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from ldpc_protograph.ldpc_de_bec.density_evolution import binary_log_ber
    from ldpc_protograph.ldpc_de_bec.optimization.trainable_density_evolution import symbol_erasure


HERE = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = HERE / "data" / "protograph"


def read_weights(values):
    weights = np.asarray(values, dtype=np.float64)
    if weights.ndim != 2 or not weights.size:
        raise ValueError("Expected a nonempty two-dimensional initial matrix")
    if not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1)):
        raise ValueError("Every initial edge probability must be in [0, 1]")
    return weights


@dataclass
class GradientOptimizer:
    iterations: int = 50
    epsilon_start: float = 0.55
    epsilon_max: float = 0.56
    epsilon_step: float = 0.005
    target_ber: float = 1e-8
    learning_rate: float = 0.001
    max_epochs: int = 4000
    patience: int = 1000

    def __post_init__(self):
        if not 0 < self.epsilon_start <= self.epsilon_max <= 1:
            raise ValueError("Expected 0 < epsilon_start <= epsilon_max <= 1")
        if not 0 < self.epsilon_step <= 1 or self.epsilon_max + self.epsilon_step == self.epsilon_max:
            raise ValueError("epsilon_step must advance the channel")
        if min(self.iterations, self.max_epochs, self.patience) < 1:
            raise ValueError("Iterations, epochs and patience must be positive")
        if not 0 < self.target_ber < 0.5 or not 0 < self.learning_rate < np.inf:
            raise ValueError("Invalid target BER or learning rate")

    def train(self, weights):
        """Projected GD with channel continuation and gradient-sign LR control."""
        weights = read_weights(weights)
        epsilon = self.epsilon_start
        rate = self.learning_rate
        previous = None
        best_entropy = np.inf
        stale = 0
        epoch = 0
        while epoch < self.max_epochs:
            trial = weights if previous is None else np.clip(weights - rate * previous, 0.0, 1.0)
            param = torch.tensor(trial, dtype=torch.float64, requires_grad=True)
            erasure = symbol_erasure(param, epsilon, self.iterations).mean()
            probability = erasure.item()
            if not np.isfinite(probability):
                raise FloatingPointError("DE produced a nonfinite erasure probability")
            if probability * 0.5 <= self.target_ber and epsilon < self.epsilon_max:
                # The reference scheduler retains the last accepted weights and
                # discards gradients computed at the old channel quality.
                epsilon = min(epsilon + self.epsilon_step, self.epsilon_max)
                previous = None
                rate = self.learning_rate
                continue
            if probability < np.finfo(np.float64).tiny:
                print(f"Reached the float64 training precision limit at epsilon={epsilon:g}")
                return trial, epsilon

            # log(BER) and log(mean erasure) differ by the constant -log(2).
            erasure.log().backward()
            gradient = param.grad.detach().numpy()
            if not np.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite log-BER gradient")
            if previous is not None:
                flips = np.count_nonzero(np.sign(previous) != np.sign(gradient))
                if flips > 6 and rate > self.learning_rate:
                    rate = self.learning_rate
                    continue
                if flips > 3:
                    rate = max(self.learning_rate, 0.5 * rate)
                elif flips == 0:
                    rate *= 1.1

            weights, previous = trial, gradient
            fractional = weights[(weights > 0) & (weights < 1)]
            entropy = -np.sum(fractional * np.log2(fractional)
                              + (1 - fractional) * np.log1p(-fractional) / np.log(2))
            epoch += 1
            if epoch == 1 or epoch % 100 == 0:
                print(f"Epoch {epoch}: epsilon={epsilon:g}, BER={probability/2:.4e}, "
                      f"fractional={fractional.size}, entropy={entropy:.4f}", flush=True)
            if not fractional.size and np.all((1 - 2 * weights) * np.sign(gradient) == 1):
                print(f"Integer boundary reached at epoch {epoch}")
                break
            if entropy < best_entropy:
                best_entropy, stale = entropy, 0
            else:
                stale += 1
                if stale >= self.patience:
                    print(f"Entropy patience reached at epoch {epoch}")
                    break
        return weights, epsilon

    def optimize(self, initial, max_candidates=0):
        """Обучить веса и вернуть лучшую двоичную матрицу вместе с её log(BER)."""
        weights, epsilon = self.train(initial)
        return self.select(weights, epsilon, self.iterations, max_candidates)

    @staticmethod
    def select(weights, epsilon, iterations, max_candidates=0):
        weights = read_weights(weights)
        if not 0 <= epsilon <= 1 or iterations < 0 or max_candidates < 0:
            raise ValueError("Invalid channel, iteration count or candidate limit")
        positions = (weights > 0) & (weights < 1)
        r = int(np.count_nonzero(positions))
        count = 2 ** r
        print(f"Final selection at epsilon={epsilon:g}: {r} fractional entries, "
              f"{count} binary completions", flush=True)
        if max_candidates and count > max_candidates:
            raise ValueError(f"Enumeration exceeds --max-candidates {max_candidates}. "
                             "Use --resume with the saved checkpoint and an explicit larger "
                             "limit, or --max-candidates 0 for unlimited enumeration.")
        matrix = (weights == 1).astype(np.uint8)
        best, best_score = None, np.inf
        for assignment in product((0, 1), repeat=r):
            matrix[positions] = assignment
            score = binary_log_ber(matrix, epsilon, iterations)
            if np.isnan(score):
                raise FloatingPointError("DE produced NaN during binary selection")
            if best is None or score < best_score:
                best, best_score = matrix.copy(), score
        return best, best_score


def train(weights, args):
    options = {field.name: getattr(args, field.name) for field in fields(GradientOptimizer)}
    return GradientOptimizer(**options).train(weights)


select = GradientOptimizer.select


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init", type=Path, help="Text matrix of initial edge probabilities")
    source.add_argument("--resume", type=Path, help="Run only final selection from a saved .npz")
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--epsilon-start", type=float, default=0.55)
    parser.add_argument("--epsilon-max", type=float, default=0.56)
    parser.add_argument("--epsilon-step", type=float, default=0.005)
    parser.add_argument("--target-ber", type=float, default=1e-8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--max-epochs", type=int, default=4000)
    parser.add_argument("--patience", type=int, default=1000)
    parser.add_argument("--max-candidates", type=int, default=0, help="0 allows unlimited enumeration (default)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-name", help="Filename for the selected binary matrix")
    args = parser.parse_args()
    if args.output_name and (Path(args.output_name).name != args.output_name or not args.output_name.endswith(".txt")):
        parser.error("--output-name must be a .txt filename")
    if min(args.rows, args.cols, args.iterations, args.max_epochs, args.patience) < 1:
        parser.error("Dimensions, iterations, epochs and patience must be positive")
    if args.seed < 0 or args.max_candidates < 0:
        parser.error("Seed and candidate limit must be nonnegative")
    if not 0 < args.epsilon_start <= args.epsilon_max <= 1:
        parser.error("Expected 0 < epsilon-start <= epsilon-max <= 1")
    if not 0 < args.epsilon_step <= 1 or args.epsilon_max + args.epsilon_step == args.epsilon_max:
        parser.error("epsilon-step must advance the channel and be at most 1")
    if not 0 < args.target_ber < 0.5 or not 0 < args.learning_rate < np.inf:
        parser.error("Expected 0 < target-ber < 0.5 and finite positive learning-rate")
    return args


def main():
    args = parse_args()
    output = args.output_dir.resolve()
    for submodule in ("de-proto-trainable", "ldpc-for-flash-memory"):
        if output.is_relative_to((HERE.parents[1] / submodule).resolve()):
            raise ValueError("Choose an output directory outside the submodules")
    output.mkdir(parents=True, exist_ok=True)
    if args.resume:
        with np.load(args.resume, allow_pickle=False) as data:
            weights = read_weights(data["weights"])
            epsilon = float(data["epsilon"])
            iterations = int(data["iterations"])
        if not 0 < epsilon <= 1 or iterations < 1:
            raise ValueError("Invalid channel or iteration count in checkpoint")
    else:
        if args.init:
            weights = read_weights(np.loadtxt(args.init, ndmin=2))
        else:
            rng = np.random.default_rng(args.seed)
            weights = np.clip(rng.normal(0.5, 0.1, (args.rows, args.cols)), 0, 1)
        weights, epsilon = train(weights, args)
        iterations = args.iterations
        rows, cols = weights.shape
        # Unique checkpoint survives an interrupted or capped final search.
        with NamedTemporaryFile(dir=output, prefix=f"relaxed_{rows}x{cols}_",
                                suffix=".npz", delete=False) as stream:
            np.savez(stream, weights=weights, epsilon=epsilon, iterations=iterations)
        print(f"Final-selection checkpoint: {stream.name}", flush=True)

    matrix, score = select(weights, epsilon, iterations, args.max_candidates)
    rows, cols = matrix.shape
    final = output / (args.output_name or f"optimaz_{rows}x{cols}.txt")
    with NamedTemporaryFile(mode="w", dir=output, delete=False) as stream:
        np.savetxt(stream, matrix, fmt="%d")
    Path(stream.name).replace(final)
    print(f"Final log10(BER)={score/np.log(10):.8g} at epsilon={epsilon:g}, "
          f"iterations={iterations}, edges={matrix.sum()}")
    print(f"Protograph: {final}")


if __name__ == "__main__":
    main()
