"""Строит матрицы Staircase и Triangle по RFC 5170.

Оба варианта используют одну процедуру заполнения исходных столбцов.
Triangle продолжает ту же последовательность случайных чисел в правом блоке.
"""

import argparse
from operator import index
from pathlib import Path

import numpy as np


class Rfc5170Generator:
    def __init__(self, k=5, n=10, n1=3, seed=1):
        self.k, self.n, self.n1, self.seed = map(index, (k, n, n1, seed))
        if self.k < 2 or not 3 <= self.n1 <= 10 or self.n - self.k < self.n1:
            raise ValueError("Expected k >= 2, 3 <= n1 <= 10, and n-k >= n1")
        if not 1 <= self.seed < 2**31 - 1:
            raise ValueError("Expected a seed in [1, 2147483646]")

    def staircase_with_rng(self):
        k, n, n1 = self.k, self.n, self.n1
        checks = n - k
        modulus = 2**31 - 1
        state = self.seed

        def draw(limit):
            nonlocal state
            state = (16807 * state) % modulus
            return int(float(limit) * state / modulus)

        matrix = np.zeros((checks, n), dtype=np.uint8)
        pool = [i % checks for i in range(n1 * k)]
        first = 0
        for col in range(k):
            for _ in range(n1):
                # The RFC tests availability before drawing. Rejected draws count.
                if any(not matrix[pool[i], col] for i in range(first, len(pool))):
                    while True:
                        slot = first + draw(len(pool) - first)
                        row = pool[slot]
                        if not matrix[row, col]:
                            break
                    pool[slot] = pool[first]
                    first += 1
                else:
                    row = draw(checks)
                    while matrix[row, col]:
                        row = draw(checks)
                matrix[row, col] = 1

        for row in matrix:
            degree = np.count_nonzero(row[:k])
            while degree < 2:
                col = draw(k)
                if not row[col]:
                    row[col] = 1
                    degree += 1

        rows = np.arange(checks)
        matrix[rows, k + rows] = 1
        matrix[rows[1:], k + rows[:-1]] = 1
        return matrix, draw

    def staircase(self):
        matrix, _ = self.staircase_with_rng()
        return matrix

    def triangle(self):
        matrix, draw = self.staircase_with_rng()
        k = self.k
        for row in range(2, matrix.shape[0]):
            col = row - 1
            added = 0
            # The upper bound shrinks after each draw (RFC 5170, section 7.2).
            while added < col:
                col = draw(col)
                matrix[row, k + col] = 1
                added += 1
        return matrix


def staircase_with_rng(k, n, n1, seed):
    return Rfc5170Generator(k, n, n1, seed).staircase_with_rng()


def generate_ldpc_staircase(k=5, n=10, n1=3, seed=1):
    return Rfc5170Generator(k, n, n1, seed).staircase()


def generate_ldpc_triangle(k=5, n=10, n1=3, seed=1):
    return Rfc5170Generator(k, n, n1, seed).triangle()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    generators = {"staircase": generate_ldpc_staircase, "triangle": generate_ldpc_triangle}
    parser.add_argument("scheme", choices=generators)
    parser.add_argument("--k", type=int, default=5, help="Number of source symbols")
    parser.add_argument("--n", type=int, default=10, help="Total number of symbols")
    parser.add_argument("--n1", type=int, default=3, help="Initial source column weight")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Destination text matrix")
    args = parser.parse_args()
    try:
        matrix = generators[args.scheme](args.k, args.n, args.n1, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    rows, cols = matrix.shape
    filename = f"{args.scheme}_{rows}x{cols}_n1_{args.n1}_seed_{args.seed}.txt"
    output = args.output or Path(__file__).resolve().parents[1] / "data" / "protograph" / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output, matrix, fmt="%d")
    print(output)


if __name__ == "__main__":
    main()
