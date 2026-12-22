"""Строит бинарную матрицу методом PEG (Progressive Edge Growth).

Каждый новый бит соединяется с наименее загруженной проверкой. Для следующих
рёбер поиск в ширину выбирает самую удалённую проверку, отдавая приоритет
недостижимым. При равной степени выбирается строка с меньшим индексом.
"""

import argparse
from collections import deque
from operator import index
from pathlib import Path

import numpy as np


class PegGenerator:
    def __init__(self, rows=5, cols=10, degree=3):
        self.rows, self.cols, self.degree = map(index, (rows, cols, degree))
        if self.cols < 1 or not 1 <= self.degree <= self.rows:
            raise ValueError("Ожидаются cols >= 1 и 1 <= degree <= rows")

    def build(self):
        bits = [[] for _ in range(self.cols)]
        checks = [[] for _ in range(self.rows)]
        matrix = np.zeros((self.rows, self.cols), dtype=np.int8)
        for bit, neighbors in enumerate(bits):
            for _ in range(self.degree):
                if neighbors:
                    row = self._farthest(bit, bits, checks)
                else:
                    row = min(range(self.rows), key=lambda r: len(checks[r]))
                neighbors.append(row)
                checks[row].append(bit)
                matrix[row, bit] = 1
        return matrix

    @staticmethod
    def _farthest(start, bits, checks):
        distance = [float("inf")] * len(checks)
        seen = {start}
        queue = deque([(start, 0)])
        while queue:
            bit, depth = queue.popleft()
            for row in bits[bit]:
                if distance[row] <= depth:
                    continue
                distance[row] = depth
                for other in checks[row]:
                    if other not in seen:
                        seen.add(other)
                        queue.append((other, depth + 1))
        return min(range(len(checks)), key=lambda r: (-distance[r], len(checks[r]), r))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--degree", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    matrix = PegGenerator(args.rows, args.cols, args.degree).build()
    directory = Path(__file__).resolve().parents[1] / "data" / "protograph"
    output = args.output or directory / f"peg_{args.rows}x{args.cols}_l{args.degree}.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output, matrix, fmt="%d")
    print(output)


if __name__ == "__main__":
    main()
