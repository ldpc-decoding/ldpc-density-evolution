"""Последовательный декодер A для BEC с одной проверкой чётности на строку (τ = 1).

В принятом слове 0 и 1 известны, а -1 обозначает стирание. На каждом шаге
берём первую строку H с ровно одним стиранием. XOR известных битов строки
даёт значение пропущенного бита. Сразу записываем его в общую копию слова
и обновляем только проверки, в которые входит этот бит.

Один шаг восстанавливает один бит. По умолчанию декодируем, пока есть
подходящие строки. При остановке все оставшиеся стирания сохраняются.

>>> decoder = Decoder_A([[1, 1, 1, 0], [0, 0, 1, 1]])
>>> decoder.decode([1, 0, -1, -1], max_iterations=1).tolist()
[1, 0, 1, -1]
>>> decoder.decode([1, 0, -1, -1]).tolist()
[1, 0, 1, 1]
"""

from heapq import heappop, heappush
from typing import NamedTuple

import numpy as np


ERASURE = -1


class DecodeResult(NamedTuple):
    word: np.ndarray
    success: bool
    iterations: int


class Decoder_A:
    """Хранит для каждого бита номера проверок, в которые он входит."""

    def __init__(self, H):
        matrix = np.asarray(H)
        if matrix.ndim != 2 or matrix.size == 0:
            raise ValueError("H должна быть непустой двумерной матрицей")
        if matrix.dtype.kind not in "biuf" or np.any((matrix != 0) & (matrix != 1)):
            raise ValueError("H должна содержать только числа 0 и 1")

        self._num_checks, self._num_bits = matrix.shape
        self._checks_by_bit = [np.flatnonzero(column).tolist() for column in matrix.T]

    def decode(self, received, max_iterations: int | None = None) -> np.ndarray:
        """Вернуть декодированное слово в новом массиве int8."""
        return self.decode_with_status(received, max_iterations).word

    def decode_with_status(self, received, max_iterations: int | None = None) -> DecodeResult:
        """Вернуть слово, признак полного восстановления и число исправлений."""
        if max_iterations is None:
            max_iterations = self._num_bits
        elif (
            isinstance(max_iterations, (bool, np.bool_))
            or not isinstance(max_iterations, (int, np.integer))
            or max_iterations < 0
        ):
            raise ValueError("max_iterations должно быть неотрицательным целым числом")

        word = self._channel_values(received)
        missing, index_xor, parity = self._initial_checks(word)
        # Номера уже упорядочены, поэтому список сразу образует мин-кучу.
        ready = [row for row, count in enumerate(missing) if count == 1]
        iterations = 0
        while ready and iterations < max_iterations:
            row = heappop(ready)
            if missing[row] == 0:
                continue  # Другая строка уже восстановила этот бит.

            bit = index_xor[row]
            value = parity[row]
            word[bit] = value
            iterations += 1

            for check in self._checks_by_bit[bit]:
                missing[check] -= 1
                index_xor[check] ^= bit
                parity[check] ^= value
                if missing[check] == 1:
                    heappush(ready, check)

        if any(count == 0 and xor for count, xor in zip(missing, parity)):
            raise ValueError("Известные биты нарушают одну из проверок чётности")
        return DecodeResult(np.asarray(word, dtype=np.int8), ERASURE not in word, iterations)

    def _channel_values(self, received):
        word = np.asarray(received)
        if word.shape != (self._num_bits,):
            raise ValueError("received должен содержать один элемент на столбец H")
        if word.dtype.kind not in "biuf" or not np.all((word == ERASURE) | (word == 0) | (word == 1)):
            raise ValueError("received должен содержать только 0, 1 и -1 (стирание)")
        return word.astype(np.int8, copy=False).tolist()

    def _initial_checks(self, word):
        """XOR индексов стираний даёт номер оставшегося бита, когда он один."""
        missing = [0] * self._num_checks
        index_xor = [0] * self._num_checks
        parity = [0] * self._num_checks
        for bit, value in enumerate(word):
            if value == ERASURE:
                for row in self._checks_by_bit[bit]:
                    missing[row] += 1
                    index_xor[row] ^= bit
            elif value == 1:
                for row in self._checks_by_bit[bit]:
                    parity[row] ^= 1
        return missing, index_xor, parity
