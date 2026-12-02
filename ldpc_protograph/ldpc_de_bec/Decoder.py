"""Декодирование двоичных кодов в канале со стираниями (BEC)."""

import numpy as np


ERASURE = -1


class Decoder:
    """Декодер с обменом сообщениями по рёбрам графа Таннера.

    H — бинарная проверочная матрица. Строка задаёт проверку чётности,
    столбец соответствует биту. Единица в H задаёт ребро.

    Например, Decoder([[1, 1, 1]]).decode([1, 0, ERASURE]) вернёт [1, 0, 1].
    """

    def __init__(self, H):
        matrix = np.asarray(H)
        if matrix.ndim != 2 or matrix.size == 0:
            raise ValueError("H должна быть непустой двумерной матрицей")
        if matrix.dtype.kind not in "biuf" or np.any((matrix != 0) & (matrix != 1)):
            raise ValueError("H должна содержать только числа 0 и 1")

        self._num_checks, self._num_bits = matrix.shape
        # Пара индексов для каждого ребра. Сообщения хранятся в том же порядке.
        self._edge_checks, self._edge_bits = matrix.nonzero()

    def decode(self, received, max_iterations: int = 50) -> np.ndarray:
        """Вернуть копию слова с восстановленными битами.

        received содержит 0, 1 и ERASURE (-1). Известные биты фиксированы,
        а оставшиеся стирания возвращаются как ERASURE. При нуле итераций
        стирания остаются на своих местах.

        Если обнаружено противоречие с проверками, возбуждается ValueError.
        """
        channel = np.asarray(received)
        if channel.shape != (self._num_bits,):
            raise ValueError("received должен содержать один элемент на столбец H")
        if channel.dtype.kind not in "biuf" or not np.isin(channel, [ERASURE, 0, 1]).all():
            raise ValueError("received должен содержать только 0, 1 и -1 (стирание)")
        if (
            isinstance(max_iterations, (bool, np.bool_))
            or not isinstance(max_iterations, (int, np.integer))
            or max_iterations < 0
        ):
            raise ValueError("max_iterations должно быть неотрицательным целым числом")

        channel = channel.astype(np.int8)
        decoded = channel.copy()
        bit_to_check = channel[self._edge_bits]

        for _ in range(max_iterations):
            check_to_bit = self._check_messages(bit_to_check)
            decoded, known_count = self._bit_decisions(channel, check_to_bit)
            if np.all(decoded != ERASURE):
                break

            # Для сообщения к проверке исключаем её собственное сообщение.
            other_known = known_count[self._edge_bits] - (check_to_bit != ERASURE)
            next_bit_to_check = np.where(other_known > 0, decoded[self._edge_bits], ERASURE)
            if np.array_equal(next_bit_to_check, bit_to_check):
                break
            bit_to_check = next_bit_to_check

        missing, parity = self._check_inputs(decoded[self._edge_bits])
        if np.any((missing == 0) & (parity != 0)):
            raise ValueError("Известные биты нарушают одну из проверок чётности")
        return decoded

    def _check_inputs(self, messages):
        # bincount считает стирания и единицы отдельно для каждой проверки.
        missing = np.bincount(self._edge_checks[messages == ERASURE], minlength=self._num_checks)
        ones = np.bincount(self._edge_checks[messages == 1], minlength=self._num_checks)
        return missing, ones % 2

    def _check_messages(self, bit_to_check):
        """Послать XOR остальных битов или стирание, если среди них есть неизвестный."""
        missing, parity = self._check_inputs(bit_to_check)
        # Исключаем вклад бита, которому отправляем сообщение.
        other_missing = missing[self._edge_checks] - (bit_to_check == ERASURE)
        other_parity = parity[self._edge_checks] ^ (bit_to_check == 1)
        return np.where(other_missing == 0, other_parity, ERASURE)

    def _bit_decisions(self, channel, check_to_bit):
        """Объединить исходный бит канала и все сообщения проверок."""
        zeros = np.bincount(self._edge_bits[check_to_bit == 0], minlength=self._num_bits)
        ones = np.bincount(self._edge_bits[check_to_bit == 1], minlength=self._num_bits)
        zeros += channel == 0
        ones += channel == 1
        if np.any((zeros > 0) & (ones > 0)):
            raise ValueError("Получены противоречивые значения одного бита")

        decoded = np.full(self._num_bits, ERASURE, dtype=np.int8)
        decoded[zeros > 0] = 0
        decoded[ones > 0] = 1
        return decoded, zeros + ones
