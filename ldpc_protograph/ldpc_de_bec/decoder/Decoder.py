"""LDPC-декодер для двоичного канала со стираниями (BEC).

H — бинарная проверочная матрица. Каждая строка задаёт уравнение:
XOR битов в столбцах с единицами должен равняться нулю. Канал передаёт
значения 0 и 1 без ошибок, а стёртый бит обозначается числом -1.

Декодер обменивается сообщениями по рёбрам графа Таннера (единицам H).
Сначала каждый бит сообщает соседним проверкам своё значение из канала.
Далее все проверки и все биты обновляются по очереди двумя группами:

1. Проверка → бит. Если значения всех остальных битов строки известны,
   проверка отправляет их XOR. Если хотя бы одно неизвестно, отправляет -1.
2. Бит → проверка. Бит объединяет значение канала и ответы проверок.
   Любое известное значение определяет оценку бита. При отправке сообщения
   обратно конкретной проверке её собственный ответ исключается.

Пример: строки H задают равенства x0 = x1 и x1 = x2. Сначала значение x0
доходит до x1, а на следующей итерации — до x2.

>>> decoder = Decoder([[1, 1, 0], [0, 1, 1]])
>>> decoder.decode([1, -1, -1], max_iterations=1).tolist()
[1, 1, -1]
>>> decoder.decode([1, -1, -1]).tolist()
[1, 1, 1]

Декодирование заканчивается, когда все биты известны, сообщения перестали
меняться или исчерпан лимит итераций. В результате могут остаться стирания.
"""

import numpy as np


ERASURE = -1


class Decoder:
    """Хранит рёбра матрицы H и использует их при каждом вызове decode."""

    def __init__(self, H):
        matrix = np.asarray(H)
        if matrix.ndim != 2 or matrix.size == 0:
            raise ValueError("H должна быть непустой двумерной матрицей")
        if matrix.dtype.kind not in "biuf" or np.any((matrix != 0) & (matrix != 1)):
            raise ValueError("H должна содержать только числа 0 и 1")

        self._num_checks, self._num_bits = matrix.shape
        self._edge_checks, self._edge_bits = matrix.nonzero()

    def decode(self, received, max_iterations: int = 50) -> np.ndarray:
        """Вернуть новый массив int8. Нулевой лимит оставляет стирания на месте.

        Некорректные входные данные, несовместимые оценки бита или нарушение
        чётности полностью известной строки приводят к ValueError.
        """
        channel = self._channel_values(received)
        if (
            isinstance(max_iterations, (bool, np.bool_))
            or not isinstance(max_iterations, (int, np.integer))
            or max_iterations < 0
        ):
            raise ValueError("max_iterations должно быть неотрицательным целым числом")

        decoded = channel
        bit_to_check = channel[self._edge_bits]
        for _ in range(max_iterations):
            check_to_bit = self._check_messages(bit_to_check)
            decoded, known_count = self._bit_decisions(channel, check_to_bit)
            if np.all(decoded != ERASURE):
                break

            # Для каждого ребра вычитаем ответ проверки, которой пишем.
            other_known = known_count[self._edge_bits] - (check_to_bit != ERASURE)
            outgoing = np.where(other_known > 0, decoded[self._edge_bits], ERASURE)
            if np.array_equal(outgoing, bit_to_check):
                break
            bit_to_check = outgoing

        missing, parity = self._check_totals(decoded[self._edge_bits])
        if np.any((missing == 0) & (parity != 0)):
            raise ValueError("Известные биты нарушают одну из проверок чётности")
        return decoded

    def _channel_values(self, received):
        word = np.asarray(received)
        if word.shape != (self._num_bits,):
            raise ValueError("received должен содержать один элемент на столбец H")
        if word.dtype.kind not in "biuf" or not np.all((word == ERASURE) | (word == 0) | (word == 1)):
            raise ValueError("received должен содержать только 0, 1 и -1 (стирание)")
        return word.astype(np.int8)

    def _check_totals(self, values):
        """Посчитать для каждой строки число стираний и XOR известных значений."""
        missing = np.bincount(self._edge_checks[values == ERASURE], minlength=self._num_checks)
        ones = np.bincount(self._edge_checks[values == 1], minlength=self._num_checks)
        return missing, ones % 2

    def _check_messages(self, bit_to_check):
        missing, parity = self._check_totals(bit_to_check)
        # Повторный XOR с известной единицей удаляет её вклад в сумму строки.
        other_missing = missing[self._edge_checks] - (bit_to_check == ERASURE)
        other_parity = parity[self._edge_checks] ^ (bit_to_check == 1)
        return np.where(other_missing == 0, other_parity, ERASURE)

    def _bit_decisions(self, channel, check_to_bit):
        """Для каждого бита вернуть оценку и число известных источников, включая канал."""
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
