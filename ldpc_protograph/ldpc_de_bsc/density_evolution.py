"""Эволюция плотности для декодеров Gallager A и B в ДСК."""

from numbers import Real

import numpy as np


def _count_distribution(probabilities):
    """Распределение числа независимых событий с заданными вероятностями."""
    distribution = np.array([1.0])
    for probability in probabilities:
        distribution = np.convolve(distribution, [1.0 - probability, probability])
    return distribution


class GallagerB:
    """Gallager B с выбором порога переключения на каждом шаге DE."""

    def __init__(self, protograph, tau, iterations=50):
        weights = np.asarray(protograph)
        if weights.ndim != 2 or weights.size == 0:
            raise ValueError("Протограф должен быть непустой двумерной матрицей")
        if weights.dtype.kind not in "biuf" or not np.all((weights >= 0) & (weights <= 1)):
            raise ValueError("Веса рёбер должны быть вещественными числами из [0, 1]")
        if not isinstance(tau, Real) or not 0 <= tau <= 0.5:
            raise ValueError("Вероятность ошибки канала tau должна быть в [0, 0.5]")
        if (
            isinstance(iterations, bool)
            or not isinstance(iterations, (int, np.integer))
            or iterations < 0
        ):
            raise ValueError("iterations должно быть неотрицательным целым числом")

        self.weights = weights.astype(float)
        self.tau = float(tau)
        self.iterations = int(iterations)

    def de(self):
        """Вернуть BER от нулевой до последней итерации включительно."""
        weights = self.weights
        variables_by_check = [np.flatnonzero(row) for row in weights]
        checks_by_variable = [np.flatnonzero(column) for column in weights.T]
        variable_errors = np.full(weights.shape, self.tau)
        check_errors = np.zeros_like(weights)
        bit_errors = np.empty(weights.shape[1])
        ber = np.empty(self.iterations + 1)
        ber[0] = self.tau

        for iteration in range(1, self.iterations + 1):
            # Проверка отправляет чётность остальных сообщений, исключая адресата.
            for check, variables in enumerate(variables_by_check):
                incoming = weights[check, variables] * variable_errors[check, variables]
                for variable in variables:
                    odd = 0.0
                    for error in incoming[variables != variable]:
                        odd = odd * (1.0 - error) + (1.0 - odd) * error
                    check_errors[check, variable] = odd

            for variable, checks in enumerate(checks_by_variable):
                incoming_weights = weights[checks, variable]
                incoming_errors = check_errors[checks, variable]
                # Для решения по биту учитываем все проверки, для сообщения исключаем адресата.
                bit_errors[variable] = self._variable_error(incoming_weights, incoming_errors)
                for check in checks:
                    others = checks != check
                    variable_errors[check, variable] = self._variable_error(
                        incoming_weights[others], incoming_errors[others]
                    )
            ber[iteration] = bit_errors.mean()

        return ber

    def _variable_error(self, weights, check_errors):
        if weights.size == 0:
            return self.tau

        # При ошибке канала с принятым битом не согласны верные сообщения,
        # при верном приёме — ошибочные. Отсутствующее ребро не голосует.
        wrong_bit_counts = _count_distribution(weights * (1.0 - check_errors))
        right_bit_counts = _count_distribution(weights * check_errors)

        # Для каждого порога b от 1 до числа соседей складываем P(K < b)
        # при ошибке канала и P(K >= b) при верном приёме с весами tau и 1 - tau.
        retain_error = np.cumsum(wrong_bit_counts[:-1])
        introduce_error = np.cumsum(right_bit_counts[:0:-1])[::-1]
        return np.min(self.tau * retain_error + (1.0 - self.tau) * introduce_error)


class GallagerA(GallagerB):
    """Gallager A с правилом единогласия фактически присутствующих проверок."""

    def _variable_error(self, weights, check_errors):
        all_absent = 1.0
        any_wrong = 0.0
        unanimous_wrong = 0.0
        for weight, check_error in zip(weights, check_errors):
            absent = 1.0 - weight
            wrong = weight * check_error
            # Единогласие требует хотя бы одного сообщения: первое может прийти
            # после отсутствия всех предыдущих рёбер.
            unanimous_wrong = unanimous_wrong * (absent + wrong) + all_absent * wrong
            any_wrong += (1.0 - any_wrong) * wrong
            all_absent *= absent

        # Ошибка канала остаётся при пустом наборе проверок или хотя бы одном
        # ошибочном сообщении. Верный бит меняется только при единогласной ошибке.
        return self.tau * (all_absent + any_wrong) + (1.0 - self.tau) * unanimous_wrong
