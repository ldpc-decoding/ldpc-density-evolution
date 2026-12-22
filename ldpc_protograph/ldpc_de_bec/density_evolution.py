"""Эволюция плотности для синхронного LDPC-декодера в канале со стираниями.

Входящие сообщения независимы на дереве вычислений. Проверка отвечает стиранием,
если неизвестен хотя бы один другой бит. Бит остаётся стёртым, если он стёрт
в канале и ни одна соседняя проверка не восстановила его.
"""

import numpy as np


class DensityEvolution:

    def __init__(self, epsilon, protograph, iterations=50):
        matrix = np.asarray(protograph)
        if matrix.ndim != 2 or matrix.size == 0:
            raise ValueError("Протограф должен быть непустой двумерной матрицей")
        if matrix.dtype.kind not in "biuf":
            raise ValueError("Элементы матрицы должны быть вещественными числами из [0, 1]")
        if not np.all(np.isfinite(matrix)) or np.any((matrix < 0) | (matrix > 1)):
            raise ValueError("Элементы матрицы должны быть конечными числами из [0, 1]")
        if not np.any(matrix > 0):
            raise ValueError("Матрица должна содержать хотя бы одну ненулевую связь")

        channel = np.asarray(epsilon)
        if channel.ndim != 0 or channel.dtype.kind not in "biuf":
            raise ValueError("epsilon должна быть вещественным числом из [0, 1]")
        if not np.isfinite(channel) or not 0 <= channel <= 1:
            raise ValueError("epsilon должна находиться в диапазоне [0, 1]")
        if (
            isinstance(iterations, (bool, np.bool_))
            or not isinstance(iterations, (int, np.integer))
            or iterations < 0
        ):
            raise ValueError("iterations должно быть неотрицательным целым числом")

        self.epsilon = float(channel)
        self.protograph = matrix.astype(float)
        self.iterations = int(iterations)

    def de(self, *, return_logs=False, return_edge_messages=False):
        """Вернуть оценки битов на рёбрах и сообщения последней итерации."""
        column_logs, checks, outgoing = self._log_de(np.array([self.epsilon]))
        posterior = np.where(self.protograph > 0, column_logs[0], -np.inf)
        results = [posterior, None if checks is None else checks[0]]
        if return_edge_messages:
            results.append(outgoing[0])
        if return_logs:
            return tuple(results)
        with np.errstate(under="ignore"):
            return tuple(None if array is None else np.exp(array) for array in results)

    @classmethod
    def erasure_curve(cls, protograph, epsilons, iterations=50, *, lift=1):
        """Вернуть P(стирание бита) и приближение P(есть стирание в слове).

        В слове по lift копий каждого столбца. При вычислении второй кривой
        события остаточного стирания битов дополнительно считаются независимыми.
        """
        grid = np.asarray(epsilons, dtype=float)
        if grid.ndim != 1 or grid.size == 0 or not np.all((0 <= grid) & (grid <= 1)):
            raise ValueError("Ожидается непустая одномерная сетка ε в [0, 1]")
        if (isinstance(lift, (bool, np.bool_)) or not isinstance(lift, (int, np.integer))
                or lift < 1):
            raise ValueError("Коэффициент расширения должен быть положительным целым")
        model = cls(grid[0], protograph, iterations)
        bit = np.empty_like(grid)
        word = np.empty_like(grid)
        # Ограничиваем объём памяти на одну группу значений ε.
        batch = max(1, 1_000_000 // model.protograph.size)
        for start in range(0, len(grid), batch):
            part = slice(start, start + batch)
            logs, _, _ = model._log_de(grid[part])
            with np.errstate(under="ignore"):
                bit[part] = np.exp(logs).mean(axis=1)
                log_success = model._log1mexp(logs).sum(axis=1) * int(lift)
                word[part] = -np.expm1(log_success)
        return bit, word

    def _log_de(self, epsilons):
        # Оси сообщений: вероятность канала, проверка, бит.
        matrix = self.protograph
        edges = matrix > 0
        with np.errstate(divide="ignore"):
            channel = np.log(epsilons)[:, None, None]
            log_h = np.log(matrix)
            log_absent = np.log1p(-matrix)

        outgoing = np.where(edges, channel, -np.inf)
        checks = None
        # При t = 0 и для изолированных битов остаётся только канал.
        posterior = np.broadcast_to(channel[:, 0], (len(epsilons), matrix.shape[1]))
        incident = [np.flatnonzero(row) for row in edges]
        for _ in range(self.iterations):
            checks = np.full_like(outgoing, -np.inf)
            for i, columns in enumerate(incident):
                if len(columns) < 2:
                    continue  # Проверка степени 1 всегда восстанавливает бит.
                for j in columns:
                    others = columns[columns != j]
                    incoming = outgoing[:, i, others] + log_h[i, others]
                    known = self._log1mexp(incoming)
                    log_product = known.sum(axis=1)
                    message = self._log1mexp(log_product)
                    # Для очень малых вероятностей считаем сумму непересекающихся
                    # событий «первое стирание у соседа k» в логарифмах.
                    small = log_product > -np.log(2.0)
                    if small.any():
                        first = incoming[small]
                        first[:, 1:] += np.cumsum(known[small, :-1], axis=1)
                        message[small] = np.logaddexp.reduce(first, axis=1)
                    checks[:, i, j] = np.minimum(message, 0.0)

            # Отсутствующее ребро даёт множитель 1. В оценку бита входят все проверки.
            with np.errstate(under="ignore"):
                factors = np.minimum(np.logaddexp(log_absent, log_h + checks), 0.0)
            posterior = channel[:, 0] + factors.sum(axis=1)

            # В ответе проверке исключаем её вклад. Суммы с двух сторон
            # сохраняют точность при нулевых множителях и исключают -inf - (-inf).
            above = np.zeros_like(factors)
            below = np.zeros_like(factors)
            above[:, 1:] = np.cumsum(factors[:, :-1], axis=1)
            below[:, :-1] = np.cumsum(factors[:, :0:-1], axis=1)[:, ::-1]
            outgoing = np.where(edges, channel + above + below, -np.inf)
        return posterior, checks, outgoing

    @staticmethod
    def _log1mexp(x):
        x = np.asarray(x, dtype=float)
        result = np.empty_like(x)
        small = x < -np.log(2.0)
        with np.errstate(divide="ignore", under="ignore"):
            result[small] = np.log1p(-np.exp(x[small]))
            result[~small] = np.log(-np.expm1(x[~small]))
        return result


def binary_log_ber(matrix, epsilon, iterations):
    """Count each symbol once, including isolated variables."""
    if not matrix.any():
        return np.log(epsilon) - np.log(2)
    logs, _ = DensityEvolution(epsilon, matrix, iterations).de(return_logs=True)
    column_logs = logs.max(axis=0)
    column_logs[~matrix.any(axis=0)] = np.log(epsilon)
    return float(np.logaddexp.reduce(column_logs) - np.log(2 * matrix.shape[1]))
