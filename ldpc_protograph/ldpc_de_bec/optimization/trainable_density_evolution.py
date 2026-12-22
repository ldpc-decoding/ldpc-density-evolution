"""Вычисляет вероятность стирания каждого типа бита после заданного числа итераций.

Вес в матрице задаёт вероятность присутствия ребра. На малых матрицах PyTorch
обрабатывает соседей одной маской, на больших использует двумерные проходы
слева и справа. Оба способа сохраняют градиент, в том числе при весах 0 и 1.
"""

from operator import index

import torch


class TrainableDensityEvolution:
    def __init__(self, epsilon, iterations):
        self.iterations = index(iterations)
        if not 0 <= epsilon <= 1 or self.iterations < 0:
            raise ValueError("Expected epsilon in [0, 1] and nonnegative iterations")
        self.epsilon = epsilon

    @staticmethod
    def _prefix_known_and_erased(incoming):
        # Суммируем вероятности несовместных событий «первое стирание в позиции j».
        first = incoming[:, :1]
        known = torch.cat((torch.ones_like(first), (1 - incoming[:, :-1]).cumprod(1)), dim=1)
        erased = torch.cat((torch.zeros_like(first), (incoming * known)[:, :-1].cumsum(1)), dim=1)
        return known, erased

    def symbol_erasure(self, protograph):
        if protograph.ndim != 2 or protograph.numel() == 0:
            raise ValueError("Expected a nonempty two-dimensional protograph")
        if not protograph.is_floating_point():
            raise TypeError("Expected floating-point edge probabilities")

        channel = protograph.new_full((protograph.shape[1],), self.epsilon)
        if self.iterations == 0:
            return channel + 0.0 * protograph.sum(dim=0)
        rows, cols = protograph.shape
        # Ограничиваем размер развёрнутых сообщений. Для малых матриц у масок
        # меньше отдельных операций PyTorch, а для больших важнее расход памяти.
        if rows * cols * (rows + cols) <= 16_384:
            return self._masked(protograph, channel)
        return self._prefix_suffix(protograph, channel)

    def _masked(self, protograph, channel):
        rows, cols = protograph.shape
        other_bits = ~torch.eye(cols, dtype=torch.bool, device=protograph.device)
        other_checks = ~torch.eye(rows, dtype=torch.bool, device=protograph.device)
        outgoing = channel.expand_as(protograph)
        for step in range(self.iterations):
            incoming = (protograph * outgoing).unsqueeze(1) * other_bits
            known = torch.cat((torch.ones_like(incoming[..., :1]), 1 - incoming[..., :-1]), -1)
            check = (incoming * known.cumprod(-1)).sum(-1)
            factors = (1 - protograph) + protograph * check
            if step + 1 == self.iterations:
                return channel * factors.prod(0)
            outgoing = channel * torch.where(other_checks.unsqueeze(-1), factors, 1.0).prod(1)

    def _prefix_suffix(self, protograph, channel):
        outgoing = channel.expand_as(protograph)
        unit_row = torch.ones_like(protograph[:1])
        for step in range(self.iterations):
            incoming = protograph * outgoing
            left_known, left_erased = self._prefix_known_and_erased(incoming)
            _, right_erased = self._prefix_known_and_erased(incoming.flip((1,)))
            check = left_erased + left_known * right_erased.flip((1,))
            factors = (1 - protograph) + protograph * check
            if step + 1 == self.iterations:
                return channel * factors.prod(dim=0)
            above = torch.cat((unit_row, factors[:-1].cumprod(0)))
            below = torch.cat((unit_row, factors[1:].flip((0,)).cumprod(0))).flip((0,))
            outgoing = channel * above * below


def symbol_erasure(protograph: torch.Tensor, epsilon: float, iterations: int) -> torch.Tensor:
    return TrainableDensityEvolution(epsilon, iterations).symbol_erasure(protograph)
