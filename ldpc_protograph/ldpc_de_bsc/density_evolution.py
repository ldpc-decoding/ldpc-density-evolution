"""Эволюция плотности для декодеров Gallager A и B в ДСК."""

from numbers import Real

import numpy as np
import torch
from torch.nn.functional import pad


def _count_distribution(votes, nonvotes):
    """Распределение числа голосов независимо для каждой пары адресат–бит."""
    distribution = torch.ones_like(votes[:, 0, :]).unsqueeze(-1)
    for vote, nonvote in zip(votes.unbind(dim=1), nonvotes.unbind(dim=1)):
        # Новый голос либо оставляет счётчик прежним, либо сдвигает его на один.
        distribution = pad(distribution * nonvote.unsqueeze(-1), (0, 1)) + pad(
            distribution * vote.unsqueeze(-1), (1, 0)
        )
    return distribution


def _xor_probability(left, right):
    return left * (1 - right) + (1 - left) * right


def _check_errors(incoming):
    """Вероятность нечётного числа ошибок среди сообщений без адресата."""
    def prefix(errors):
        states = [torch.zeros_like(errors[:, 0])]
        for error in errors[:, :-1].unbind(dim=1):
            states.append(_xor_probability(states[-1], error))
        return torch.stack(states, dim=1)

    # Вероятности чётности слева и справа от адресата. Рекурсия сохраняет
    # малые ошибки, которые потерялись бы при вычитании произведения из единицы.
    left = prefix(incoming)
    right = prefix(incoming.flip((1,))).flip((1,))
    return _xor_probability(left, right)


class GallagerB:
    """Gallager B с выбором порога переключения на каждом шаге DE."""

    def __init__(self, protograph, tau, iterations=50):
        if isinstance(protograph, torch.Tensor):
            weights = protograph
        else:
            matrix = np.asarray(protograph)
            if matrix.dtype.kind not in "biuf":
                raise ValueError("Веса рёбер должны быть вещественными числами из [0, 1]")
            weights = torch.from_numpy(matrix.astype(np.float64, order="C"))
        if weights.ndim != 2 or weights.numel() == 0:
            raise ValueError("Протограф должен быть непустой двумерной матрицей")
        if weights.is_complex() or not ((weights >= 0) & (weights <= 1)).all():
            raise ValueError("Веса рёбер должны быть вещественными числами из [0, 1]")
        if not isinstance(tau, Real) or not 0 <= tau <= 0.5:
            raise ValueError("Вероятность ошибки канала tau должна быть в [0, 0.5]")
        if (
            isinstance(iterations, bool)
            or not isinstance(iterations, (int, np.integer))
            or iterations < 0
        ):
            raise ValueError("iterations должно быть неотрицательным целым числом")

        if not weights.is_floating_point():
            weights = weights.to(torch.get_default_dtype())
        self.weights = weights
        self.tau = float(tau)
        self.iterations = int(iterations)

    def de(self):
        """Вернуть тензор BER от нулевой до последней итерации включительно."""
        weights = self.weights
        targets = torch.arange(weights.shape[0] + 1, device=weights.device)
        # По одной маске на проверку-адресата. Последняя оставляет все проверки
        # для решения по биту. Нулевые веса по-прежнему входят в вычислительный граф.
        include = targets[:, None] != targets[:-1]
        incoming_weights = weights.unsqueeze(0) * include.unsqueeze(-1)
        variable_errors = torch.full_like(weights, self.tau)
        ber = [weights.new_tensor(self.tau)]

        for _ in range(self.iterations):
            check_errors = _check_errors(weights * variable_errors)
            errors = self._variable_error(incoming_weights, check_errors)
            variable_errors = errors[:-1]
            ber.append(errors[-1].mean())

        return torch.stack(ber)

    def _variable_error(self, weights, check_errors):
        # При ошибке канала с принятым битом не согласны верные сообщения,
        # при верном приёме — ошибочные. Отсутствующее ребро не голосует.
        absent = 1 - weights
        correct = weights * (1 - check_errors)
        wrong = weights * check_errors
        # Считаем вероятность отсутствия голоса напрямую, сохраняя малые ошибки.
        wrong_bit_counts = _count_distribution(correct, absent + wrong)
        right_bit_counts = _count_distribution(wrong, absent + correct)

        # Для порога b берём P(K < b) при ошибке канала и P(K >= b) при верном приёме.
        retain_error = wrong_bit_counts[..., :-1].cumsum(dim=-1)
        introduce_error = right_bit_counts[..., 1:].flip((-1,)).cumsum(dim=-1).flip((-1,))
        errors = self.tau * retain_error + (1 - self.tau) * introduce_error

        # При пустом наборе оставляем порог 1: голосов нет и ошибка остаётся tau.
        max_threshold = weights.count_nonzero(dim=1).clamp_min(1)
        thresholds = torch.arange(1, weights.shape[1] + 1, device=weights.device)
        return errors.masked_fill(thresholds > max_threshold.unsqueeze(-1), torch.inf).amin(dim=-1)


class GallagerA(GallagerB):
    """Gallager A с правилом единогласия фактически присутствующих проверок."""

    def _variable_error(self, weights, check_errors):
        all_absent = torch.ones_like(weights[:, 0, :])
        any_wrong = torch.zeros_like(all_absent)
        unanimous_wrong = torch.zeros_like(all_absent)
        absent_edges = 1 - weights
        wrong_messages = weights * check_errors
        for absent, wrong in zip(absent_edges.unbind(dim=1), wrong_messages.unbind(dim=1)):
            # Единогласие требует хотя бы одного сообщения: первое может прийти
            # после отсутствия всех предыдущих рёбер.
            unanimous_wrong = unanimous_wrong * (absent + wrong) + all_absent * wrong
            any_wrong = any_wrong + (1 - any_wrong) * wrong
            all_absent = all_absent * absent

        # Ошибка канала остаётся при пустом наборе проверок или хотя бы одном
        # ошибочном сообщении. Верный бит меняется только при единогласной ошибке.
        return self.tau * (all_absent + any_wrong) + (1 - self.tau) * unanimous_wrong
