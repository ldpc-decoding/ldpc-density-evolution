"""Local Adam optimization of edge weights or their logits."""

from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass
class Candidate:
    binary: np.ndarray
    weights: np.ndarray
    binary_ber: float
    relaxed_ber: float
    adam_step: int


@dataclass
class LocalResult:
    best: Candidate
    initial_ber: float
    initial_binary_ber: float
    de_evaluations: int


def _round_weights(weights):
    return (weights >= 0.5).to(weights.dtype)


def _initial_logits(weights):
    # Exact endpoints have infinite logits. Preserve them in the epoch-zero candidate.
    interior = torch.where(weights == 0, 0.001, torch.where(weights == 1, 0.999, weights))
    return interior.logit()


def minimize(weights, *, decoder, tau, iterations, adam_steps, learning_rate, use_logits=False):
    """Return the weights from the best rounded epoch, including epoch zero."""
    weights = torch.as_tensor(weights, dtype=torch.float64, device="cpu")
    weights = weights.detach().clone().requires_grad_(not use_logits)
    model = decoder(weights, tau, iterations)

    relaxed_ber = model.de()[-1]
    initial_ber = relaxed_ber.item()
    binary = _round_weights(weights)
    initial_binary_ber = decoder(binary, tau, iterations).de()[-1].item()
    binary_ber = initial_binary_ber
    best = Candidate(binary.numpy(), weights.detach().numpy().copy(), binary_ber, initial_ber, 0)
    de_evaluations = 2
    if adam_steps == 0 or min(binary_ber, initial_ber) == 0:
        return LocalResult(best, initial_ber, initial_binary_ber, de_evaluations)

    parameter = weights
    if use_logits:
        parameter = _initial_logits(weights).requires_grad_()
        model.weights = parameter.sigmoid()
        relaxed_ber = model.de()[-1]
        de_evaluations += 1
    optimizer = torch.optim.Adam([parameter], lr=learning_rate)

    for step in range(1, adam_steps + 1):
        if best.binary_ber == 0 or relaxed_ber.item() == 0:
            break
        optimizer.zero_grad()
        relaxed_ber.log().backward()
        if not torch.isfinite(parameter.grad).all():
            raise FloatingPointError("Adam received a nonfinite log(BER) gradient")
        optimizer.step()
        if use_logits:
            weights = parameter.sigmoid()
            model.weights = weights
        else:
            with torch.no_grad():
                weights.clamp_(0, 1)

        relaxed_ber = model.de()[-1]
        de_evaluations += 1
        score = relaxed_ber.item()
        if not math.isfinite(score):
            raise FloatingPointError("DE produced a nonfinite BER")

        rounded = _round_weights(weights)
        if not torch.equal(rounded, binary):
            binary = rounded
            binary_ber = decoder(binary, tau, iterations).de()[-1].item()
            de_evaluations += 1
        if binary_ber <= best.binary_ber:
            best = Candidate(binary.numpy(), weights.detach().numpy().copy(), binary_ber, score, step)

    return LocalResult(best, initial_ber, initial_binary_ber, de_evaluations)
