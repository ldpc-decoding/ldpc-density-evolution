"""Shared helpers and local Adam optimization of edge weights or their logits."""

from dataclasses import dataclass
import math
from types import SimpleNamespace

import numpy as np
import torch

from .density_evolution import GallagerA, GallagerB


DECODERS = {"a": GallagerA, "b": GallagerB}
_LOG_BER_MIN = 1e-300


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


def _get_decoder(decoder):
    if decoder not in DECODERS:
        raise ValueError(f"Unknown decoder {decoder!r}; expected one of {tuple(DECODERS)}")
    return DECODERS[decoder]


def _round_weights(weights):
    return (weights >= 0.5).to(weights.dtype)


def _initial_logits(weights):
    # Exact endpoints have infinite logits. Preserve them in the epoch-zero candidate.
    interior = torch.where(weights == 0, 0.001, torch.where(weights == 1, 0.999, weights))
    return interior.logit()


def _resolve_lr_decay(learning_rate, lr_decay, lr_target_epoch, target_lr):
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if lr_target_epoch is not None:
        if type(lr_target_epoch) is not int or lr_target_epoch < 2:
            raise ValueError("lr_target_epoch must be an integer greater than 1")
        if target_lr is None or not math.isfinite(target_lr) or not 0 < target_lr <= learning_rate:
            raise ValueError("target_lr must be finite, positive and at most learning_rate")
        lr_decay = math.exp(
            (math.log(target_lr) - math.log(learning_rate)) / (lr_target_epoch - 1)
        )
    if not math.isfinite(lr_decay) or not 0 < lr_decay <= 1:
        raise ValueError("lr_decay must be finite and in (0, 1]")
    return lr_decay


def _step_lr_scheduler(optimizer, scheduler, step, lr_target_epoch, target_lr):
    if lr_target_epoch is None or step < lr_target_epoch:
        scheduler.step()
        if lr_target_epoch is not None and step + 1 == lr_target_epoch:
            optimizer.param_groups[0]["lr"] = target_lr


def _validate_continuation_params(tau_init, tau_step, tau_max, ber_threshold):
    if not math.isfinite(tau_init) or not 0 < tau_init <= 0.5:
        raise ValueError("tau_init must be finite and in (0, 0.5]")
    if not math.isfinite(tau_max) or not tau_init <= tau_max <= 0.5:
        raise ValueError("tau_max must be finite and in [tau_init, 0.5]")
    if not math.isfinite(tau_step) or tau_step <= 0:
        raise ValueError("tau_step must be positive and finite")
    if not math.isfinite(ber_threshold) or not 0 < ber_threshold < 1:
        raise ValueError("ber_threshold must be finite and in (0, 1)")


def _tau_ber_rank(passed: bool, eval_tau: float, ber: float) -> tuple[int, float, float]:
    """Order candidates: passing threshold beats failing, higher tau wins, lower BER breaks ties."""
    return (0 if passed else 1, -eval_tau, ber)


def _numpy_result(result):
    # Send matrices as NumPy arrays to avoid PyTorch shared memory across processes.
    return SimpleNamespace(**{
        name: value.cpu().numpy() if isinstance(value, torch.Tensor) else value
        for name, value in vars(result).items()
    })


def minimize(weights, *, decoder, tau, iterations, adam_steps, learning_rate, use_logits=False):
    """Return the weights from the epoch with the best relaxed BER, including epoch zero."""
    weights = torch.as_tensor(weights, dtype=torch.float64, device="cpu")
    weights = weights.detach().clone().requires_grad_(not use_logits)
    model = decoder(weights, tau, iterations)

    relaxed_ber = model.de()[-1]
    initial_ber = relaxed_ber.item()
    with torch.no_grad():
        binary = _round_weights(weights)
        if torch.equal(binary, weights):
            initial_binary_ber = initial_ber
            de_evaluations = 1
        else:
            initial_binary_ber = decoder(binary, tau, iterations).de()[-1].item()
            de_evaluations = 2
    binary_ber = initial_binary_ber
    best = Candidate(binary.numpy(), weights.detach().numpy().copy(), binary_ber, initial_ber, 0)
    if adam_steps == 0 or initial_ber <= _LOG_BER_MIN:
        return LocalResult(best, initial_ber, initial_binary_ber, de_evaluations)

    parameter = weights
    if use_logits:
        parameter = _initial_logits(weights).requires_grad_()
        model.weights = parameter.sigmoid()
        relaxed_ber = model.de()[-1]
        de_evaluations += 1
    optimizer = torch.optim.Adam([parameter], lr=learning_rate)

    for step in range(1, adam_steps + 1):
        if relaxed_ber.item() <= _LOG_BER_MIN:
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

        with torch.no_grad():
            rounded = _round_weights(weights)
            if torch.equal(rounded, weights):
                binary = rounded
                binary_ber = score
            elif not torch.equal(rounded, binary):
                binary = rounded
                binary_ber = decoder(binary, tau, iterations).de()[-1].item()
                de_evaluations += 1
        if (score, binary_ber) <= (best.relaxed_ber, best.binary_ber):
            best = Candidate(binary.numpy(), weights.detach().numpy().copy(), binary_ber, score, step)

    return LocalResult(best, initial_ber, initial_binary_ber, de_evaluations)
