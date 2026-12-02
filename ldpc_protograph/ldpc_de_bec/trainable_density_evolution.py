"""Differentiable density evolution for a relaxed BEC protograph."""

import torch


def symbol_erasure(
    protograph: torch.Tensor, epsilon: float, iterations: int
) -> torch.Tensor:
    """Return one posterior erasure probability per variable-node type.

    The floating-point matrix contains edge retention probabilities in [0, 1].
    Messages are conditional on the target edge being present, so every slot
    participates in differentiation, including slots with zero weight.
    Float64 preserves small probabilities near the decoding transition.
    """
    if protograph.ndim != 2 or protograph.numel() == 0:
        raise ValueError("Expected a nonempty two-dimensional protograph")
    if not protograph.is_floating_point():
        raise TypeError("Expected floating-point edge probabilities")
    if not 0 <= epsilon <= 1 or iterations < 0:
        raise ValueError("Expected epsilon in [0, 1] and nonnegative iterations")

    checks, variables = protograph.shape
    channel = protograph.new_full((variables,), epsilon)
    if iterations == 0:
        return channel + 0.0 * protograph.sum(dim=0)

    other_variables = ~torch.eye(variables, dtype=torch.bool, device=protograph.device)
    other_checks = ~torch.eye(checks, dtype=torch.bool, device=protograph.device)
    variable_to_check = channel.expand_as(protograph)

    for iteration in range(iterations):
        # Shape is (check, target variable, incoming variable).
        incoming = (protograph * variable_to_check).unsqueeze(1) * other_variables
        # Sum the disjoint events where each incoming edge is the first erased
        # one. This avoids subtracting nearly equal numbers for small erasures.
        earlier_known = torch.cat(
            (torch.ones_like(incoming[..., :1]), 1.0 - incoming[..., :-1]), dim=-1
        ).cumprod(dim=-1)
        check_to_variable = (incoming * earlier_known).sum(dim=-1)

        # An absent check edge cannot recover the bit and contributes a factor of 1.
        factors = (1.0 - protograph) + protograph * check_to_variable
        if iteration == iterations - 1:
            break

        # Shape is (target check, incoming check, variable).
        extrinsic = torch.where(other_checks.unsqueeze(-1), factors.unsqueeze(0), 1.0)
        variable_to_check = channel * extrinsic.prod(dim=1)

    return channel * factors.prod(dim=0)
