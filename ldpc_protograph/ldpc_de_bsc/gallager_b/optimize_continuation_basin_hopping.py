"""Search binary Gallager B BSC protographs with tau-continuation and basin-hopping."""

from .._continuation_basin_hopping import (
    DECODERS as DECODERS,
    ContinuationBasinHoppingResult as ContinuationBasinHoppingResult,
    ContinuationChainResult as ContinuationChainResult,
    _advance_tau as _advance_tau,
    _evaluate_candidate as _evaluate_candidate,
    _run_chain as _run_chain,
    optimize_continuation_basin_hopping as _optimize_continuation_basin_hopping,
)


def optimize_protograph(protograph, *, decoder="b", **options):
    """Run tau-continuation basin-hopping chains and keep the best binary Gallager B protograph."""
    return _optimize_continuation_basin_hopping(protograph, decoder=decoder, **options)
