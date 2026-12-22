"""Search binary Gallager A BSC protographs with edge flips and short Adam runs."""

from .._basin_hopping import (
    DECODERS as DECODERS,
    BasinHoppingResult as BasinHoppingResult,
    ChainResult as ChainResult,
    _accept as _accept,
    _mutate as _mutate,
    _run_chain as _run_chain,
    optimize_protograph as _optimize_protograph,
)


def optimize_protograph(protograph, *, decoder="a", **options):
    """Run independent chains from a common Adam start and keep the best binary protograph."""
    return _optimize_protograph(protograph, decoder=decoder, **options)
