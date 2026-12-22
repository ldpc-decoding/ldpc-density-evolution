"""Export the Gallager A density-evolution BER curve for a binary protograph."""

from .._ber_curve import _run_ber_curve_cli
from ..density_evolution import GallagerA


def main():
    _run_ber_curve_cli(GallagerA, __doc__)


if __name__ == "__main__":
    main()
