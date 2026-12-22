"""Export the Gallager B density-evolution BER curve for a binary protograph."""

from .._ber_curve import _run_ber_curve_cli
from ..density_evolution import GallagerB


def main():
    _run_ber_curve_cli(GallagerB, __doc__)


if __name__ == "__main__":
    main()
