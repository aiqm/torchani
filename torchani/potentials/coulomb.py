import math
from collections.abc import Sequence

import torch
from torch import Tensor

from torchani.potentials.core import BasePairPotential
from torchani.neighbors import Neighbors
from torchani.cutoffs import CutoffArg
from torchani.units import ANGSTROM_TO_BOHR


class Damp(torch.nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return torch.ones_like(x)

    # Used by Multipole, subclasses that override forward must override this too
    def derivatives(self, x: Tensor) -> list[Tensor]:
        r"""Return the 1st to 4th derivatives of the damping function"""
        zeros = torch.zeros_like(x)
        return [zeros, zeros, zeros, zeros]


class ErfDamp(Damp):
    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self._alpha = alpha

    @property
    def alpha(self) -> float:
        return self._alpha

    def forward(self, x: Tensor) -> Tensor:
        return torch.erf(self._alpha * x)

    def derivatives(self, x: Tensor) -> list[Tensor]:
        a2 = self._alpha**2
        x2 = x**2
        d1 = 2 * self._alpha / math.sqrt(math.pi) * torch.exp(-a2 * x2)
        d2 = -2 * a2 * x * d1
        d3 = (4 * a2**2 * x2 - 2 * a2) * d1
        d4 = (12 * a2**2 - 8 * a2**3 * x2) * x * d1
        return [d1, d2, d3, d4]


class TanhDamp(Damp):
    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self._alpha = alpha

    def forward(self, x: Tensor) -> Tensor:
        return torch.tanh(self._alpha * x)

    def derivatives(self, x: Tensor) -> list[Tensor]:
        t = torch.tanh(self._alpha * x)
        d1 = self._alpha * (1 - t**2)
        d2 = -2 * self._alpha * t * d1
        d3 = self._alpha**2 * (6 * t**2 - 2) * d1
        d4 = self._alpha**3 * (16 * t - 24 * t**3) * d1
        return [d1, d2, d3, d4]


def parse_damp(name: str | Damp) -> Damp:
    r"""Parse a damping function, which takes distances in Bohr

    The ``alpha`` of the builtin ``erf`` and ``tanh`` damping functions is in
    units of 1/Bohr.

    ``erf-les`` is the kernel of Latent Ewald Summation (LES), the interaction between
    gaussian charges with ``sigma = 1`` Angstrom: ``alpha = 1 / (sqrt(2) * sigma)``.
    """
    if not name:
        return Damp()
    elif name == "erf":
        return ErfDamp(0.5)
    elif name == "erf-les":
        return ErfDamp(1 / (math.sqrt(2) * ANGSTROM_TO_BOHR))
    elif name == "tanh":
        return TanhDamp(0.5)
    elif not isinstance(name, Damp):
        raise ValueError(f"Unsupported damp fn: {name}")
    return name


class Coulomb(BasePairPotential):
    def __init__(
        self,
        symbols: Sequence[str],
        dielectric: float = 1.0,
        *,  # Cutoff
        cutoff: float = math.inf,
        cutoff_fn: CutoffArg = "smooth",
        damp_fn: str | Damp = "",
    ):
        super().__init__(symbols, cutoff=cutoff, cutoff_fn=cutoff_fn)
        self._dielectric = dielectric
        self._damp_fn = parse_damp(damp_fn)

    def pair_energies(
        self,
        elem_idxs: Tensor,
        neighbors: Neighbors,
        features: Tensor | None = None,
    ) -> Tensor:
        assert features is not None
        assert features.shape == elem_idxs.shape
        # Clamp distances to prevent singularities when dividing by zero
        # All internal calcs use atomic units, so convert to Bohr
        dists = self.clamp(neighbors.distances) * self.ANGSTROM_TO_BOHR
        charges = features.view(-1)[neighbors.indices]
        charge_prod = charges[0] * charges[1]
        charge_prod /= self._dielectric
        return charge_prod / dists * self._damp_fn(dists)


# TODO: Trainable?
class FixedCoulomb(BasePairPotential):
    _charges: Tensor

    def __init__(
        self,
        symbols: Sequence[str],
        dielectric: float = 1.0,
        charges: Sequence[float] = (),
        *,  # Cutoff
        cutoff: float = math.inf,
        cutoff_fn: CutoffArg = "smooth",
    ):
        super().__init__(symbols, cutoff=cutoff, cutoff_fn=cutoff_fn)
        charges = self._validate_elem_seq("charges", charges)
        self._dielectric = dielectric
        self.register_buffer("_charges", torch.tensor(charges), persistent=False)

    def pair_energies(
        self,
        elem_idxs: Tensor,
        neighbors: Neighbors,
        features: Tensor | None = None,
    ) -> Tensor:
        assert features is None
        # Clamp distances to prevent singularities when dividing by zero
        # All internal calcs use atomic units, so convert to Bohr
        dists = self.clamp(neighbors.distances) * self.ANGSTROM_TO_BOHR
        elem_pairs = elem_idxs.view(-1)[neighbors.indices]
        charge_prod = self._charges[elem_pairs[0]] * self._charges[elem_pairs[1]]
        charge_prod /= self._dielectric
        return charge_prod / dists


# TODO: Trainable?
# TODO: Is it correct?
# In the GFN-xTB paper eta are parametrized as (1 + k[l, e[a]]) * eta[e[a]],
# where k is shell and element specific
# charges are parametrized as q[l, a], shell and element specific,
#
# Since the charges are fixed this is equivalent to using multiple FixedMNOK
class FixedMNOK(BasePairPotential):
    _eta: Tensor
    _charges: Tensor

    def __init__(
        self,
        symbols: Sequence[str],
        dielectric: float = 1.0,
        charges: Sequence[float] = (),
        eta: Sequence[float] = (),
        *,  # Cutoff
        cutoff: float = math.inf,
        cutoff_fn: CutoffArg = "smooth",
    ):
        super().__init__(symbols, cutoff=cutoff, cutoff_fn=cutoff_fn)

        charges = self._validate_elem_seq("charges", charges)
        eta = self._validate_elem_seq("eta", eta)

        self._dielectric = dielectric
        self.register_buffer("_charges", torch.tensor(charges), persistent=False)
        self.register_buffer("_eta", torch.tensor(eta), persistent=False)

    def combine_inv_eta(self, elem_pairs: Tensor) -> Tensor:
        return 2 / (self._eta[elem_pairs[0]] + self._eta[elem_pairs[1]])

    def pair_energies(
        self,
        elem_idxs: Tensor,
        neighbors: Neighbors,
        features: Tensor | None = None,
    ) -> Tensor:
        assert features is None
        # No need to clamp as long as inv_eta ** 2 is nonzero
        # All internal calcs use atomic units, so convert to Bohr
        dists = neighbors.distances * self.ANGSTROM_TO_BOHR
        elem_pairs = elem_idxs.view(-1)[neighbors.indices]
        inv_eta = self.combine_inv_eta(elem_pairs)
        charge_prod = self._charges[elem_pairs[0]] * self._charges[elem_pairs[1]]
        return charge_prod / (dists**2 + inv_eta**2).sqrt()
