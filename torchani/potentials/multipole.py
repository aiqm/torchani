import math
from collections.abc import Sequence

import torch
from torch import Tensor

from torchani.cutoffs import CutoffArg
from torchani.neighbors import Neighbors
from torchani.potentials.core import BasePairPotential
from torchani.potentials.coulomb import Damp, ErfDamp, parse_damp

_FEATURES_NUM = (1, 4, 10)  # For each max_order


class Multipole(BasePairPotential):
    r"""Electrostatic interactions between atomic multipoles, with all cross terms

    ``max_order`` is 0 for charges (same as `Coulomb`), 1 to add dipoles, and 2 to add
    quadrupoles. The features are, in order:

    - charge, in e
    - dipole (x, y, z), in e * Angstrom
    - quadrupole (xx, yy, zz, yz, xz, xy, same order as ASE), in e * Angstrom^2

    So their shape is ``(molecs, atoms, 1 | 4 | 10)`` for ``max_order = 0 | 1 | 2``.
    ``(molecs, atoms)`` is also valid for ``max_order=0``.

    Quadrupoles *must be traceless*. This is assumed, not checked. They are the second
    moment minus its trace, ``sum(q * (r_a * r_b - r^2 * delta_ab / 3))``.

    ``remove_self_interaction=False`` adds the interaction of each gaussian multipole
    with itself. It requires an ``erf`` damping function.
    """

    def __init__(
        self,
        symbols: Sequence[str],
        max_order: int = 1,
        dielectric: float = 1.0,
        *,  # Cutoff
        cutoff: float = math.inf,
        cutoff_fn: CutoffArg = "smooth",
        damp_fn: str | Damp = "",
        remove_self_interaction: bool = True,
    ):
        super().__init__(symbols, cutoff=cutoff, cutoff_fn=cutoff_fn)
        if max_order not in (0, 1, 2):
            raise ValueError(f"max_order must be 0, 1 or 2, but got {max_order}")
        damp = parse_damp(damp_fn)
        damp_cls = type(damp)
        if (
            damp_cls.forward is not Damp.forward
            and damp_cls.derivatives is Damp.derivatives
        ):
            raise ValueError(f"{damp_cls.__name__} must implement 'derivatives'")
        self._self_alpha = 0.0
        if not remove_self_interaction:
            if not isinstance(damp, ErfDamp):
                raise ValueError("remove_self_interaction=False needs an erf damp_fn")
            self._self_alpha = damp.alpha
        self._max_order = max_order
        self._features_num = _FEATURES_NUM[max_order]
        self._dielectric = dielectric
        self._damp_fn = damp
        self._remove_self_interaction = remove_self_interaction

    # Output shapes are (molecs * atoms, 1 | 3 | 6), in atomic units
    def _split_features(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if self._max_order == 0 and features.dim() == 2:
            features = features.unsqueeze(-1)
        assert features.dim() == 3
        assert features.shape[2] == self._features_num
        features = features.view(-1, self._features_num)
        charges = features[:, :1]
        dipoles = features[:, 1:4] * self.ANGSTROM_TO_BOHR
        quads = features[:, 4:] * self.ANGSTROM_TO_BOHR**2
        return charges, dipoles, quads

    # b[0] = f(r) / r, where f is the damping function, and b[n + 1] = -b[n]'(r) / r.
    # Without damping b[n] = (2n - 1)!! / r^(2n + 1)
    def _radial_terms(self, r: Tensor) -> list[Tensor]:
        f0 = self._damp_fn(r)
        terms = [f0 / r]
        if self._max_order == 0:
            return terms
        derivs = self._damp_fn.derivatives(r)
        f1 = r * derivs[0]
        f2 = r**2 * derivs[1]
        terms.append((f0 - f1) / r**3)
        terms.append((3 * f0 - 3 * f1 + f2) / r**5)
        if self._max_order == 1:
            return terms
        f3 = r**3 * derivs[2]
        f4 = r**4 * derivs[3]
        terms.append((15 * f0 - 15 * f1 + 6 * f2 - f3) / r**7)
        terms.append((105 * f0 - 105 * f1 + 45 * f2 - 10 * f3 + f4) / r**9)
        return terms

    def pair_energies(
        self,
        elem_idxs: Tensor,
        neighbors: Neighbors,
        features: Tensor | None = None,
    ) -> Tensor:
        assert features is not None
        assert features.shape[:2] == elem_idxs.shape
        charges, dipoles, quads = self._split_features(features)
        # All internal calcs use atomic units, so convert to Bohr
        b = self._radial_terms(self.clamp(neighbors.distances) * self.ANGSTROM_TO_BOHR)
        idx_i = neighbors.indices[0]
        idx_j = neighbors.indices[1]

        q_i = charges[idx_i, 0]
        q_j = charges[idx_j, 0]
        energies = b[0] * q_i * q_j
        if self._max_order == 0:
            return energies / self._dielectric

        # diff_vectors go from j to i
        r_ij = -neighbors.diff_vectors * self.ANGSTROM_TO_BOHR
        mu_i = dipoles[idx_i]
        mu_j = dipoles[idx_j]
        mu_i_r = (mu_i * r_ij).sum(-1)
        mu_j_r = (mu_j * r_ij).sum(-1)
        energies = energies + b[1] * (q_j * mu_i_r - q_i * mu_j_r)
        energies = energies + b[1] * (mu_i * mu_j).sum(-1) - b[2] * mu_i_r * mu_j_r
        if self._max_order == 1:
            return energies / self._dielectric

        # NOTE: Quadrupoles are assumed to be traceless, so all terms with a trace are
        # omitted here
        quads = quads[:, [0, 5, 4, 5, 1, 3, 4, 3, 2]].view(-1, 3, 3)
        quad_i = quads[idx_i]
        quad_j = quads[idx_j]
        quad_i_r = (quad_i * r_ij.unsqueeze(1)).sum(-1)
        quad_j_r = (quad_j * r_ij.unsqueeze(1)).sum(-1)
        r_quad_i_r = (quad_i_r * r_ij).sum(-1)
        r_quad_j_r = (quad_j_r * r_ij).sum(-1)

        charge_quad = b[2] * (q_i * r_quad_j_r + q_j * r_quad_i_r) / 2
        dipole_quad = (
            b[3] * (mu_i_r * r_quad_j_r - mu_j_r * r_quad_i_r) / 2
            - b[2] * (mu_i * quad_j_r).sum(-1)
            + b[2] * (mu_j * quad_i_r).sum(-1)
        )
        quad_quad = (
            b[4] * r_quad_i_r * r_quad_j_r / 4
            - b[3] * (quad_i_r * quad_j_r).sum(-1)
            + b[2] * (quad_i * quad_j).sum((-2, -1)) / 2
        )
        energies = energies + charge_quad + dipole_quad + quad_quad
        return energies / self._dielectric

    # Half of the potential, field, and field gradient at the center of each gaussian
    # multipole, times the multipole. Output shape is (molecs, atoms)
    def _self_energies(self, elem_idxs: Tensor, features: Tensor) -> Tensor:
        charges, dipoles, quads = self._split_features(features)
        a2 = self._self_alpha**2
        charges_sq = charges.square().sum(-1)
        dipoles_sq = dipoles.square().sum(-1)
        quads_sq = quads[:, :3].square().sum(-1) + 2 * quads[:, 3:].square().sum(-1)
        energies = charges_sq + 2 * a2 / 3 * dipoles_sq + 2 * a2**2 / 5 * quads_sq
        energies = energies * self._self_alpha / math.sqrt(math.pi) / self._dielectric
        return energies.view(elem_idxs.shape).masked_fill(elem_idxs == -1, 0.0)

    # Self energies are not pairwise, so this needs an override.
    # TODO: This goes again the general rule of not overriding compute_from_neighbors
    def compute_from_neighbors(
        self,
        elem_idxs: Tensor,
        neighbors: Neighbors,
        features: Tensor | None = None,
        charge: Tensor | None = None,
        spin_mult: Tensor | None = None,
        atomic: bool = False,
        ensemble_values: bool = False,
        ghost_flags: Tensor | None = None,
    ) -> dict[str, Tensor]:
        pair_energies = self._pair_energies_wrapper(
            elem_idxs, neighbors, features, ghost_flags
        )
        energies = self._sum_pair_energies(elem_idxs, neighbors, pair_energies, atomic)
        if self._remove_self_interaction:
            return {"energies": energies}
        assert features is not None
        self_energies = self._self_energies(elem_idxs, features)
        if ghost_flags is not None:
            is_ghost = ghost_flags.view(elem_idxs.shape).to(torch.bool)
            self_energies = self_energies.masked_fill(is_ghost, 0.0)
        if not atomic:
            self_energies = self_energies.sum(-1)
        return {"energies": energies + self_energies}
