import math
import unittest

import torch
from torch import Tensor

from torchani._testing import ANITestCase, expand, make_molecs
from torchani.neighbors import all_pairs
from torchani.potentials import Coulomb, Multipole
from torchani.potentials.coulomb import Damp, ErfDamp, TanhDamp

SYMBOLS = ("H", "C", "N", "O")
DAMP_FNS = ("", "erf", "erf-les", "tanh")


# Symmetric traceless quads from (N, 6) in ASE order
def _remove_trace(quads: Tensor) -> Tensor:
    trace = quads[..., :3].sum(-1, keepdim=True)
    return torch.cat((quads[..., :3] - trace / 3, quads[..., 3:]), dim=-1)


def _make_features(molecs_num: int, atoms_num: int, dtype: torch.dtype) -> Tensor:
    rng = torch.Generator().manual_seed(1234)
    features = torch.rand(molecs_num, atoms_num, 10, generator=rng, dtype=dtype) - 0.5
    return torch.cat((features[..., :4], _remove_trace(features[..., 4:])), dim=-1)


def _to_matrix(quad: Tensor) -> Tensor:
    return quad[[0, 5, 4, 5, 1, 3, 4, 3, 2]].view(3, 3)


@expand()
class TestMultipole(ANITestCase):
    def setUp(self):
        self.molecs = make_molecs(3, 6, seed=1234, device=self.device)
        self.features = _make_features(3, 6, torch.float).to(self.device)

    def testOrderZeroMatchesCoulomb(self):
        species = self.molecs.atomic_nums
        coords = self.molecs.coords
        qs = self.features[..., 0]
        for damp_fn in DAMP_FNS:
            kwargs = dict(damp_fn=damp_fn, dielectric=2.0, cutoff=5.0)
            pot = self._setup(Multipole(SYMBOLS, max_order=0, **kwargs))
            expect = self._setup(Coulomb(SYMBOLS, **kwargs))(
                species, coords, features=qs
            )
            self.assertEqual(pot(species, coords, features=qs), expect)
            energies = pot(species, coords, features=qs.unsqueeze(-1))
            self.assertEqual(energies, expect)

    def testZeroHigherOrders(self):
        species = self.molecs.atomic_nums
        coords = self.molecs.coords
        features = self.features.clone()
        features[..., 4:] = 0.0
        dipole_pot = self._setup(Multipole(SYMBOLS, damp_fn="erf-les"))
        quad_pot = self._setup(Multipole(SYMBOLS, max_order=2, damp_fn="erf-les"))
        expect = dipole_pot(species, coords, features=features[..., :4])
        self.assertEqual(quad_pot(species, coords, features=features), expect)

    def testAtomicEnergies(self):
        for remove_self in (True, False):
            pot = self._setup(
                Multipole(
                    SYMBOLS,
                    max_order=2,
                    damp_fn="erf-les",
                    remove_self_interaction=remove_self,
                )
            )
            args = (self.molecs.atomic_nums, self.molecs.coords)
            atomic_energies = pot(*args, features=self.features, atomic=True)
            energies = pot(*args, features=self.features)
            self.assertEqual(atomic_energies.sum(-1), energies)

    def testDummyAtomsHaveNoSelfEnergy(self):
        pot = self._setup(
            Multipole(
                SYMBOLS, max_order=2, damp_fn="erf-les", remove_self_interaction=False
            )
        )
        species = self.molecs.atomic_nums.clone()
        species[:, -2:] = -1
        coords = self.molecs.coords
        energies = pot(species, coords, features=self.features)
        expect = pot(
            species[:, :-2].contiguous(),
            coords[:, :-2].contiguous(),
            features=self.features[:, :-2].contiguous(),
        )
        self.assertEqual(energies, expect)


@expand(jit=False)
class TestMultipoleReference(ANITestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(1234)
        shifts = torch.arange(4, dtype=torch.double).view(4, 1) * 1.5
        coords = torch.rand(4, 3, generator=rng, dtype=torch.double) + shifts
        self.coords = coords.unsqueeze(0).to(self.device)
        self.species = torch.ones((1, 4), dtype=torch.long, device=self.device)
        self.features = _make_features(1, 4, torch.double).to(self.device)

    # Apply (q + mu . grad + quad : grad grad / 2) for both atoms to f(r) / r
    def _autograd_pair_energy(
        self, pot: Coulomb, coord_i: Tensor, coord_j: Tensor, feat_i: Tensor, feat_j
    ) -> Tensor:
        coord_i = coord_i.clone().requires_grad_(True)
        coord_j = coord_j.clone().requires_grad_(True)
        out = pot(
            self.species[:, :2],
            torch.stack((coord_i, coord_j)).unsqueeze(0),
            features=torch.ones((1, 2), dtype=torch.double, device=self.device),
        ).sum()
        for coord, feat in ((coord_i, feat_i), (coord_j, feat_j)):
            grad = torch.autograd.grad(out, coord, create_graph=True)[0]
            grad_quad = grad @ _to_matrix(feat[4:])
            # Row sums of the hessian, contracted with the quadrupole
            laplacian = sum(
                torch.autograd.grad(grad_quad[j], coord, create_graph=True)[0][j]
                for j in range(3)
            )
            out = feat[0] * out + feat[1:4] @ grad + laplacian / 2
        return out.detach()

    def testMatchesAutograd(self):
        for damp_fn in DAMP_FNS:
            with self.subTest(damp_fn=damp_fn):
                pair_pot = Coulomb(SYMBOLS, damp_fn=damp_fn).to(self.device).double()
                expect = torch.zeros(1, dtype=torch.double, device=self.device)
                for i in range(4):
                    for j in range(i + 1, 4):
                        expect += self._autograd_pair_energy(
                            pair_pot,
                            self.coords[0, i],
                            self.coords[0, j],
                            self.features[0, i],
                            self.features[0, j],
                        )
                pot = Multipole(SYMBOLS, max_order=2, damp_fn=damp_fn)
                pot = pot.to(self.device).double()
                energies = pot(self.species, self.coords, features=self.features)
                self.assertEqual(energies, expect, rtol=1e-9, atol=1e-9)

    # Point charges close to each other have the same energy as the multipoles
    def testMatchesPointCharges(self):
        h = 1e-2
        point_coords = torch.tensor(
            [[h, 0.0, 0.0], [-h, 0.0, 0.0], [0.0, 2 * h, 0.0], [0.0, 0.0, -h]],
            dtype=torch.double,
            device=self.device,
        )
        scale = torch.tensor([1.0, 0.5, 2.0, 1.5], dtype=torch.double)
        qs = torch.stack((scale, -scale.flip(0))).to(self.device) * 100
        sq_norm = point_coords.square().sum(-1)
        outer = point_coords.unsqueeze(-1) * point_coords.unsqueeze(-2)
        eye = torch.eye(3, dtype=torch.double, device=self.device)
        outer = outer - sq_norm.view(-1, 1, 1) * eye / 3
        quads = torch.einsum("mp,pab->mab", qs, outer).view(2, 9)
        features = torch.cat(
            (qs.sum(-1, True), qs @ point_coords, quads[:, [0, 4, 8, 5, 2, 1]]), dim=-1
        )
        centers = torch.tensor(
            [[0.0, 0.0, 0.0], [3.0, 2.0, 1.0]], dtype=torch.double, device=self.device
        )
        r = centers[0] + point_coords
        s = centers[1] + point_coords
        inv_dists = 1 / torch.cdist(r, s)
        bohr = Multipole(SYMBOLS).ANGSTROM_TO_BOHR
        expect = (qs[0] @ inv_dists @ qs[1]).view(1) / bohr
        errors = []
        for order, feats_num in enumerate((1, 4, 10)):
            pot = Multipole(SYMBOLS, max_order=order).to(self.device).double()
            energies = pot(
                self.species[:, :2],
                centers.unsqueeze(0),
                features=features[:, :feats_num].unsqueeze(0),
            )
            errors.append(((energies - expect) / expect).abs().item())
        self.assertLess(errors[1], errors[0] / 10)
        self.assertLess(errors[2], errors[1] / 10)

    # The self energy is half of the interaction of two overlapping multipoles
    def testSelfEnergy(self):
        coords = torch.tensor(
            [[[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]]],
            dtype=torch.double,
            device=self.device,
        )
        for order, feats_num in enumerate((1, 4, 10)):
            with self.subTest(max_order=order):
                features = self.features[:, :1, :feats_num]
                pot = Multipole(SYMBOLS, max_order=order, damp_fn="erf-les")
                self_pot = Multipole(
                    SYMBOLS,
                    max_order=order,
                    damp_fn="erf-les",
                    remove_self_interaction=False,
                )
                pair_energy = pot.to(self.device).double()(
                    self.species[:, :2], coords, features=features.expand(-1, 2, -1)
                )
                self_energy = self_pot.to(self.device).double()(
                    self.species[:, :1], coords[:, :1], features=features
                )
                self.assertEqual(self_energy, pair_energy / 2, rtol=5e-3, atol=0.0)

    def testGhostsHaveNoSelfEnergy(self):
        pot = Multipole(
            SYMBOLS, max_order=2, damp_fn="erf-les", remove_self_interaction=False
        )
        pot = pot.to(self.device).double()
        elem_idxs = self.species - 1
        neighbors = all_pairs(math.inf, elem_idxs, self.coords)
        ghost_flags = torch.tensor([[False, True, True, True]], device=self.device)
        energies = []
        for flags in (ghost_flags, None):
            out = pot.compute_from_neighbors(
                elem_idxs, neighbors, self.features, atomic=True, ghost_flags=flags
            )
            energies.append(out["energies"])
        pair_pot = Multipole(SYMBOLS, max_order=2, damp_fn="erf-les")
        pair_pot = pair_pot.to(self.device).double()
        pair_energies = pair_pot.compute_from_neighbors(
            elem_idxs, neighbors, self.features, atomic=True, ghost_flags=ghost_flags
        )["energies"]
        self.assertEqual(energies[0][:, 1:], pair_energies[:, 1:])
        self.assertGreater(energies[0][0, 0].item(), pair_energies[0, 0].item())

    def testDampDerivatives(self):
        x = torch.linspace(0.5, 6.0, 10, dtype=torch.double, device=self.device)
        x.requires_grad_(True)
        for damp in (ErfDamp(0.4), TanhDamp(0.4)):
            expect = damp(x)
            for deriv in damp.derivatives(x):
                expect = torch.autograd.grad(expect.sum(), x, create_graph=True)[0]
                self.assertEqual(deriv, expect)


class TestMultipoleOptions(unittest.TestCase):
    def testBadMaxOrder(self):
        for max_order in (-1, 3):
            with self.assertRaises(ValueError):
                Multipole(SYMBOLS, max_order=max_order)

    def testSelfInteractionNeedsErf(self):
        for damp_fn in ("", "tanh"):
            with self.assertRaises(ValueError):
                Multipole(SYMBOLS, damp_fn=damp_fn, remove_self_interaction=False)

    def testDampWithoutDerivatives(self):
        class OtherDamp(Damp):
            def forward(self, x: Tensor) -> Tensor:
                return 1 - torch.exp(-x)

        with self.assertRaises(ValueError):
            Multipole(SYMBOLS, damp_fn=OtherDamp())

    def testBadFeatures(self):
        molecs = make_molecs(1, 4, seed=1234)
        for max_order, feats_num in ((0, 4), (1, 1), (1, 10), (2, 4)):
            pot = Multipole(SYMBOLS, max_order=max_order)
            with self.assertRaises(AssertionError):
                pot(
                    molecs.atomic_nums,
                    molecs.coords,
                    features=torch.zeros(1, 4, feats_num),
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
