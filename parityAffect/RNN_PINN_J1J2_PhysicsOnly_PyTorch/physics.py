"""Periodic square-lattice J1-J2 local estimators with J1 fixed to one."""

import torch
from torch.utils.checkpoint import checkpoint


def periodic_square_j1_bonds(lattice_size):
    def site(x, y):
        return x * lattice_size + y

    bonds = []
    for x in range(lattice_size):
        for y in range(lattice_size):
            bonds.append((site(x, y), site((x + 1) % lattice_size, y)))
            bonds.append((site(x, y), site(x, (y + 1) % lattice_size)))
    return bonds


def periodic_square_j2_bonds(lattice_size):
    def site(x, y):
        return x * lattice_size + y

    bonds = []
    for x in range(lattice_size):
        for y in range(lattice_size):
            bonds.append(
                (site(x, y), site((x + 1) % lattice_size, (y + 1) % lattice_size))
            )
            bonds.append(
                (site(x, y), site((x + 1) % lattice_size, (y - 1) % lattice_size))
            )
    return bonds


class J1J2Hamiltonian:
    """Return E1_loc and E2_loc from a shared connected-state scoring pass."""

    def __init__(self, lattice_size, bond_chunk=32):
        self.lattice_size = lattice_size
        self.num_spins = lattice_size * lattice_size
        self.j1_bonds = periodic_square_j1_bonds(lattice_size)
        self.j2_bonds = periodic_square_j2_bonds(lattice_size)
        self.bonds = self.j1_bonds + self.j2_bonds
        self.bond_chunk = bond_chunk

        self.first = torch.tensor([bond[0] for bond in self.bonds], dtype=torch.long)
        self.second = torch.tensor([bond[1] for bond in self.bonds], dtype=torch.long)
        masks = torch.zeros(len(self.bonds), self.num_spins)
        rows = torch.arange(len(self.bonds))
        masks[rows, self.first] = 1.0
        masks[rows, self.second] = 1.0
        self.flip_masks = masks
        self.bond_kind = torch.cat(
            (torch.zeros(len(self.j1_bonds)), torch.ones(len(self.j2_bonds)))
        )

    def local_components(
        self,
        model,
        samples,
        couplings,
        original_log_amplitudes,
        use_checkpoint=True,
    ):
        device = samples.device
        first = self.first.to(device)
        second = self.second.to(device)
        masks = self.flip_masks.to(device)
        kinds = self.bond_kind.to(device)

        spins = 2.0 * samples - 1.0
        left = spins[:, first]
        right = spins[:, second]
        products = left * right
        diagonal_1 = 0.25 * (products * (1.0 - kinds)).sum(dim=1)
        diagonal_2 = 0.25 * (products * kinds).sum(dim=1)
        off_diagonal_1 = torch.zeros_like(original_log_amplitudes)
        off_diagonal_2 = torch.zeros_like(original_log_amplitudes)

        for start in range(0, len(self.bonds), self.bond_chunk):
            stop = min(start + self.bond_chunk, len(self.bonds))
            count = stop - start
            opposite = left[:, start:stop] != right[:, start:stop]
            tiled = samples[:, None, :].expand(-1, count, -1)
            flipped_values = torch.remainder(tiled + masks[None, start:stop, :], 2.0)
            flipped = torch.where(opposite[:, :, None], flipped_values, tiled)
            connected_samples = flipped.reshape(-1, self.num_spins)
            connected_couplings = couplings.repeat_interleave(count, dim=0)
            if use_checkpoint:
                _, connected_log_amplitudes = checkpoint(
                    model.log_probsamps,
                    connected_samples,
                    connected_couplings,
                    use_reentrant=False,
                )
            else:
                _, connected_log_amplitudes = model.log_probsamps(
                    connected_samples,
                    connected_couplings,
                )
            ratios = torch.exp(
                connected_log_amplitudes.reshape(-1, count)
                - original_log_amplitudes[:, None]
            )
            active = opposite.to(torch.float32)
            kind = kinds[start:stop]
            off_diagonal_1 = off_diagonal_1 + (
                active * (1.0 - kind) * ratios
            ).sum(dim=1)
            off_diagonal_2 = off_diagonal_2 + (active * kind * ratios).sum(dim=1)

        energy_1 = torch.complex(diagonal_1, torch.zeros_like(diagonal_1))
        energy_2 = torch.complex(diagonal_2, torch.zeros_like(diagonal_2))
        return energy_1 + 0.5 * off_diagonal_1, energy_2 + 0.5 * off_diagonal_2

    def __call__(
        self,
        model,
        samples,
        couplings,
        original_log_amplitudes,
        use_checkpoint=True,
    ):
        energy_1, energy_2 = self.local_components(
            model,
            samples,
            couplings,
            original_log_amplitudes,
            use_checkpoint=use_checkpoint,
        )
        return energy_1 + couplings[:, 0].to(torch.complex64) * energy_2, energy_2
