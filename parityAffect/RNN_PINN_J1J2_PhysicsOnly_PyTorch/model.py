"""PyTorch coupling-conditioned periodic RNN for the square J1-J2 model."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class MDPeriodic(nn.Module):
    """Four-neighbour multidimensional recurrent cell used by parityAffect."""

    def __init__(self, units: int, local_hilbert_size: int = 2):
        super().__init__()
        width = 4 * (units + local_hilbert_size)
        self.units = units
        self.W = nn.Parameter(torch.empty(width, units))
        self.b = nn.Parameter(torch.empty(units))
        self.Wg = nn.Parameter(torch.empty(width, units))
        self.bg = nn.Parameter(torch.empty(units))
        self.Wmerge = nn.Parameter(torch.empty(4 * units, units))
        nn.init.xavier_uniform_(self.W)
        nn.init.uniform_(self.b, -units**-0.5, units**-0.5)
        nn.init.xavier_uniform_(self.Wg)
        nn.init.uniform_(self.bg, -units**-0.5, units**-0.5)
        nn.init.xavier_uniform_(self.Wmerge)

    def forward(self, inputs, states):
        merged = torch.cat((*inputs, *states), dim=1)
        candidate = torch.tanh(merged @ self.W + self.b)
        update = torch.sigmoid(merged @ self.Wg + self.bg)
        carried = torch.cat(states, dim=1) @ self.Wmerge
        return update * candidate + (1.0 - update) * carried


class CouplingAdapter(nn.Module):
    """Learn a row-wise J2/J1 context and repeat it at every lattice site."""

    def __init__(self, units: int = 128, context_units: int = 16, residual_init=1e-3):
        super().__init__()
        self.encoder_1 = nn.Linear(1, context_units)
        self.encoder_2 = nn.Linear(context_units, context_units)
        self.residual_1 = nn.Linear(units + context_units, units)
        self.residual_2 = nn.Linear(units, units)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_init)))

    def encode(self, couplings):
        normalized = (couplings - 0.4) / 0.4
        return torch.tanh(self.encoder_2(torch.tanh(self.encoder_1(normalized))))

    def forward(self, hidden, context):
        combined = torch.cat((hidden, context), dim=1)
        delta = self.residual_2(torch.tanh(self.residual_1(combined)))
        return hidden + self.residual_scale * delta


class PeriodicRNN(nn.Module):
    """Complex periodic autoregressive wavefunction conditioned on J2/J1."""

    def __init__(
        self,
        lattice_size: int,
        units: int = 128,
        coupling_context: int = 16,
        residual_init: float = 1e-3,
        seed: int = 991,
    ):
        super().__init__()
        torch.manual_seed(seed)
        self.L = lattice_size
        self.num_spins = lattice_size * lattice_size
        self.units = units
        self.rnn = MDPeriodic(units)
        self.readout = nn.Linear(units, 2)
        self.phase_readout = nn.Linear(units, 2)
        self.coupling_adapter = CouplingAdapter(
            units=units,
            context_units=coupling_context,
            residual_init=residual_init,
        )

    @property
    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())

    @property
    def device(self):
        return self.rnn.W.device

    def _empty_scan(self, batch_size):
        zero_input = torch.zeros(batch_size, 2, device=self.device)
        zero_state = torch.zeros(batch_size, self.units, device=self.device)
        inputs = {}
        states = {}
        for y in range(-2, self.L):
            for x in range(-2, self.L + 2):
                inputs[x, y] = zero_input
                states[x, y] = zero_state
        return inputs, states

    def _scan_x(self, y):
        return range(self.L) if y % 2 == 0 else range(self.L - 1, -1, -1)

    def _neighbours(self, x, y, inputs, states):
        horizontal_step = -1 if y % 2 == 0 else 1
        wrap_step = 1 if y % 2 == 0 else -1
        keys = (
            (x + horizontal_step, y),
            (x, y - 1),
            ((x + wrap_step) % self.L, y),
            (x, (y + 1) % self.L),
        )
        return tuple(inputs[key] for key in keys), tuple(states[key] for key in keys)

    def _site_hidden(self, x, y, inputs, states, coupling_context):
        neighbour_inputs, neighbour_states = self._neighbours(x, y, inputs, states)
        hidden = self.rnn(neighbour_inputs, neighbour_states)
        hidden = self.coupling_adapter(hidden, coupling_context)
        states[x, y] = hidden
        return hidden

    @torch.no_grad()
    def sample(self, couplings):
        batch_size = couplings.shape[0]
        coupling_context = self.coupling_adapter.encode(couplings)
        inputs, states = self._empty_scan(batch_size)
        samples = [[None for _ in range(self.L)] for _ in range(self.L)]

        for y in range(self.L):
            for x in self._scan_x(y):
                hidden = self._site_hidden(x, y, inputs, states, coupling_context)
                log_probabilities = F.log_softmax(self.readout(hidden), dim=1)
                spin = torch.multinomial(log_probabilities.exp(), 1).squeeze(1)
                inputs[x, y] = F.one_hot(spin, 2).to(torch.float32)
                samples[x][y] = spin.to(torch.float32)

        grid = torch.stack(
            [torch.stack(samples[x], dim=1) for x in range(self.L)],
            dim=1,
        )
        return grid.reshape(batch_size, self.num_spins)

    @torch.no_grad()
    def sample_conditions(self, g_unique, samples_per_condition):
        condition_id = torch.arange(len(g_unique), device=self.device).repeat_interleave(
            samples_per_condition
        )
        couplings = g_unique.reshape(-1, 1).repeat_interleave(
            samples_per_condition, dim=0
        )
        return self.sample(couplings), couplings, condition_id

    def log_probsamps(self, samples, couplings):
        batch_size = samples.shape[0]
        sample_grid = samples.to(torch.long).reshape(batch_size, self.L, self.L)
        coupling_context = self.coupling_adapter.encode(couplings)
        inputs, states = self._empty_scan(batch_size)
        log_probabilities = torch.zeros(batch_size, device=self.device)
        total_phases = torch.zeros(batch_size, device=self.device)

        for y in range(self.L):
            for x in self._scan_x(y):
                hidden = self._site_hidden(x, y, inputs, states, coupling_context)
                site_log_probabilities = F.log_softmax(self.readout(hidden), dim=1)
                phases = self.phase_readout(hidden)
                spin = sample_grid[:, x, y]
                inputs[x, y] = F.one_hot(spin, 2).to(torch.float32)
                log_probabilities = log_probabilities + site_log_probabilities.gather(
                    1, spin[:, None]
                ).squeeze(1)
                total_phases = total_phases + phases.gather(
                    1, spin[:, None]
                ).squeeze(1)

        log_amplitudes = torch.complex(0.5 * log_probabilities, total_phases)
        return log_probabilities, log_amplitudes

    def load_tensorflow_initialization(self, path: Path):
        arrays = np.load(path)
        with torch.no_grad():
            self.rnn.W.copy_(torch.from_numpy(arrays["rnn_W"]))
            self.rnn.b.copy_(torch.from_numpy(arrays["rnn_b"]))
            self.rnn.Wg.copy_(torch.from_numpy(arrays["rnn_Wg"]))
            self.rnn.bg.copy_(torch.from_numpy(arrays["rnn_bg"]))
            self.rnn.Wmerge.copy_(torch.from_numpy(arrays["rnn_Wmerge"]))
            self.readout.weight.copy_(torch.from_numpy(arrays["readout_kernel"].T))
            self.readout.bias.copy_(torch.from_numpy(arrays["readout_bias"]))
            self.phase_readout.weight.copy_(
                torch.from_numpy(arrays["phase_readout_kernel"].T)
            )
            self.phase_readout.bias.copy_(
                torch.from_numpy(arrays["phase_readout_bias"])
            )
            self.coupling_adapter.residual_scale.copy_(
                torch.from_numpy(arrays["coupling_residual_scale"])
            )
            self.coupling_adapter.encoder_1.weight.copy_(
                torch.from_numpy(arrays["coupling_encoder_1_kernel"].T)
            )
            self.coupling_adapter.encoder_1.bias.copy_(
                torch.from_numpy(arrays["coupling_encoder_1_bias"])
            )
            self.coupling_adapter.encoder_2.weight.copy_(
                torch.from_numpy(arrays["coupling_encoder_2_kernel"].T)
            )
            self.coupling_adapter.encoder_2.bias.copy_(
                torch.from_numpy(arrays["coupling_encoder_2_bias"])
            )
            self.coupling_adapter.residual_1.weight.copy_(
                torch.from_numpy(arrays["coupling_residual_1_kernel"].T)
            )
            self.coupling_adapter.residual_1.bias.copy_(
                torch.from_numpy(arrays["coupling_residual_1_bias"])
            )
            self.coupling_adapter.residual_2.weight.copy_(
                torch.from_numpy(arrays["coupling_residual_2_kernel"].T)
            )
            self.coupling_adapter.residual_2.bias.copy_(
                torch.from_numpy(arrays["coupling_residual_2_bias"])
            )
