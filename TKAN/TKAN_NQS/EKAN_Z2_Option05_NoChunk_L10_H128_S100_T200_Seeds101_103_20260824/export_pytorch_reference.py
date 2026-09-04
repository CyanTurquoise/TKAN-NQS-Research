"""Export a deterministic fixture from the pinned official PyTorch EKAN.

Usage:
    python export_pytorch_reference.py AUTHOR_CHECKOUT OUTPUT_NPZ

``AUTHOR_CHECKOUT`` must be a git checkout at the pinned paper-code commit.
The exporter instantiates the authors' actual ``EKAN`` class with literal
regular representations: ``EKAN(2*V, 4*V, Z(2), width=[])``.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import subprocess
import sys
import types
from pathlib import Path

import numpy as np


PINNED_COMMIT = "5608595e771131375499787d5d35533a1778e69a"


def _author_classes(author_checkout: Path):
    head = subprocess.check_output(
        ("git", "rev-parse", "HEAD"), cwd=author_checkout, text=True
    ).strip()
    assert head == PINNED_COMMIT

    adan = types.ModuleType("adan")
    adan.Adan = object
    adan.__spec__ = importlib.machinery.ModuleSpec("adan", loader=None)
    sys.modules["adan"] = adan
    tqdm_module = types.ModuleType("tqdm")
    tqdm_module.tqdm = lambda iterable, **_: iterable
    tqdm_module.__spec__ = importlib.machinery.ModuleSpec("tqdm", loader=None)
    sys.modules["tqdm"] = tqdm_module
    sys.path.insert(0, str(author_checkout))

    from EKAN import EKAN
    from groups import Z
    from representation import V
    from spline import B_batch

    return EKAN, Z, V, B_batch


def _sample_inputs() -> np.ndarray:
    parameter = np.linspace(-1.35, 1.25, 12, dtype=np.float32)
    return np.stack(
        (
            parameter,
            0.31 + 0.42 * parameter + 0.17 * parameter**2,
            -0.18 + 0.63 * parameter - 0.11 * parameter**2,
            0.74 - 0.29 * parameter + 0.09 * parameter**3,
        ),
        axis=1,
    ).astype(np.float32)


def export_fixture(author_checkout: Path, output_path: Path) -> None:
    EKAN, Z, V, B_batch = _author_classes(author_checkout)

    import torch

    model = EKAN(
        2 * V,
        4 * V,
        Z(2),
        width=[],
        grid=3,
        k=3,
        grid_eps=1.0,
        device="cpu",
        seed=17,
    )
    layer = model.act_fun[0]
    initial_state = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    input_array = _sample_inputs()
    loss_weights = torch.linspace(-0.7, 1.1, 8, dtype=torch.float32)
    sgd_learning_rate = 1.0e-3

    inputs = torch.tensor(input_array, requires_grad=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=sgd_learning_rate)
    optimizer.zero_grad()
    outputs = model(inputs)
    lifted = model.acts[0]
    layer_outputs = model.acts[1]
    loss = (outputs * loss_weights).sum()
    loss.backward()
    gradient = inputs.grad

    gate_values = lifted[..., layer.u].permute(1, 0)
    spline_bases = B_batch(
        x=gate_values,
        grid=layer.grid,
        k=layer.k,
        extend=True,
        device="cpu",
    ).permute(2, 0, 1)
    gate_factors = torch.cat(
        (
            spline_bases.permute(0, 2, 1),
            layer.base_fun(gate_values).permute(1, 0).unsqueeze(1),
        ),
        dim=1,
    )[..., layer.indices]
    basis_activations = torch.einsum("bki,bi->bki", gate_factors, lifted)

    lift_projected = model.Pw0(model.lift.weight.reshape(-1)).reshape(
        model.lift.weight.shape
    )
    lift_bias_projected = model.Pb0 @ model.lift.bias
    layer_projected = layer.weight_proj()
    layer_bias_projected = layer.Pb @ layer.linear.bias

    arrays = {
        "author_commit": np.array(PINNED_COMMIT),
        "torch_version": np.array(torch.__version__),
        "input_pairs": np.array(2, np.int64),
        "output_pairs": np.array(4, np.int64),
        "grid_size": np.array(3, np.int64),
        "spline_order": np.array(3, np.int64),
        "grid_eps": np.array(1.0, np.float32),
        "seed": np.array(17, np.int64),
        "inputs": input_array,
        "loss_weights": loss_weights.detach().numpy(),
        "loss_pre": loss.detach().numpy().copy(),
        "sgd_learning_rate": np.array(sgd_learning_rate, np.float32),
        "lift_weight_raw": model.lift.weight.detach().numpy().copy(),
        "lift_bias_raw": model.lift.bias.detach().numpy().copy(),
        "lift_weight_gradient_pre": model.lift.weight.grad.detach()
        .numpy()
        .copy(),
        "lift_bias_gradient_pre": model.lift.bias.grad.detach().numpy().copy(),
        "lift_weight_projected": lift_projected.detach().numpy().copy(),
        "lift_bias_projected": lift_bias_projected.detach().numpy().copy(),
        "layer_weight_raw_pre": layer.linear.weight.detach().numpy().copy(),
        "layer_bias_raw": layer.linear.bias.detach().numpy().copy(),
        "layer_weight_gradient_pre": layer.linear.weight.grad.detach()
        .numpy()
        .copy(),
        "layer_bias_gradient_pre": layer.linear.bias.grad.detach().numpy().copy(),
        "layer_weight_projected_pre": layer_projected.detach().numpy().copy(),
        "layer_bias_projected": layer_bias_projected.detach().numpy().copy(),
        "lift_bilinear_parameters": model.bi_w0.detach().numpy().copy(),
        "layer_bilinear_parameters": layer.bi_w.detach().numpy().copy(),
        "grid_pre": layer.grid.detach().numpy().copy(),
        "lifted": lifted.detach().numpy().copy(),
        "spline_bases": spline_bases.detach().numpy().copy(),
        "gate_factors": gate_factors.detach().numpy().copy(),
        "basis_activations": basis_activations.detach().numpy().copy(),
        "layer_outputs": layer_outputs.detach().numpy().copy(),
        "outputs_pre": outputs.detach().numpy().copy(),
        "input_gradient_pre": gradient.detach().numpy().copy(),
    }

    optimizer.step()
    outputs_post_sgd = model(torch.tensor(input_array))
    arrays.update(
        {
            "lift_weight_raw_post_sgd": model.lift.weight.detach()
            .numpy()
            .copy(),
            "lift_bias_raw_post_sgd": model.lift.bias.detach().numpy().copy(),
            "layer_weight_raw_post_sgd": layer.linear.weight.detach()
            .numpy()
            .copy(),
            "layer_bias_raw_post_sgd": layer.linear.bias.detach().numpy().copy(),
            "outputs_post_sgd": outputs_post_sgd.detach().numpy().copy(),
        }
    )

    model.load_state_dict(initial_state)
    model.update_grid_from_samples(torch.tensor(input_array))
    updated_inputs = torch.tensor(input_array, requires_grad=True)
    updated_outputs = model(updated_inputs)
    updated_gradient = torch.autograd.grad(
        (updated_outputs * loss_weights).sum(), updated_inputs
    )[0]
    arrays.update(
        {
            "grid_post_official": layer.grid.detach().numpy().copy(),
            "layer_weight_raw_post_official": layer.linear.weight.detach()
            .numpy()
            .copy(),
            "layer_weight_projected_post_official": layer.weight_proj()
            .detach()
            .numpy()
            .copy(),
            "outputs_post_official": updated_outputs.detach().numpy().copy(),
            "input_gradient_post_official": updated_gradient.detach()
            .numpy()
            .copy(),
        }
    )
    np.savez(output_path, **arrays)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("author_checkout", type=Path)
    parser.add_argument("output_npz", type=Path)
    arguments = parser.parse_args()
    export_fixture(arguments.author_checkout, arguments.output_npz)


if __name__ == "__main__":
    main()
