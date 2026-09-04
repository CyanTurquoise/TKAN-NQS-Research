"""Runner-facing model registry for the boundary-hidden arm."""

from boundary_hidden_model import build_model as _build_model


ARM_SCALES = {"main_vertical_boundary_hidden": 0.12}


def build_model(arm_id, lattice_size=10, units=128, seed=101):
    if arm_id != "main_vertical_boundary_hidden":
        raise KeyError(arm_id)
    return _build_model(lattice_size, units, seed)
