"""Shared scientific schedule for the lean transfer experiment."""


ARMS = ("baseline", "zero", "neel", "stripe")
GPU_ARMS = {
    0: ("neel", "stripe"),
    1: ("zero", "baseline"),
}
INITIAL_SEEDS = (101, 102, 103, 104, 105)
FULL_SIZES = (6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32)
STAGE_STEPS = {
    6: 137_333,
    8: 84_346,
    10: 52_208,
    12: 32_715,
    14: 20_892,
    16: 13_721,
    18: 9_371,
    20: 6_733,
    24: 4_163,
    28: 3_217,
    32: 2_869,
}
EVALUATION_CHUNKS = {
    6: 20,
    8: 20,
    10: 20,
    12: 20,
    14: 20,
    16: 20,
    18: 20,
    20: 16,
    24: 8,
    28: 4,
    32: 2,
}

UNITS = 128
ADAPTER_HIDDEN = 139
RESIDUAL_INIT = 1e-3
TRAIN_SAMPLES = 100
NUM_ENERGY_CHUNKS = 50
BOND_CHUNK = 32
TRANSFER_LEARNING_RATE = 5e-5
EVALUATION_SAMPLES = 10_000
PRINT_EVERY = 100

L6_INITIAL_LEARNING_RATE = 5e-4
L6_DECAY_START = 67_665
L6_DECAY_HALF_RATE = 6_666


def l6_learning_rate(step):
    if step < L6_DECAY_START:
        return L6_INITIAL_LEARNING_RATE
    return L6_INITIAL_LEARNING_RATE / (
        1.0 + (step - L6_DECAY_START) / L6_DECAY_HALF_RATE
    )


def full_protocol():
    return {
        "hamiltonian": "AFHeisenberg",
        "j1": 1.0,
        "j2": 0.0,
        "boundary_condition": "periodic",
        "apply_ms": False,
        "use_complex": True,
        "h_symmetries": False,
        "l_symmetries": False,
        "early_stop": False,
        "arms": list(ARMS),
        "gpu_arms": {str(gpu): list(arms) for gpu, arms in GPU_ARMS.items()},
        "seeds": list(INITIAL_SEEDS),
        "sizes": list(FULL_SIZES),
        "stage_steps": dict(STAGE_STEPS),
        "units": UNITS,
        "adapter_hidden": ADAPTER_HIDDEN,
        "residual_init": RESIDUAL_INIT,
        "samples": TRAIN_SAMPLES,
        "num_energy_chunks": NUM_ENERGY_CHUNKS,
        "bond_chunk": BOND_CHUNK,
        "transfer_learning_rate": TRANSFER_LEARNING_RATE,
        "l6_initial_learning_rate": L6_INITIAL_LEARNING_RATE,
        "l6_decay_start": L6_DECAY_START,
        "l6_decay_half_rate": L6_DECAY_HALF_RATE,
        "eval_samples": EVALUATION_SAMPLES,
        "eval_chunks": dict(EVALUATION_CHUNKS),
        "print_every": PRINT_EVERY,
    }


def smoke_protocol():
    config = full_protocol()
    config.update(
        {
            "arms": ["neel", "zero"],
            "gpu_arms": {"0": ["neel"], "1": ["zero"]},
            "seeds": [991],
            "sizes": [6, 8],
            "stage_steps": {6: 1, 8: 1},
            "units": 2,
            "adapter_hidden": 3,
            "samples": 2,
            "num_energy_chunks": 1,
            "bond_chunk": 32,
            "eval_samples": 2,
            "eval_chunks": {6: 2, 8: 2},
            "print_every": 1,
        }
    )
    return config
