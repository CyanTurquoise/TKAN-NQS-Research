import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import watch_transfer
from model import PeriodicRNN
from physics import HeisenbergHamiltonian
from protocol import full_protocol, l6_learning_rate
from train import make_train_step


def test_h128_parameter_counts_and_shared_backbone_initialization():
    baseline = PeriodicRNN(2, arm="baseline", units=128, seed=101)
    zero = PeriodicRNN(2, arm="zero", units=128, seed=101)
    neel = PeriodicRNN(2, arm="neel", units=128, seed=101)
    stripe = PeriodicRNN(2, arm="stripe", units=128, seed=101)

    assert baseline.parameter_count == 199_428
    assert zero.parameter_count == neel.parameter_count == stripe.parameter_count == 235_697
    for reference, candidate in zip(
        baseline.rnn.trainable_variables
        + baseline.readout.trainable_variables
        + baseline.phase_readout.trainable_variables,
        neel.rnn.trainable_variables
        + neel.readout.trainable_variables
        + neel.phase_readout.trainable_variables,
    ):
        np.testing.assert_allclose(reference.numpy(), candidate.numpy())


def test_feature_masks():
    neel = PeriodicRNN(2, arm="neel", units=4)
    stripe = PeriodicRNN(2, arm="stripe", units=4)
    np.testing.assert_array_equal(neel.physics_features(1, 0, 1), [[-1.0, 0.0, 0.0]])
    np.testing.assert_array_equal(stripe.physics_features(1, 0, 1), [[0.0, -1.0, 1.0]])


def test_all_arms_sample_and_score_finite_complex_states_without_u1():
    for arm in ("baseline", "zero", "neel", "stripe"):
        model = PeriodicRNN(2, arm=arm, units=4, adapter_hidden=5, seed=7)
        samples = model.sample(32)
        log_probabilities, log_amplitudes = model.log_probsamps(samples)
        assert samples.shape == (32, 4)
        assert np.any(tf.reduce_sum(samples, axis=1).numpy() != 2.0)
        assert np.all(np.isfinite(log_probabilities.numpy()))
        assert np.all(np.isfinite(log_amplitudes.numpy()))
        assert np.any(np.abs(np.imag(log_amplitudes.numpy())) > 1e-6)


def test_local_energy_and_one_training_step_are_finite():
    model = PeriodicRNN(2, arm="neel", units=4, adapter_hidden=5, seed=11)
    hamiltonian = HeisenbergHamiltonian(2, bond_chunk=4)
    samples = model.sample(4)
    _, log_amplitudes = model.log_probsamps(samples)
    energies = hamiltonian(model, samples, log_amplitudes)
    assert np.all(np.isfinite(energies.numpy()))

    optimizer = tf.keras.optimizers.Adam(5e-5)
    phase_before = [variable.numpy().copy() for variable in model.phase_readout.trainable_variables]
    train_step = make_train_step(
        model,
        hamiltonian,
        optimizer,
        samples_per_step=4,
        energy_sample_chunk=2,
    )
    values = train_step()
    assert all(np.all(np.isfinite(value.numpy())) for value in values)
    assert any(
        np.any(before != after.numpy())
        for before, after in zip(phase_before, model.phase_readout.trainable_variables)
    )


def test_full_transfer_protocol_matches_the_former_test():
    config = full_protocol()
    assert config["seeds"] == [101, 102, 103, 104, 105]
    assert config["sizes"] == [6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32]
    assert config["stage_steps"][6] == 137_333
    assert config["stage_steps"][32] == 2_869
    assert config["units"] == 128
    assert config["adapter_hidden"] == 139
    assert config["samples"] == 100
    assert config["num_energy_chunks"] == 50
    assert config["transfer_learning_rate"] == 5e-5
    assert config["eval_samples"] == 10_000
    assert config["apply_ms"] is False
    assert config["use_complex"] is True
    assert config["h_symmetries"] is False
    assert config["l_symmetries"] is False
    assert l6_learning_rate(67_664) == 5e-4
    assert l6_learning_rate(67_665) == 5e-4
    assert np.isclose(l6_learning_rate(74_331), 2.5e-4)


def test_checkpoint_handoff_preserves_weights_across_lattice_sizes(tmp_path):
    source = PeriodicRNN(2, arm="neel", units=4, adapter_hidden=5, seed=11)
    for index, variable in enumerate(source.trainable_variables, start=1):
        variable.assign(tf.ones_like(variable) * (index / 100.0))

    checkpoint_dir = tmp_path / "L2"
    checkpoint_dir.mkdir()
    checkpoint = tf.train.Checkpoint(model=source).write(
        str(checkpoint_dir / "model")
    )

    target = PeriodicRNN(4, arm="neel", units=4, adapter_hidden=5, seed=99)
    tf.train.Checkpoint(model=target).restore(checkpoint)

    assert target.L == 4
    for expected, restored in zip(
        source.trainable_variables,
        target.trainable_variables,
    ):
        np.testing.assert_allclose(expected.numpy(), restored.numpy())


def test_watcher_email_uses_former_qq_route(monkeypatch):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(watch_transfer.subprocess, "run", fake_run)
    sent = watch_transfer.send_email(
        "test subject",
        "test body",
        watch_transfer.DEFAULT_SENDER,
        watch_transfer.DEFAULT_RECIPIENT,
        watch_transfer.DEFAULT_MUTT_CONFIG,
    )

    assert sent is True
    assert captured["command"][0] == "mutt"
    assert any("PRIVATE_SENDER_EMAIL" in item for item in captured["command"])
    assert captured["command"][-1] == "PRIVATE_RECIPIENT_EMAIL"
    assert captured["kwargs"]["input"] == "test body"


def test_watcher_notification_triggers_match_the_former_test():
    state = {
        "final": False,
        "energy_available": False,
        "status": "RUNNING_NORMAL",
    }
    assert watch_transfer.notification_reason(
        state, 100, 0, 10_800, False, ""
    ) == "scheduled operational and energy report"

    state["energy_available"] = True
    assert watch_transfer.notification_reason(
        state, 200, 100, 10_800, False, "RUNNING_NORMAL"
    ) == "first available training energy report"

    state["status"] = "RUNNING_WARNING"
    assert watch_transfer.notification_reason(
        state, 300, 200, 10_800, True, "RUNNING_NORMAL"
    ) == "operational state change"

    state["final"] = True
    state["status"] = "COMPLETED"
    assert watch_transfer.notification_reason(
        state, 400, 300, 10_800, True, "RUNNING_WARNING"
    ) == "final transfer status"


def test_watcher_reports_exact_former_comparison(tmp_path):
    worker = tmp_path / "worker_neel_gpu0"
    worker.mkdir()
    (worker / "afh_p10_h128_neel_ablation_results.csv").write_text(
        "model,seed,L,eval_energy_per_site_mean\n"
        "P10_H128_NEEL,101,6,-0.6783903617435033\n"
    )
    former = watch_transfer.load_former_evaluations(tmp_path)
    state = {
        "time": "2026-08-04 21:00:00 CST",
        "status": "RUNNING_NORMAL",
        "completed": 1,
        "total": 220,
        "rows": [
            {
                "arm": "neel",
                "seed": 101,
                "lattice_size": 6,
                "final_train_energy_per_site": -0.6785,
                "energy_per_site": -0.6784903617435033,
            }
        ],
        "recent_rows": [],
        "progress": {},
        "fatal_count": 0,
        "energy_available": True,
        "memory": "RAM snapshot",
        "gpu": "GPU snapshot",
        "final": False,
    }
    config = full_protocol()
    report = watch_transfer.render_report(
        state,
        config,
        "scheduled operational and energy report",
        former,
    )

    assert former[("neel", 101, 6)] == -0.6783903617435033
    assert "Exact completed matches: 1" in report
    assert "delta=-0.00010000" in report
    assert "A negative delta means the current energy is lower" in report
