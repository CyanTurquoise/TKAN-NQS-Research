"""Two-GPU process-isolated transfer controller without recovery machinery."""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from protocol import full_protocol, smoke_protocol


ROOT = Path(__file__).resolve().parent
STAGE_RUNNER = ROOT / "run_stage.py"


def stage_command(config, arm, seed, lattice, stage_output, checkpoint, previous):
    command = [
        sys.executable,
        "-B",
        str(STAGE_RUNNER),
        "--arm",
        arm,
        "--seed",
        str(seed),
        "--lattice-size",
        str(lattice),
        "--steps",
        str(config["stage_steps"][lattice]),
        "--units",
        str(config["units"]),
        "--adapter-hidden",
        str(config["adapter_hidden"]),
        "--residual-init",
        str(config["residual_init"]),
        "--samples",
        str(config["samples"]),
        "--energy-sample-chunk",
        str(config["samples"] // config["num_energy_chunks"]),
        "--bond-chunk",
        str(config["bond_chunk"]),
        "--learning-rate",
        str(config["transfer_learning_rate"]),
        "--eval-samples",
        str(config["eval_samples"]),
        "--eval-chunk",
        str(config["eval_chunks"][lattice]),
        "--print-every",
        str(config["print_every"]),
        "--stage-output",
        str(stage_output),
        "--checkpoint-prefix",
        str(checkpoint),
    ]
    if previous:
        command.extend(("--previous-checkpoint", previous))
    return command


def run_worker(output, config, gpu, arms):
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment["MPLCONFIGDIR"] = "/tmp/matplotlib"
    environment["PYTHONUNBUFFERED"] = "1"
    log_path = output / "logs" / f"gpu{gpu}.log"

    with log_path.open("w") as log:
        for arm in arms:
            for seed in config["seeds"]:
                previous = ""
                for lattice in config["sizes"]:
                    stage_output = (
                        output / "stages" / arm / f"seed_{seed}" / f"L{lattice}"
                    )
                    checkpoint = (
                        output
                        / "checkpoints"
                        / arm
                        / f"seed_{seed}"
                        / f"L{lattice}"
                        / "model"
                    )
                    print(
                        f"WORKER gpu={gpu} arm={arm} seed={seed} L={lattice}",
                        file=log,
                        flush=True,
                    )
                    subprocess.run(
                        stage_command(
                            config,
                            arm,
                            seed,
                            lattice,
                            stage_output,
                            checkpoint,
                            previous,
                        ),
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                    previous = str(checkpoint)


def collect_results(output, config):
    rows = []
    for path in output.glob("stages/*/seed_*/L*/stage_result.json"):
        with path.open() as handle:
            rows.append(json.load(handle))
    arm_order = {arm: index for index, arm in enumerate(config["arms"])}
    lattice_order = {
        lattice: index for index, lattice in enumerate(config["sizes"])
    }
    rows.sort(
        key=lambda row: (
            arm_order[row["arm"]],
            row["seed"],
            lattice_order[row["lattice_size"]],
        )
    )
    return rows


def write_results(output, config, rows):
    with (output / "all_evaluations.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (output / "all_evaluations.json").open("w") as handle:
        json.dump(rows, handle, indent=2)

    lines = [
        "# parityAffect transfer summary",
        "",
        "Complex periodic AF-Heisenberg; H=128 in the full run; Marshall, U(1), "
        "and C4v constraints are disabled.",
        "",
        "| arm | L | seeds | mean energy/site | std across seeds | parameters |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in config["arms"]:
        for lattice in config["sizes"]:
            group = [
                row
                for row in rows
                if row["arm"] == arm and row["lattice_size"] == lattice
            ]
            energies = [row["energy_per_site"] for row in group]
            spread = statistics.stdev(energies) if len(energies) > 1 else 0.0
            lines.append(
                f"| {arm} | {lattice} | {len(group)} | "
                f"{statistics.mean(energies):.8f} | {spread:.8f} | "
                f"{group[0]['parameters']} |"
            )
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    with (output / "complete.json").open("w") as handle:
        json.dump({"completed_stages": len(rows)}, handle, indent=2)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config = smoke_protocol() if args.smoke else full_protocol()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "logs").mkdir(parents=True, exist_ok=True)
    with (args.output / "protocol.json").open("w") as handle:
        json.dump(config, handle, indent=2)

    print(f"TRANSFER_START output={args.output}", flush=True)
    assignments = {
        int(gpu): tuple(arms) for gpu, arms in config["gpu_arms"].items()
    }
    with ThreadPoolExecutor(max_workers=len(assignments)) as pool:
        futures = [
            pool.submit(run_worker, args.output, config, gpu, arms)
            for gpu, arms in assignments.items()
        ]
        for future in futures:
            future.result()

    rows = collect_results(args.output, config)
    write_results(args.output, config, rows)
    print(f"TRANSFER_DONE stages={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
