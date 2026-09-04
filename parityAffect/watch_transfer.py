"""Report transfer progress locally and through the former QQ mail path."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path


DEFAULT_SENDER = "PRIVATE_SENDER_EMAIL"
DEFAULT_RECIPIENT = "PRIVATE_RECIPIENT_EMAIL"
DEFAULT_MUTT_CONFIG = Path("/path/to/private-mutt-config")
DEFAULT_FORMER_RESULTS_ROOT = Path(
    "/path/to/HeisenbergRNN/Square/"
    "CodexRNNMoE_AFHeisenberg_P10_H128_NeelAblation_OneThird_FromL6_"
    "ProcessIsolated/results/raw/20260729_042501"
)
FORMER_MODEL_TO_ARM = {
    "P10_H128_NEEL": "neel",
    "P10_H128_NO_NEEL": "zero",
}
FATAL_PATTERN = (
    "Traceback|ResourceExhausted|CUDA_ERROR_OUT_OF_MEMORY|NaN detected|"
    "Killed process|Segmentation fault|Out of memory|CalledProcessError"
)


def load_former_evaluations(root):
    evaluations = {}
    for path in sorted(root.glob("worker_*/afh_p10_h128_neel_ablation_results.csv")):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                arm = FORMER_MODEL_TO_ARM[row["model"]]
                key = (arm, int(row["seed"]), int(row["L"]))
                evaluations[key] = float(row["eval_energy_per_site_mean"])
    return evaluations


def matched_former_comparisons(rows, former_evaluations):
    comparisons = []
    for row in rows:
        key = (row["arm"], int(row["seed"]), int(row["lattice_size"]))
        if key in former_evaluations:
            current = float(row["energy_per_site"])
            former = former_evaluations[key]
            comparisons.append(
                {
                    "arm": key[0],
                    "seed": key[1],
                    "lattice_size": key[2],
                    "current": current,
                    "former": former,
                    "delta": current - former,
                }
            )
    return comparisons


def command_output(command):
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
    ).stdout.strip()


def progress_line(path):
    lines = command_output(
        (
            "rg",
            "^(WORKER|STAGE_START|step=|STAGE_DONE)",
            str(path),
        )
    ).splitlines()
    return lines[-1] if lines else "waiting for worker output"


def fatal_count(output):
    logs = [output / "orchestrator.log", *(output / "logs").glob("gpu*.log")]
    logs = [str(path) for path in logs if path.exists()]
    if not logs:
        return 0
    matches = command_output(("rg", "-n", "-i", FATAL_PATTERN, *logs))
    return len(matches.splitlines()) if matches else 0


def collect_state(output, config):
    result_paths = sorted(
        output.glob("stages/*/seed_*/L*/stage_result.json"),
        key=lambda path: path.stat().st_mtime,
    )
    rows = []
    for path in result_paths:
        with path.open() as handle:
            rows.append(json.load(handle))

    progress = {
        path.stem: progress_line(path)
        for path in sorted((output / "logs").glob("gpu*.log"))
    }
    total = len(config["arms"]) * len(config["seeds"]) * len(config["sizes"])
    errors = fatal_count(output)
    final = (output / "complete.json").exists()
    status = "COMPLETED" if final else ("RUNNING_WARNING" if errors else "RUNNING_NORMAL")
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "status": status,
        "completed": len(rows),
        "total": total,
        "rows": rows,
        "recent_rows": rows[-4:],
        "progress": progress,
        "fatal_count": errors,
        "energy_available": bool(rows) or any(
            "step=" in line for line in progress.values()
        ),
        "memory": command_output(("free", "-h")),
        "gpu": command_output(
            (
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader",
            )
        ),
        "final": final,
    }


def render_report(state, config, reason, former_evaluations):
    percent = 100.0 * state["completed"] / state["total"]
    comparisons = matched_former_comparisons(
        state["rows"],
        former_evaluations,
    )
    lines = [
        f"parityAffect H={config['units']} physics-feature transfer operational report",
        f"Reason: {reason}",
        f"Time: {state['time']}",
        "",
        f"Status: {state['status']}",
        f"Completed lattice stages: {state['completed']}/{state['total']} ({percent:.1f}%)",
        f"Fatal-pattern count: {state['fatal_count']}",
        "",
    ]
    for worker, progress in state["progress"].items():
        lines.append(f"{worker}: {progress}")
    if not state["progress"]:
        lines.append("Workers: waiting for stage logs")

    lines.extend(("", "Latest completed evaluations:"))
    if state["recent_rows"]:
        for row in state["recent_rows"]:
            lines.append(
                f"arm={row['arm']} seed={row['seed']} L={row['lattice_size']} "
                f"train_E/site={row['final_train_energy_per_site']:.8f} "
                f"eval_E/site={row['energy_per_site']:.8f}"
            )
    else:
        lines.append("none")

    lines.extend(("", "Comparison with former test:"))
    if comparisons:
        mean_delta = sum(row["delta"] for row in comparisons) / len(comparisons)
        lower_count = sum(row["delta"] < 0.0 for row in comparisons)
        lines.append(
            f"Exact completed matches: {len(comparisons)}; "
            f"mean delta(current-former)={mean_delta:+.8f}; "
            f"current lower in {lower_count}/{len(comparisons)}."
        )
        for row in comparisons[-4:]:
            lines.append(
                f"arm={row['arm']} seed={row['seed']} L={row['lattice_size']} "
                f"current={row['current']:.8f} former={row['former']:.8f} "
                f"delta={row['delta']:+.8f}"
            )
    else:
        lines.append("No exact completed arm/seed/L evaluation match yet.")
    lines.extend(
        (
            "A negative delta means the current energy is lower. Former references "
            "cover neel/zero, seed 101, L6-L20; baseline and stripe have no former "
            "counterpart.",
            "This comparison is descriptive: the current three-feature adapter has "
            "235,697 parameters, while the former feature adapter has 237,087.",
        )
    )

    lines.extend(
        (
            "",
            "Host RAM:",
            state["memory"],
            "",
            "GPUs (index, memory used, memory total, utilization, temperature):",
            state["gpu"] or "unavailable",
            "",
            f"Arms: {', '.join(config['arms'])}",
            f"Seeds: {', '.join(str(seed) for seed in config['seeds'])}",
            f"Lattice path: {', '.join(str(size) for size in config['sizes'])}",
            f"Samples/update: {config['samples']}",
            f"Energy chunks/update: {config['num_energy_chunks']}",
            f"Transfer learning rate: {config['transfer_learning_rate']}",
            f"Evaluation samples/lattice: {config['eval_samples']}",
            "Physics: periodic AF Heisenberg J1=1 J2=0; complex wavefunction; "
            "Marshall off; U(1) off; C4v off.",
            "",
            "This report excludes filesystem paths, checkpoint names, raw logs, "
            "and sampled spin configurations.",
        )
    )
    return "\n".join(lines) + "\n"


def send_email(subject, body, sender, recipient, mutt_config):
    result = subprocess.run(
        (
            "mutt",
            "-F",
            str(mutt_config),
            "-e",
            f"set from={sender}",
            "-e",
            "set use_from=yes",
            "-s",
            subject,
            "--",
            recipient,
        ),
        input=body,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def notification_reason(
    state,
    now,
    last_sent,
    email_interval,
    first_energy_sent,
    last_status,
):
    if state["final"]:
        return "final transfer status"
    if last_sent == 0 or now - last_sent >= email_interval:
        return "scheduled operational and energy report"
    if not first_energy_sent and state["energy_available"]:
        return "first available training energy report"
    if last_status and state["status"] != last_status and state["status"] != "RUNNING_NORMAL":
        return "operational state change"
    return ""


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--email-interval", type=int, default=10_800)
    parser.add_argument("--sender", default=DEFAULT_SENDER)
    parser.add_argument("--recipient", default=DEFAULT_RECIPIENT)
    parser.add_argument("--mutt-config", type=Path, default=DEFAULT_MUTT_CONFIG)
    parser.add_argument(
        "--former-results-root",
        type=Path,
        default=DEFAULT_FORMER_RESULTS_ROOT,
    )
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    protocol_path = args.output / "protocol.json"
    while not protocol_path.exists():
        time.sleep(1)
    with protocol_path.open() as handle:
        config = json.load(handle)
    former_evaluations = load_former_evaluations(args.former_results_root)

    if args.once:
        state = collect_state(args.output, config)
        print(
            render_report(
                state,
                config,
                "one-time local snapshot",
                former_evaluations,
            ),
            flush=True,
        )
        return

    last_sent = 0
    last_status = ""
    first_energy_sent = False
    while True:
        state = collect_state(args.output, config)
        local_report = render_report(
            state,
            config,
            "local watcher snapshot",
            former_evaluations,
        )
        print(local_report, flush=True)
        (args.output / "watcher.status").write_text(
            f"{state['status']} progress={state['completed']}/{state['total']}\n"
        )

        if args.local_only:
            if state["final"]:
                break
        else:
            now = int(time.time())
            reason = notification_reason(
                state,
                now,
                last_sent,
                args.email_interval,
                first_energy_sent,
                last_status,
            )
            if reason:
                body = render_report(state, config, reason, former_evaluations)
                subject = (
                    f"[parityAffect H{config['units']} Transfer] {state['status']} - "
                    f"{state['completed']}/{state['total']} stages"
                )
                (args.output / "watcher_last_report.txt").write_text(body)
                sent = send_email(
                    subject,
                    body,
                    args.sender,
                    args.recipient,
                    args.mutt_config,
                )
                print(
                    f"EMAIL {'SENT' if sent else 'FAILED'} reason={reason} "
                    f"recipient={args.recipient}",
                    flush=True,
                )
                if sent:
                    last_sent = now
                    first_energy_sent = first_energy_sent or state["energy_available"]
                    if state["final"]:
                        break

        last_status = state["status"]
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
