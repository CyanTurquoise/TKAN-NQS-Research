"""Watch one smoke worker and its assigned physical GPU."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path


FATAL_PATTERN = re.compile(
    r"Traceback|ResourceExhausted|CUDA_ERROR|NaN|Inf detected|Killed process|"
    r"Segmentation fault|Out of memory",
    re.IGNORECASE,
)


def command_output(command):
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
    ).stdout.strip()


def session_alive(session):
    return (
        subprocess.run(
            ("tmux", "has-session", "-t", session),
            capture_output=True,
        ).returncode
        == 0
    )


def log_state(path):
    if not path.exists():
        return [], 0
    lines = path.read_text(errors="replace").splitlines()
    progress = [
        line
        for line in lines
        if (
            "parameters=" in line
            or line.startswith("step=")
            or "PINN_" in line
            or "eval_E/site=" in line
        )
    ]
    fatal_count = sum(bool(FATAL_PATTERN.search(line)) for line in lines)
    return progress[-8:], fatal_count


def collect(args, stopped_count):
    live = session_alive(args.session)
    progress, fatal_count = log_state(args.run_log)
    completed = args.complete_file.exists()
    if live and fatal_count:
        status = "RUNNING_WARNING"
    elif live:
        status = "RUNNING"
    elif completed and fatal_count == 0:
        status = "COMPLETED"
    elif fatal_count:
        status = "FAILED"
    elif stopped_count < 2:
        status = "FINALIZING"
    else:
        status = "STOPPED_INCOMPLETE"
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "label": args.label,
        "physical_gpu": args.gpu,
        "session": args.session,
        "session_alive": live,
        "status": status,
        "fatal_count": fatal_count,
        "complete_file": str(args.complete_file),
        "complete_file_exists": completed,
        "progress": progress,
        "gpu": command_output(
            (
                "nvidia-smi",
                f"--id={args.gpu}",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader",
            )
        ),
        "compute_processes": command_output(
            (
                "nvidia-smi",
                f"--id={args.gpu}",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader",
            )
        ),
    }


def render(state):
    lines = [
        f"{state['label']} smoke watcher",
        f"Time: {state['time']}",
        f"Status: {state['status']}",
        f"Training session: {state['session']} alive={state['session_alive']}",
        f"Physical GPU: {state['physical_gpu']}",
        f"Fatal-pattern count: {state['fatal_count']}",
        f"Complete artifact: {state['complete_file']} "
        f"exists={state['complete_file_exists']}",
        "",
        "GPU:",
        state["gpu"] or "unavailable",
        "",
        "Compute processes:",
        state["compute_processes"] or "none",
        "",
        "Latest progress:",
        *(state["progress"] or ["waiting for worker output"]),
    ]
    return "\n".join(lines) + "\n"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--run-log", type=Path, required=True)
    parser.add_argument("--complete-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=5)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stopped_count = 0
    while True:
        state = collect(args, stopped_count)
        report = render(state)
        (args.output / "watcher_last_report.txt").write_text(report)
        with (args.output / "watcher.log").open("a") as handle:
            handle.write(report + "\n")
        with (args.output / "watcher_status.json").open("w") as handle:
            json.dump(state, handle, indent=2)
        print(report, flush=True)
        if state["status"] in ("COMPLETED", "FAILED", "STOPPED_INCOMPLETE"):
            break
        stopped_count = 0 if state["session_alive"] else stopped_count + 1
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
