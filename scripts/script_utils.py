import itertools
import logging
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml
import shlex
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


class Logger(logging.Logger):
    def __init__(self, name="ws"):
        super().__init__(name, level=logging.INFO)
        self.propagate = False

        self.formatter = logging.Formatter("%(asctime)s - %(message)s")

        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(self.formatter)
        self.addHandler(handler)

    def add_log_path(self, log_path):
        handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        handler.setLevel(logging.INFO)
        handler.setFormatter(self.formatter)

        self.addHandler(handler)


def run_task(script, server, dataset, params=None, save_log=False, save_done=False):
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    server_configs = config["server_configs"]
    if server not in server_configs:
        print(f"Unknown server: {server}", file=sys.stderr)
        raise SystemExit(1)

    server_config = server_configs[server]
    results_path = server_config["results_path"]
    dataset_path = server_config["dataset_path"]
    setup = server_config["setup"]

    params = {
        "results_path": results_path,
        "dataset_path": dataset_path,
        "dataset": dataset,
        "type": script.rsplit(".")[0],
        **(params or {}),
    }

    params["method"] = params.get("method") or script.rsplit(".")[-1]

    python_args = ["-u", "-m", script]
    for key, value in params.items():
        python_args.extend([f"--{key}", str(value)])

    if setup:
        cmd = [
            "bash", "-c",
            f'set -eo pipefail\n{setup}\nexec python "$@"',
            "run_task",
            *python_args,
        ]
    else:
        cmd = [sys.executable, *python_args]

    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{PROJECT_ROOT}{os.pathsep}{pythonpath}"
        if pythonpath else str(PROJECT_ROOT)
    )

    # logging
    logger = Logger()
    prefix_path = Path(params["results_path"]) / dataset
    if save_log:
        log_path = prefix_path / "logs" / f"{params['method']}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add_log_path(log_path)

    params_text = "\n".join(f"  {key} = {value}" for key, value in params.items())
    logger.info("Experiment parameters\n%s", params_text)

    # record tasks already done
    done_file = prefix_path / "done.txt"
    task_key = f"{script} {params['method']}"
    try:
        done = set(done_file.read_text(encoding="utf-8").splitlines())
    except FileNotFoundError:
        done = set()

    if task_key in done and save_done:
        logger.info(f"Already done for {cmd[3:]!r}")
        return 0

    logger.info("Starting command\n  %s", shlex.join(cmd[3:]))

    with subprocess.Popen(
            cmd,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
    ) as process:
        for line in process.stdout:
            logger.info(line.rstrip("\r\n"))

        return_code = process.wait()

    if return_code == 0 and save_done:
        done_file.parent.mkdir(parents=True, exist_ok=True)
        with done_file.open("a", encoding="utf-8") as file:
            file.write(f"{task_key}\n")

    return return_code


def train_sweep(script_methods, server, dataset, max_jobs, grid):
    combinations = []
    for entry in script_methods:
        script, method = entry
        task_grid = {**grid, "method": [method]}

        combinations.extend(
            (script, dict(zip(task_grid, values)))
            for values in itertools.product(*task_grid.values())
        )

    print(f"Total experiments: {len(combinations)}----------------------")
    for i, (script, params) in enumerate(combinations, start=1):
        print(f"[{i}/{len(combinations)}] Script: {script!r} {params}", file=sys.stderr)
    print(f"Starting----------------------")

    failed = 0

    with ThreadPoolExecutor(max_workers=max_jobs) as executor:
        futures = [
            executor.submit(run_task, script, server, dataset,
                            params=params, save_log=True, save_done=True)
            for script, params in combinations
        ]

        for future in as_completed(futures):
            if future.result() != 0:
                failed += 1

    if failed:
        raise SystemExit(f"{failed} task(s) failed.")

    print("All tasks completed.")
