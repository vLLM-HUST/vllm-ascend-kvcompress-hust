"""Own three sequential service launches for a local plugin-toggle pair."""

import json
import os
import signal
import socket
import subprocess
import time
import urllib.request
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlparse

from scripts.benchmark.common.io import write

ROOT = Path(__file__).resolve().parents[3]


def live_group(group):
    members = []
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rpartition(")")[2].split()
            if fields[0] != "Z" and int(fields[2]) == group:
                members.append(int(path.parent.name))
        except (OSError, ValueError, IndexError):
            continue
    return members


class Service:
    def __init__(self, config, checked, output):
        self.config, self.checked, self.output = config, checked, Path(output)
        self.process = None
        self.launches = []
        self.arm = None

    def start(self, arm, label):
        address = urlparse(self.checked["base_url"])
        if address.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("managed services require a loopback base_url")
        try:
            with socket.create_connection((address.hostname, address.port or 80), 1):
                raise ValueError("service port is occupied; use a free local port")
        except OSError:
            pass
        command = [
            str(ROOT / "scripts/set_env.sh"),
            "run",
            arm,
            "--prefix",
            str(self.config["host_prefix"]),
            "--",
            "python",
            str(ROOT / "scripts/env/benchmark_host.py"),
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            self.config["model_path"],
            *self.config["server_args"],
        ]
        env = dict(os.environ, **self.config["server_env"])
        env["VLLM_ASCEND_KVCOMPRESS_CONFIG"] = self.checked["plugin_config"]
        started = time.monotonic()
        self.arm = arm
        entry = {
            "arm": arm,
            "label": label,
            "command": command,
            "server_env": self.config["server_env"],
            "plugin_config": self.checked["plugin_config"],
        }
        self.launches.append(entry)
        write(self.output / (label + "-launch.json"), entry)
        with (self.output / (label + "-server.log")).open("x") as stream:
            self.process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        while time.monotonic() - started < 900:
            if self.process.poll() is not None:
                raise RuntimeError("server exited before readiness: " + label)
            try:
                with urllib.request.urlopen(
                    self.checked["base_url"] + "/health", timeout=3
                ) as response:
                    if response.status == 200:
                        entry["startup_seconds"] = time.monotonic() - started
                        return
            except OSError:
                pass
            time.sleep(1)
        raise TimeoutError("service startup exceeded 900 seconds")

    def stop(self):
        if self.process is None:
            return
        group = self.process.pid
        with suppress(ProcessLookupError):
            os.killpg(group, signal.SIGTERM)
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)
            self.process.wait(timeout=15)
        # API exit can precede worker teardown. Do not overlap arm ownership.
        deadline = time.monotonic() + 60
        while live_group(group) and time.monotonic() < deadline:
            time.sleep(1)
        if live_group(group):
            with suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)
            deadline = time.monotonic() + 15
            while live_group(group) and time.monotonic() < deadline:
                time.sleep(1)
        if live_group(group):
            raise RuntimeError("owned workers did not exit")
        self.process = None
        self.arm = None

    def receipt(self):
        return json.loads(json.dumps(self.launches))
