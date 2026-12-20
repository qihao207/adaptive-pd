#!/usr/bin/env python3
"""Replace GPU2's P/D role while retaining GPU0, GPU1 and the proxy."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
PORT = {"1P_2D": 8201, "2P_1D": 8101}
NAME = {"1P_2D": "decode2", "2P_1D": "prefill2"}


def http(path, key=None, body=None, timeout=2):
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        "http://127.0.0.1:10001" + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def read_pids(path):
    if not path.is_file():
        raise RuntimeError(f"PID file missing: {path}")
    result = []
    for line in path.read_text().splitlines():
        pid, name = line.split(maxsplit=1)
        result.append((int(pid), name))
    return result


def owned_process(pid, port):
    cmdline = Path(f"/proc/{pid}/cmdline")
    if not cmdline.is_file():
        return False
    args = cmdline.read_bytes().replace(b"\0", b" ").decode(errors="replace")
    return ("vllm.entrypoints.cli.main serve" in args
            and f"--port {port}" in args and os.getpgid(pid) == pid)


def gpu2_free(util):
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,memory.total",
         "--format=csv,noheader,nounits"], text=True).splitlines()
    free, total = (int(value.strip()) for value in rows[2].split(","))
    return free >= total * util + 2048


def wait_stopped(port, util, seconds=90):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1)
            listening = True
        except (urllib.error.URLError, TimeoutError):
            listening = False
        if not listening and gpu2_free(util):
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU2 port {port} or memory did not release")


def launch(topology, util, model, max_len):
    name = NAME[topology]
    port = PORT[topology]
    role = "kv_consumer" if topology == "1P_2D" else "kv_producer"
    buffer_size = 10000000000 if topology == "1P_2D" else 1000000000
    config = {"kv_connector": "P2pNcclConnector", "kv_role": role,
              "kv_buffer_size": buffer_size, "kv_port": 14581,
              "kv_connector_extra_config": {
                  "proxy_ip": "127.0.0.1", "proxy_port": "30001",
                  "http_port": str(port), "send_type": "PUT_ASYNC"}}
    command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model,
               "--host", "127.0.0.1", "--port", str(port),
               "--served-model-name", os.environ.get("PPD_SERVED_MODEL_NAME", model),
               "--max-model-len", str(max_len), "--gpu-memory-utilization", str(util),
               "--trust-remote-code", "--disable-log-requests", "--enable-prefix-caching"]
    if topology == "1P_2D":
        command.append("--enable-prompt-tokens-details")
    command += ["--kv-transfer-config", json.dumps(config, separators=(",", ":"))]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="2", VLLM_HOST_IP="127.0.0.1",
               VLLM_PORT="31200", NCCL_P2P_DISABLE="0", NCCL_SHM_DISABLE="0")
    if topology == "1P_2D":
        env["VLLM_LOGGING_LEVEL"] = os.environ.get("C_D_LOG_LEVEL", "INFO")
    log_dir = ROOT / "logs" / topology
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / f"{name}.log").open("ab") as log:
        process = subprocess.Popen(command, env=env, cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    print(f"started GPU2 {name} pid={process.pid}", flush=True)
    return process


def wait_ready(process, port, seconds=240):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"GPU2 process exited {process.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(1)
    raise RuntimeError(f"GPU2 port {port} did not become ready")


def commit_proxy(old, target, key, seconds=20):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            result = http("/adaptive/config", key, {"old": old, "target": target})
            if result.get("config") == target:
                return
        except urllib.error.HTTPError as exc:
            if exc.code != 409:
                raise
        time.sleep(1)
    raise RuntimeError(f"GPU2 did not register as {target}")


def write_pids(old_path, target_path, entries, new_pid, target):
    if target_path.exists():
        raise RuntimeError(f"Target PID file already exists: {target_path}")
    filtered = [(pid, name) for pid, name in entries if name not in NAME.values()]
    filtered.append((new_pid, NAME[target]))
    temporary = target_path.with_suffix(".tmp")
    temporary.write_text("".join(f"{pid} {name}\n" for pid, name in filtered))
    temporary.replace(target_path)
    old_path.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=tuple(PORT))
    args = parser.parse_args()
    key = (ROOT / ".secrets" / "1P_2D_admin.key").read_text().strip()
    old = http("/status", key)["config"]
    target = args.target
    if old == target:
        print(f"Already {target}")
        return
    if old not in PORT:
        raise RuntimeError(f"Unsupported current topology: {old}")
    if os.environ.get("PPD_WEIGHT_QUANTIZATION", "none") != "none" or os.environ.get("PPD_SPEC_EAGLE_MODEL"):
        raise RuntimeError("Hot switch supports the unquantized, non-speculative topology only")
    util = float(os.environ.get("ADAPTIVE_GPU_MEMORY_UTILIZATION", "0.50"))
    model = os.environ.get("MODEL_PATH", "meta-llama/Llama-3.1-8B")
    max_len = int(os.environ.get("MAX_MODEL_LEN", "8192"))
    old_path = ROOT / "logs" / old / "pids"
    target_path = ROOT / "logs" / target / "pids"
    entries = read_pids(old_path)
    matches = [(pid, name) for pid, name in entries if name == NAME[old]]
    if len(matches) != 1 or not owned_process(matches[0][0], PORT[old]):
        raise RuntimeError("GPU2 PID ownership check failed")
    if target_path.exists():
        raise RuntimeError(f"Target PID file already exists: {target_path}")
    started = time.monotonic()
    os.killpg(matches[0][0], signal.SIGTERM)
    wait_stopped(PORT[old], util)
    drained_at = time.monotonic()
    process = None
    committed = False
    try:
        process = launch(target, util, model, max_len)
        wait_ready(process, PORT[target])
        ready_at = time.monotonic()
        commit_proxy(old, target, key)
        committed = True
        for _ in range(20):
            try:
                if http("/ready").get("ready"):
                    break
            except (urllib.error.URLError, TimeoutError):
                pass
            time.sleep(1)
        else:
            raise RuntimeError("Proxy did not become ready after config update")
        write_pids(old_path, target_path, entries, process.pid, target)
        print(json.dumps({"old": old, "target": target,
                          "stop_s": round(drained_at - started, 2),
                          "gpu2_start_s": round(ready_at - drained_at, 2),
                          "total_s": round(time.monotonic() - started, 2)}), flush=True)
    except Exception:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            wait_stopped(PORT[target], util)
        recovery = launch(old, util, model, max_len)
        wait_ready(recovery, PORT[old])
        if committed:
            commit_proxy(target, old, key)
        # Keep the original PID file usable for normal shutdown.
        filtered = [(pid, name) for pid, name in entries if name != NAME[old]]
        filtered.append((recovery.pid, NAME[old]))
        old_path.write_text("".join(f"{pid} {name}\n" for pid, name in filtered))
        raise


if __name__ == "__main__":
    main()
