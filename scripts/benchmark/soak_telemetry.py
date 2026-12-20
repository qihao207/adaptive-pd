#!/usr/bin/env python3
"""Periodic telemetry sampler for 30-minute soak test (every 5s)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.request


METRIC_KEYS = (
    "vllm:kv_cache_usage_perc",
    "vllm:gpu_cache_usage_perc",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
)


def fetch_json(url: str, admin_key: str) -> dict:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {admin_key}"})
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        return {"error": str(exc)}


def fetch_vllm_metrics(port: int) -> dict:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=2.5) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            for key in METRIC_KEYS:
                if line.startswith(key):
                    parts = line.rsplit(" ", 1)
                    if len(parts) == 2:
                        try:
                            out[key] = float(parts[1])
                        except ValueError:
                            pass
                    break
    except Exception as exc:
        out["error"] = str(exc)  # type: ignore[assignment]
    return out


def fetch_gpus() -> list[dict]:
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        )
        gpus = []
        for line in raw.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                gpus.append({
                    "gpu": int(parts[0]),
                    "mem_mib": float(parts[1]),
                    "mem_total_mib": float(parts[2]),
                    "util_pct": float(parts[3]),
                    "temp_c": float(parts[4]),
                    "power_w": float(parts[5]) if re.match(r"^[0-9.]+$", parts[5]) else None,
                })
        return gpus
    except Exception as exc:
        return [{"error": str(exc)}]


def fetch_process_rss() -> dict[str, int]:
    """Return RSS in KiB keyed by role for vLLM/proxy/gateway processes."""
    rss: dict[str, int] = {}
    try:
        raw = subprocess.check_output(["ps", "-eo", "pid,rss,args"], text=True, timeout=3)
        for line in raw.splitlines()[1:]:
            parts = line.strip().split(None, 2)
            if len(parts) < 3:
                continue
            pid, rss_kib, args = parts[0], int(parts[1]), parts[2]
            if "adaptive_gateway.py" in args:
                rss["gateway"] = rss_kib
            elif "comprehensive_proxy.py" in args:
                rss["proxy"] = rss_kib
            elif "vllm.entrypoints.cli.main" in args:
                m = re.search(r"--port\s+(\d+)", args)
                tag = f"vllm_{m.group(1)}" if m else f"vllm_{pid}"
                rss[tag] = rss_kib
            elif "VLLM::EngineCore" in args or "EngineCore" in args:
                rss[f"engine_{pid}"] = rss_kib
    except Exception:
        pass
    return rss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--admin-key", type=Path, required=True)
    ap.add_argument("--interval", type=float, default=5.0)
    args = ap.parse_args()

    admin_key = args.admin_key.read_text(encoding="utf-8").strip()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    with args.out.open("a", encoding="utf-8") as fh:
        while True:
            t_loop = time.monotonic()
            gw = fetch_json("http://127.0.0.1:10000/adaptive/status", admin_key)
            px = fetch_json("http://127.0.0.1:10001/status", admin_key)
            kv_idx = (px.get("kv_index") or {}) if isinstance(px, dict) else {}
            mig = (px.get("migration") or {}) if isinstance(px, dict) else {}
            stats = (px.get("stats") or {}) if isinstance(px, dict) else {}

            rec = {
                "ts": round(time.time(), 2),
                "elapsed_s": round(t_loop - t0, 1),
                "gpus": fetch_gpus(),
                "rss_kib": fetch_process_rss(),
                "vllm": {
                    "8100": fetch_vllm_metrics(8100),
                    "8200": fetch_vllm_metrics(8200),
                    "8201": fetch_vllm_metrics(8201),
                },
                "gateway": {
                    "topology": gw.get("topology"),
                    "switches": len(gw.get("switch_history") or []),
                    "inflight": gw.get("inflight"),
                    "queued": gw.get("queued"),
                    "gateway_502": gw.get("gateway_502"),
                    "gateway_retries": gw.get("gateway_retries"),
                    "last_prefill_queue_ms": gw.get("last_prefill_queue_ms"),
                } if isinstance(gw, dict) else {},
                "proxy": {
                    "config": px.get("config"),
                    "epoch": px.get("topology_epoch"),
                    "migration_active": mig.get("active"),
                    "kv_index_blocks": {k: v.get("blocks") for k, v in (kv_idx.get("nodes") or {}).items()} if isinstance(kv_idx.get("nodes"), dict) else {},
                    "kv_index_gaps": kv_idx.get("sequence_gaps"),
                    "kv_index_evict_guard": kv_idx.get("eviction_guard_skips"),
                    "backend_502": stats.get("backend_502"),
                    "backend_retries": stats.get("backend_retries"),
                } if isinstance(px, dict) else {},
            }
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            fh.flush()
            dt = time.monotonic() - t_loop
            time.sleep(max(0.5, args.interval - dt))


if __name__ == "__main__":
    main()

