#!/usr/bin/env python3
"""Three-phase I/O-ratio shifting benchmark for adaptive 1P_2D <-> 2P_1D evaluation.

Phases (default 30s each = 90s arrival stream):
  1. phase1_decode_heavy:  ShareGPT short prompts, max_tokens=384, R_eff ~ 0.35 (< 4.8)
  2. phase2_prefill_heavy: Qasper long contexts (2.4K-4.4K), max_tokens=128, R_eff ~ 14.2 (> 4.8)
  3. phase3_decode_heavy:  Return to ShareGPT short prompts, max_tokens=384, R_eff ~ 0.35 (< 4.8)
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import random
import time
from typing import Any

import aiohttp
import numpy as np


def _build_phase_workload(
    base_workload: Path,
    out_path: Path,
    *,
    phase_sec: float = 30.0,
    decode_conv_qps: float = 6.5,
    prefill_conv_qps: float = 6.5,
    decode_max_tokens: int = 384,
    prefill_max_tokens: int = 128,
    turns_per_conv: int = 2,
    seed: int = 20261213,
) -> None:
    src = json.loads(base_workload.read_text(encoding="utf-8"))
    short_pool = src["short"]
    long_pool = src["long"]
    rng = random.Random(seed)

    def _sample_arrivals(t0: float, dur: float, qps: float) -> list[float]:
        arr = []
        t = t0
        while True:
            t += rng.expovariate(qps)
            if t >= t0 + dur:
                break
            arr.append(round(t, 4))
        return arr

    phases_spec = [
        ("phase1_decode_heavy", 0.0, phase_sec, decode_conv_qps, "short", short_pool, decode_max_tokens),
        ("phase2_prefill_heavy", phase_sec, phase_sec, prefill_conv_qps, "long", long_pool, prefill_max_tokens),
        ("phase3_decode_heavy", 2.0 * phase_sec, phase_sec, decode_conv_qps, "short", short_pool, decode_max_tokens),
    ]

    conversations = []
    conv_idx = 0
    for phase_name, t0, dur, qps, kind, pool, max_toks in phases_spec:
        arrivals = _sample_arrivals(t0, dur, qps)
        for i, at_s in enumerate(arrivals):
            base = pool[(conv_idx + i) % len(pool)]
            # Add unique session prefix so distinct users never falsely share KV prefix.
            inputs = []
            for t_i in range(turns_per_conv):
                raw_in = base["inputs"][t_i % len(base["inputs"])]
                if t_i == 0:
                    raw_in = f"[User-{conv_idx:04d}] {raw_in}"
                inputs.append(raw_in)
            conversations.append({
                "id": f"{phase_name}-{conv_idx:04d}",
                "phase": phase_name,
                "kind": kind,
                "arrival_s": at_s,
                "max_tokens": max_toks,
                "inputs": inputs,
            })
            conv_idx += 1

    payload = {
        "seed": seed,
        "phase_sec": phase_sec,
        "decode_conv_qps": decode_conv_qps,
        "prefill_conv_qps": prefill_conv_qps,
        "decode_max_tokens": decode_max_tokens,
        "prefill_max_tokens": prefill_max_tokens,
        "turns_per_conv": turns_per_conv,
        "conversations": conversations,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    by_phase = {}
    for c in conversations:
        by_phase[c["phase"]] = by_phase.get(c["phase"], 0) + 1
    print(f"Wrote {len(conversations)} conversations ({len(conversations) * turns_per_conv} reqs) -> {out_path}")
    print("Per-phase conv counts:", by_phase)


def _pct(vals: list[float], q: float) -> float:
    return round(float(np.percentile(vals, q)), 2) if vals else 0.0


def _summarize_subset(reqs: list[dict], wall_s: float) -> dict:
    ok = [r for r in reqs if r["success"]]
    good = [r for r in ok if r["slo_pass"]]
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok]
    gaps = [r["chunk_gap_p99_ms"] for r in ok]
    total_out = sum(r["output_tokens"] for r in ok)
    total_prompt = sum(r["prompt_tokens"] for r in ok)
    s_v = sum(1 for r in ok if r["kind"] == "short" and r["ttft_ms"] > 500.0)
    l_v = sum(1 for r in ok if r["kind"] == "long" and r["ttft_ms"] > 3000.0)
    t_v = sum(1 for r in ok if r["tpot_ms"] > 30.0)
    topos: dict[str, int] = {}
    for r in ok:
        tp = r.get("topology") or "unknown"
        topos[tp] = topos.get(tp, 0) + 1
    return {
        "expected": len(reqs),
        "ok": len(ok),
        "slo_good": len(good),
        "slo_pct": round(100.0 * len(good) / max(1, len(reqs)), 2),
        "violations": {"short_ttft": s_v, "long_ttft": l_v, "tpot": t_v},
        "slo_goodput_rps": round(len(good) / max(0.01, wall_s), 3),
        "output_tokens_per_sec": round(total_out / max(0.01, wall_s), 1),
        "total_output_tokens": total_out,
        "total_prompt_tokens": total_prompt,
        "ttft_p50_ms": _pct(ttfts, 50),
        "ttft_p99_ms": _pct(ttfts, 99),
        "tpot_p50_ms": _pct(tpots, 50),
        "tpot_p99_ms": _pct(tpots, 99),
        "chunk_gap_p99_ms": _pct(gaps, 99),
        "topologies": topos,
    }


async def _run_conversation(
    session: aiohttp.ClientSession,
    conv: dict,
    *,
    t_origin: float,
    url: str,
    model: str,
    headers_base: dict[str, str],
    short_ttft_slo: float,
    long_ttft_slo: float,
    tpot_slo: float,
) -> list[dict]:
    wait_s = (t_origin + conv["arrival_s"]) - time.monotonic()
    if wait_s > 0:
        await asyncio.sleep(wait_s)

    records = []
    history = ""
    conv_id = conv["id"]
    kind = conv["kind"]
    max_tokens = int(conv["max_tokens"])
    ttft_slo = short_ttft_slo if kind == "short" else long_ttft_slo

    for turn_idx, user_text in enumerate(conv["inputs"], 1):
        prompt = f"{history}User: {user_text}\nAssistant:"
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        headers = {**headers_base, "X-Conversation-Id": conv_id}
        t_start = time.monotonic()
        first_tok_t: float | None = None
        last_tok_t: float | None = None
        gaps_ms: list[float] = []
        text_parts: list[str] = []
        prompt_tokens = 0
        comp_tokens = 0
        cached_tokens = 0
        topology = None
        status_code = 0
        err_msg = None
        ok = False

        try:
            async with session.post(url, json=payload, headers=headers) as resp:
                status_code = resp.status
                topology = resp.headers.get("X-PPD-Topology")
                if resp.status != 200:
                    err_msg = (await resp.text())[:200]
                else:
                    pending = ""
                    done = False
                    async for raw in resp.content.iter_any():
                        now = time.monotonic()
                        pending += raw.decode("utf-8", errors="replace")
                        while "\n" in pending:
                            line, pending = pending.split("\n", 1)
                            line = line.strip()
                            if not line.startswith("data: "):
                                continue
                            data_str = line[6:]
                            if data_str == "[DONE]":
                                done = True
                                continue
                            try:
                                obj = json.loads(data_str)
                            except ValueError:
                                continue
                            choices = obj.get("choices") or []
                            if choices:
                                txt = choices[0].get("text") or ""
                                if txt:
                                    text_parts.append(txt)
                                    if first_tok_t is None:
                                        first_tok_t = now
                                    else:
                                        assert last_tok_t is not None
                                        gaps_ms.append((now - last_tok_t) * 1000.0)
                                    last_tok_t = now
                            usage = obj.get("usage")
                            if isinstance(usage, dict):
                                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                                comp_tokens = int(usage.get("completion_tokens") or comp_tokens)
                                det = usage.get("prompt_tokens_details") or {}
                                if isinstance(det, dict) and det.get("cached_tokens") is not None:
                                    cached_tokens = int(det["cached_tokens"])
                    ok = done and first_tok_t is not None
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"

        t_end = time.monotonic()
        out_toks = comp_tokens if comp_tokens > 0 else len(text_parts)
        ttft_ms = ((first_tok_t - t_start) * 1000.0) if first_tok_t is not None else (t_end - t_start) * 1000.0
        if first_tok_t is not None and out_toks > 1:
            tpot_ms = ((t_end - first_tok_t) * 1000.0) / (out_toks - 1)
        else:
            tpot_ms = 0.0
        gap_p99 = _pct(gaps_ms, 99) if gaps_ms else 0.0
        slo_pass = ok and (ttft_ms <= ttft_slo) and (tpot_ms <= tpot_slo)

        records.append({
            "id": conv_id,
            "phase": conv["phase"],
            "kind": kind,
            "turn": turn_idx,
            "arrival_s": conv["arrival_s"],
            "started_s": round(t_start - t_origin, 3),
            "ended_s": round(t_end - t_origin, 3),
            "success": ok,
            "status": status_code,
            "error": err_msg,
            "topology": topology,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "output_tokens": out_toks,
            "ttft_ms": round(ttft_ms, 2),
            "tpot_ms": round(tpot_ms, 2),
            "chunk_gap_p99_ms": gap_p99,
            "slo_pass": slo_pass,
        })
        if not ok:
            break
        assistant_reply = "".join(text_parts)
        history = f"{prompt} {assistant_reply}\n"
    return records


async def _run_benchmark(args: argparse.Namespace) -> None:
    wl = json.loads(Path(args.workload).read_text(encoding="utf-8"))
    convs = wl["conversations"]
    key = Path(args.client_key).read_text(encoding="utf-8").strip()
    headers_base = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    conn = aiohttp.TCPConnector(limit=512)
    timeout = aiohttp.ClientTimeout(total=300)
    t_origin = time.monotonic() + 0.5
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        tasks = [
            asyncio.create_task(
                _run_conversation(
                    session,
                    c,
                    t_origin=t_origin,
                    url=args.url,
                    model=args.model,
                    headers_base=headers_base,
                    short_ttft_slo=args.short_ttft_slo_ms,
                    long_ttft_slo=args.long_ttft_slo_ms,
                    tpot_slo=args.tpot_slo_ms,
                )
            )
            for c in convs
        ]
        nested = await asyncio.gather(*tasks)

    all_reqs = [r for group in nested for r in group]
    total_wall = max((r["ended_s"] for r in all_reqs), default=1.0)
    phases = list(dict.fromkeys(r["phase"] for r in all_reqs if r.get("phase")))
    phase_summaries = {}
    for ph in phases:
        sub = [r for r in all_reqs if r["phase"] == ph]
        if sub:
            ph_wall = max(r["ended_s"] for r in sub) - min(r["started_s"] for r in sub)
            phase_summaries[ph] = _summarize_subset(sub, max(1.0, ph_wall))

    summary = {
        "config": args.config,
        "url": args.url,
        "wall_sec": round(total_wall, 2),
        "overall": _summarize_subset(all_reqs, total_wall),
        "phases": phase_summaries,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "requests": all_reqs}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare")
    sp.add_argument("--base-workload", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--phase-sec", type=float, default=30.0)
    sp.add_argument("--decode-conv-qps", type=float, default=6.5)
    sp.add_argument("--prefill-conv-qps", type=float, default=6.5)
    sp.add_argument("--decode-max-tokens", type=int, default=384)
    sp.add_argument("--prefill-max-tokens", type=int, default=128)
    sp.add_argument("--turns", type=int, default=2)
    sp.add_argument("--seed", type=int, default=20261213)

    sr = sub.add_parser("run")
    sr.add_argument("--workload", required=True)
    sr.add_argument("--model", required=True)
    sr.add_argument("--url", required=True)
    sr.add_argument("--client-key", required=True)
    sr.add_argument("--config", required=True)
    sr.add_argument("--output", required=True)
    sr.add_argument("--short-ttft-slo-ms", type=float, default=500.0)
    sr.add_argument("--long-ttft-slo-ms", type=float, default=3000.0)
    sr.add_argument("--tpot-slo-ms", type=float, default=30.0)

    args = p.parse_args()
    if args.cmd == "prepare":
        _build_phase_workload(
            Path(args.base_workload),
            Path(args.output),
            phase_sec=args.phase_sec,
            decode_conv_qps=args.decode_conv_qps,
            prefill_conv_qps=args.prefill_conv_qps,
            decode_max_tokens=args.decode_max_tokens,
            prefill_max_tokens=args.prefill_max_tokens,
            turns_per_conv=args.turns,
            seed=args.seed,
        )
    else:
        asyncio.run(_run_benchmark(args))


if __name__ == "__main__":
    main()

