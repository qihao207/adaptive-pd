#!/usr/bin/env python3
"""Continuous decode streams with a timed cold-prefill injection phase."""
import argparse
import asyncio
import json
import math
import statistics
import time
from pathlib import Path

import aiohttp


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    return round(values[math.ceil(q * len(values)) - 1], 2)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--key-file", type=Path, required=True)
    ap.add_argument("--baseline-sec", type=float, default=30)
    ap.add_argument("--mix-sec", type=float, default=90)
    ap.add_argument("--decode-workers", type=int, default=12)
    ap.add_argument("--prefill-qps", type=float, default=2)
    args = ap.parse_args()
    key = args.key_file.read_text().strip()
    headers = {"Authorization": f"Bearer {key}"}
    started = time.perf_counter()
    mix_start = started + args.baseline_sec
    finish = mix_start + args.mix_sec
    records = []
    # Unique text at the front prevents a cross-request prefix-cache hit.
    body = ("The following is a conversation transcript. Explain its main themes and details. "
            "A customer asks about service quality, latency, reliability, and implementation tradeoffs. " * 200)[:16000]
    timeout = aiohttp.ClientTimeout(total=240)

    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=128)) as session:
        async def request(kind, index, prompt, out_tokens, scheduled):
            await asyncio.sleep(max(0, scheduled - time.perf_counter()))
            begin = time.perf_counter()
            payload = {"model": args.model, "prompt": prompt, "max_tokens": out_tokens,
                       "min_tokens": out_tokens, "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True}}
            first = None
            prev = None
            gaps = []
            completion = 0
            prompt_tokens = None
            status = None
            error = None
            done = False
            try:
                async with session.post("http://127.0.0.1:10001/v1/completions", json=payload,
                                        headers={**headers, "X-Conversation-Id": f"sustained-{args.config}-{kind}-{index}"}) as resp:
                    status = resp.status
                    if status != 200:
                        error = (await resp.text())[:200]
                    else:
                        async for raw in resp.content:
                            line = raw.decode("utf-8", "replace").strip()
                            if line == "data: [DONE]":
                                done = True
                            elif line.startswith("data: "):
                                event = json.loads(line[6:])
                                if event.get("usage"):
                                    completion = event["usage"].get("completion_tokens", 0)
                                    prompt_tokens = event["usage"].get("prompt_tokens")
                                for choice in event.get("choices") or []:
                                    if choice.get("text"):
                                        now = time.perf_counter()
                                        if first is None:
                                            first = now
                                        elif prev is not None:
                                            gaps.append((now - prev) * 1000)
                                        prev = now
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:200]
            end = time.perf_counter()
            records.append({"kind": kind, "index": index, "phase": "baseline" if begin < mix_start else "mixed",
                            "started_s": round(begin - started, 3), "ended_s": round(end - started, 3),
                            "success": status == 200 and done and first is not None,
                            "status": status, "error": error, "tokens": completion, "prompt_tokens": prompt_tokens,
                            "ttft_ms": round((first - begin) * 1000, 2) if first else None,
                            "tpot_ms": round((end - first) * 1000 / (completion - 1), 2) if first and completion > 1 else None,
                            "chunk_gap_p99_ms": pct(gaps, .99), "chunk_gap_max_ms": round(max(gaps), 2) if gaps else None})

        async def decode_worker(worker):
            n = 0
            while time.perf_counter() < finish:
                prompt = f"Write a detailed technical discussion of distributed inference. Worker {worker}, request {n}."
                await request("decode", worker * 100000 + n, prompt, 512, time.perf_counter())
                n += 1

        async def inject_prefill():
            n = 0
            tasks = []
            while True:
                when = mix_start + n / args.prefill_qps
                if when >= finish:
                    break
                tasks.append(asyncio.create_task(request("prefill", n, f"Unique document {n}. " + body, 16, when)))
                n += 1
            await asyncio.gather(*tasks)

        await asyncio.gather(*(decode_worker(i) for i in range(args.decode_workers)), inject_prefill())

    summary = {}
    for kind in ("decode", "prefill"):
        for phase in ("baseline", "mixed"):
            group = [r for r in records if r["kind"] == kind and r["phase"] == phase]
            good = [r for r in group if r["success"]]
            summary[f"{kind}_{phase}"] = {"count": len(group), "success": len(good),
                "tpot_avg_ms": round(statistics.mean(r["tpot_ms"] for r in good if r["tpot_ms"] is not None), 2) if good else None,
                "tpot_p99_ms": pct([r["tpot_ms"] for r in good if r["tpot_ms"] is not None], .99),
                "chunk_gap_p99_ms": pct([r["chunk_gap_p99_ms"] for r in good if r["chunk_gap_p99_ms"] is not None], .99),
                "chunk_gap_max_ms": max((r["chunk_gap_max_ms"] for r in good if r["chunk_gap_max_ms"] is not None), default=None),
                "ttft_p99_ms": pct([r["ttft_ms"] for r in good if r["ttft_ms"] is not None], .99),
                "tokens": sum(r["tokens"] for r in good),
                "prompt_tokens_avg": round(statistics.mean(r["prompt_tokens"] for r in good if r["prompt_tokens"] is not None), 1) if any(r["prompt_tokens"] is not None for r in good) else None}
    result = {"config": args.config, "baseline_sec": args.baseline_sec, "mix_sec": args.mix_sec,
              "decode_workers": args.decode_workers, "prefill_qps": args.prefill_qps,
              "summary": summary, "requests": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
