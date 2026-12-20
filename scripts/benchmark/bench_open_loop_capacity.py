#!/usr/bin/env python3
"""Open-loop mixed-load capacity test with a bounded post-window drain."""
import argparse
import asyncio
import json
import math
import random
import statistics
import time
from pathlib import Path

import aiohttp


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    return round(values[max(0, math.ceil(fraction * len(values)) - 1)], 2)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--qps", type=float, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--duration", type=float, default=120)
    parser.add_argument("--drain", type=float, default=60)
    parser.add_argument("--long-share", type=float, default=0.2)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    key = args.key_file.read_text().strip()
    headers = {"Authorization": f"Bearer {key}"}
    long_body = ("The following transcript records a customer discussion about service latency, reliability, "
                 "system design, and deployment decisions. Read it carefully and summarize the key points. " * 200)[:16000]
    short_body = ("Explain how a distributed inference service handles requests and maintains response quality. " * 8)[:500]
    for qps in args.qps:
        rng = random.Random(42)
        arrivals = []
        offset = 0.0
        while True:
            offset += rng.expovariate(qps)
            if offset >= args.duration:
                break
            kind = "long" if rng.random() < args.long_share else "decode"
            arrivals.append((offset, kind))
        started = time.perf_counter()
        records = []
        timeout = aiohttp.ClientTimeout(total=args.duration + args.drain + 30)
        async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=512)) as session:
            async def one(index, offset, kind):
                await asyncio.sleep(max(0, started + offset - time.perf_counter()))
                send = time.perf_counter()
                prompt = (f"Unique document {index}. " + long_body) if kind == "long" else (f"Request {index}. " + short_body)
                tokens = 64 if kind == "long" else 512
                payload = {"model": args.model, "prompt": prompt, "max_tokens": tokens,
                           "min_tokens": tokens, "temperature": 0, "stream": True,
                           "stream_options": {"include_usage": True}}
                status = None
                first = None
                completion = 0
                prompt_tokens = None
                done = False
                error = None
                try:
                    async with session.post("http://127.0.0.1:10001/v1/completions", json=payload,
                                            headers={**headers, "X-Conversation-Id": f"capacity-{args.config}-{qps}-{index}"}) as response:
                        status = response.status
                        if status != 200:
                            error = (await response.text())[:200]
                        else:
                            async for raw in response.content:
                                line = raw.decode("utf-8", "replace").strip()
                                if line == "data: [DONE]":
                                    done = True
                                elif line.startswith("data: "):
                                    event = json.loads(line[6:])
                                    if event.get("usage"):
                                        completion = event["usage"].get("completion_tokens", 0)
                                        prompt_tokens = event["usage"].get("prompt_tokens")
                                    if first is None and any(choice.get("text") for choice in event.get("choices") or []):
                                        first = time.perf_counter()
                except asyncio.CancelledError:
                    error = "drain_timeout"
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"[:200]
                end = time.perf_counter()
                records.append({"index": index, "kind": kind, "scheduled_s": round(offset, 3),
                                "sent_s": round(send-started, 3), "ended_s": round(end-started, 3),
                                "success": status == 200 and done and first is not None,
                                "status": status, "error": error, "output_tokens": completion,
                                "prompt_tokens": prompt_tokens,
                                "ttft_ms": round((first - (started+offset))*1000, 2) if first else None,
                                "e2e_ms": round((end - (started+offset))*1000, 2),
                                "tpot_ms": round((end-first)*1000/(completion-1), 2) if first and completion > 1 else None})

            tasks = [asyncio.create_task(one(i, offset, kind)) for i, (offset, kind) in enumerate(arrivals)]
            await asyncio.sleep(max(0, started + args.duration - time.perf_counter()))
            completed_at_window = sum(task.done() for task in tasks)
            pending_at_window = len(tasks) - completed_at_window
            done_tasks, pending_tasks = await asyncio.wait(tasks, timeout=args.drain)
            for task in pending_tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        records.sort(key=lambda r: r["index"])
        good = [r for r in records if r["success"]]
        in_window = [r for r in good if r["ended_s"] <= args.duration]
        steady = [r for r in good if 30 <= r["ended_s"] <= args.duration]
        early = [r["ttft_ms"] for r in good if r["scheduled_s"] < args.duration / 2 and r["ttft_ms"] is not None]
        late = [r["ttft_ms"] for r in good if r["scheduled_s"] >= args.duration / 2 and r["ttft_ms"] is not None]
        summary = {"config": args.config, "offered_qps": qps, "duration_sec": args.duration,
                   "long_share": args.long_share, "scheduled": len(arrivals), "success": len(good),
                   "completed_in_window": len(in_window), "pending_at_window": pending_at_window,
                   "completed_qps_in_window": round(len(in_window)/args.duration, 3),
                   "completed_qps_steady": round(len(steady)/max(args.duration-30, 1), 3),
                   "ttft_p50_ms": percentile([r["ttft_ms"] for r in good if r["ttft_ms"] is not None], .5),
                   "ttft_p99_ms": percentile([r["ttft_ms"] for r in good if r["ttft_ms"] is not None], .99),
                   "ttft_early_p50_ms": percentile(early, .5), "ttft_late_p50_ms": percentile(late, .5),
                   "e2e_p99_ms": percentile([r["e2e_ms"] for r in good], .99),
                   "tpot_p99_ms": percentile([r["tpot_ms"] for r in good if r["tpot_ms"] is not None], .99),
                   "long_prompt_tokens_avg": round(statistics.mean(r["prompt_tokens"] for r in good if r["kind"] == "long" and r["prompt_tokens"] is not None), 1) if any(r["kind"] == "long" and r["prompt_tokens"] is not None for r in good) else None}
        for kind in ("decode", "long"):
            group = [r for r in records if r["kind"] == kind]
            successful = [r for r in group if r["success"]]
            summary[kind] = {"scheduled": len(group), "success": len(successful),
                             "ttft_p99_ms": percentile([r["ttft_ms"] for r in successful if r["ttft_ms"] is not None], .99),
                             "e2e_p99_ms": percentile([r["e2e_ms"] for r in successful], .99)}
        path = args.output_dir / f"{args.config}_qps{qps:g}.json"
        path.write_text(json.dumps({"summary": summary, "requests": records}, indent=2), encoding="utf-8")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
