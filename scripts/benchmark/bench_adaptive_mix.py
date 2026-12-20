#!/usr/bin/env python3
"""Reproducible long-document and short-dialogue phase benchmark."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import random
import statistics
import time
import uuid


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, int((len(values) - 1) * p))], 2)


def prepare(args):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    candidates = []
    for line in args.qasper.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        prompt = ("Read the scientific paper and answer the question based on it.\n\n"
                  + item["context"] + "\n\nQuestion: " + item["input"] + "\nAnswer:")
        tokens = len(tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True))
        if 4096 <= tokens <= 7400:
            candidates.append((item["_id"], prompt))
    if not candidates:
        raise RuntimeError("No Qasper rows in the required length range")
    rng = random.Random(20261204)
    rng.shuffle(candidates)
    long_items = []
    for index in range(args.long_count):
        source_id, prompt = candidates[index % len(candidates)]
        # Per-case instruction before the paper makes each long request cold,
        # as in a multi-tenant document QA service with case-specific policy.
        case_code = hashlib.sha256(f"adaptive-case-{index}".encode()).hexdigest()
        text = f"Case policy code: {case_code}. Use only this paper.\n\n{prompt}"
        tokens = len(tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True,
            add_generation_prompt=True))
        if tokens + 128 > 8192:
            raise RuntimeError(f"Long sample {index} exceeds model context")
        long_items.append({"id": f"long-{index}", "source_id": source_id,
                           "prompt": text, "input_tokens": tokens})
    raw = json.loads(args.sharegpt.read_text(encoding="utf-8"))
    short_candidates = []
    for item in raw:
        messages = item.get("conversations", [])
        if len(messages) < 4:
            continue
        turns = messages[:4]
        if any(x.get("from") != ("human" if i % 2 == 0 else "gpt")
               or not isinstance(x.get("value"), str) for i, x in enumerate(turns)):
            continue
        if not all(40 <= len(turns[i]["value"]) <= 600 for i in (0, 2)):
            continue
        if not all(80 <= len(turns[i]["value"]) <= 800 for i in (1, 3)):
            continue
        short_candidates.append((item.get("id", ""), turns[0]["value"], turns[2]["value"]))
    if len(short_candidates) < args.short_count:
        raise RuntimeError(f"Only {len(short_candidates)} short ShareGPT conversations")
    short_items = [{"id": f"short-{i}", "source_id": source_id,
                    "first": first, "second": second}
                   for i, (source_id, first, second) in enumerate(
                       rng.sample(short_candidates, args.short_count))]
    result = {"source": {"qasper": str(args.qasper), "sharegpt": str(args.sharegpt)},
              "seed": 20261204, "long": long_items, "short": short_items}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"long_candidates": len(candidates),
                      "short_candidates": len(short_candidates),
                      "long_selected": len(long_items),
                      "short_selected": len(short_items),
                      "long_tokens_min": min(x["input_tokens"] for x in long_items),
                      "long_tokens_median": statistics.median(x["input_tokens"] for x in long_items),
                      "long_tokens_max": max(x["input_tokens"] for x in long_items),
                      "output": str(args.output)}, indent=2), flush=True)


async def run(args):
    import aiohttp
    data = json.loads(args.workload.read_text(encoding="utf-8"))
    key = args.client_key.read_text().strip()
    admin = args.admin_key.read_text().strip()
    timeout = aiohttp.ClientTimeout(total=300)
    connector = aiohttp.TCPConnector(limit=256, limit_per_host=256)
    results = []
    snapshots = []
    run_start = time.perf_counter()

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        async def request_one(phase, conv_id, turn, messages, max_tokens, scheduled_at):
            await asyncio.sleep(max(0, scheduled_at - time.perf_counter()))
            started = time.perf_counter()
            payload = {"model": args.model, "messages": messages,
                       "max_tokens": max_tokens, "min_tokens": max_tokens,
                       "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True}}
            headers = {"Authorization": f"Bearer {key}", "X-Conversation-Id": conv_id}
            first = None
            output = []
            usage = None
            done = False
            topology = None
            status = None
            error = None
            try:
                async with session.post(args.url, json=payload, headers=headers) as response:
                    status = response.status
                    topology = response.headers.get("X-PPD-Topology")
                    if status != 200:
                        error = (await response.text())[:250]
                    else:
                        async for raw in response.content:
                            line = raw.decode("utf-8", "replace").strip()
                            if line == "data: [DONE]":
                                done = True
                            elif line.startswith("data: "):
                                event = json.loads(line[6:])
                                usage = event.get("usage") or usage
                                for choice in event.get("choices") or []:
                                    text = choice.get("delta", {}).get("content") or choice.get("text")
                                    if text:
                                        if first is None:
                                            first = time.perf_counter()
                                        output.append(text)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:250]
            ended = time.perf_counter()
            success = status == 200 and done and first is not None
            entry = {"phase": phase, "conversation_id": conv_id, "turn": turn,
                     "scheduled_s": round(scheduled_at - run_start, 3),
                     "started_s": round(started - run_start, 3),
                     "finished_s": round(ended - run_start, 3),
                     "topology": topology, "status": status, "success": success,
                     "ttft_ms": round((first - scheduled_at) * 1000, 2) if first else None,
                     "e2e_ms": round((ended - scheduled_at) * 1000, 2),
                     "output_tokens": (usage or {}).get("completion_tokens"),
                     "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
                     "error": error}
            results.append(entry)
            if len(results) % 50 == 0:
                failures = sum(not x["success"] for x in results)
                print(f"progress: {len(results)} requests, {failures} failures, "
                      f"last phase={phase}, topology={topology}", flush=True)
            return "".join(output), success

        async def long_request(index, item):
            return await request_one("long", f"{args.run_id}-{item['id']}", 1,
                                     [{"role": "user", "content": item["prompt"]}],
                                     128, run_start + index / args.long_qps)

        short_start = run_start + (len(data["long"]) / args.long_qps
                                   if args.phase == "both" else 0) + args.phase_gap

        async def short_conversation(index, item):
            conv_id = f"{args.run_id}-{item['id']}"
            messages = [{"role": "user", "content": item["first"]}]
            answer, ok = await request_one("short", conv_id, 1, messages, args.short_tokens,
                                           short_start + index / args.short_qps)
            if not ok:
                return
            messages += [{"role": "assistant", "content": answer},
                         {"role": "user", "content": item["second"]}]
            await request_one("short", conv_id, 2, messages, args.short_tokens,
                              time.perf_counter())

        async def monitor(tasks):
            last_state = None
            while any(not task.done() for task in tasks):
                try:
                    async with session.get(args.status_url,
                                           headers={"Authorization": f"Bearer {admin}"},
                                           timeout=aiohttp.ClientTimeout(total=3)) as response:
                        if response.status == 200:
                            item = await response.json()
                            snapshots.append({"at_s": round(time.perf_counter() - run_start, 2),
                                              "topology": item.get("topology"),
                                              "draining": item.get("draining"),
                                              "active": item.get("active_requests"),
                                              "window": item.get("window"),
                                              "last_error": item.get("last_error")})
                            state = (item.get("topology"), item.get("draining"))
                            if state != last_state:
                                print(f"topology state at {snapshots[-1]['at_s']}s: "
                                      f"{state}", flush=True)
                                last_state = state
                except Exception:
                    pass
                await asyncio.sleep(5)

        tasks = []
        if args.phase in ("both", "long"):
            tasks += [asyncio.create_task(long_request(i, item))
                      for i, item in enumerate(data["long"])]
        if args.phase in ("both", "short"):
            tasks += [asyncio.create_task(short_conversation(i, item))
                      for i, item in enumerate(data["short"])]
        watcher = asyncio.create_task(monitor(tasks))
        await asyncio.gather(*tasks)
        await watcher

    summaries = {}
    for phase in ("long", "short"):
        for topology in ("1P_2D", "2P_1D", None):
            rows = [x for x in results if x["phase"] == phase and x["topology"] == topology]
            if not rows:
                continue
            good = [x for x in rows if x["success"]]
            key_name = f"{phase}:{topology or 'unknown'}"
            summaries[key_name] = {"requests": len(rows), "successes": len(good),
                                   "ttft_p50_ms": percentile([x["ttft_ms"] for x in good], .5),
                                   "ttft_p95_ms": percentile([x["ttft_ms"] for x in good], .95),
                                   "e2e_p50_ms": percentile([x["e2e_ms"] for x in good], .5),
                                   "e2e_p95_ms": percentile([x["e2e_ms"] for x in good], .95)}
    result = {"run_id": args.run_id, "long_qps": args.long_qps,
              "short_qps": args.short_qps, "phase_gap": args.phase_gap,
              "wall_s": round(time.perf_counter() - run_start, 2),
              "summary": summaries, "snapshots": snapshots, "requests": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"wall_s": result["wall_s"], "summary": summaries,
                      "output": str(args.output)}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--qasper", type=Path, required=True)
    prep.add_argument("--sharegpt", type=Path, required=True)
    prep.add_argument("--model", required=True)
    prep.add_argument("--long-count", type=int, default=280)
    prep.add_argument("--short-count", type=int, default=400)
    prep.add_argument("--output", type=Path, required=True)
    test = commands.add_parser("run")
    test.add_argument("--workload", type=Path, required=True)
    test.add_argument("--model", required=True)
    test.add_argument("--url", default="http://127.0.0.1:10000/v1/chat/completions")
    test.add_argument("--status-url", default="http://127.0.0.1:10000/adaptive/status")
    test.add_argument("--client-key", type=Path, default=Path(".secrets/1P_2D_client.key"))
    test.add_argument("--admin-key", type=Path, default=Path(".secrets/1P_2D_admin.key"))
    test.add_argument("--long-qps", type=float, default=2.0)
    test.add_argument("--short-qps", type=float, default=3.0)
    test.add_argument("--phase-gap", type=float, default=8.0)
    test.add_argument("--phase", choices=("both", "long", "short"), default="both")
    test.add_argument("--short-tokens", type=int, default=64)
    test.add_argument("--run-id", default=uuid.uuid4().hex[:8])
    test.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args) if args.command == "prepare" else asyncio.run(run(args))


if __name__ == "__main__":
    main()
