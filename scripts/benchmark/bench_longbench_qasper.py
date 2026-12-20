"""Prepare and benchmark a fixed LongBench-E Qasper long-input workload."""

import argparse
import asyncio
import hashlib
import json
import random
import statistics
import time
from pathlib import Path


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))], 2)


def prepare(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    source = args.source.read_bytes()
    buckets = {"4k_6k": [], "6k_7600": []}
    for line in source.splitlines():
        row = json.loads(line)
        prompt = ("Read the scientific paper and answer the question based on it.\n\n"
                  + row["context"] + "\n\nQuestion: " + row["input"] + "\nAnswer:")
        token_count = len(tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True))
        if token_count + args.max_tokens > 8192:
            continue
        bucket = "4k_6k" if 4000 <= token_count < 6000 else (
            "6k_7600" if 6000 <= token_count < 7600 else None)
        if bucket:
            buckets[bucket].append({"id": row["_id"], "prompt": prompt,
                                    "input_tokens": token_count, "bucket": bucket})
    rng = random.Random(42)
    selected = []
    for key, items in buckets.items():
        if len(items) < args.per_bucket:
            raise RuntimeError(f"Only {len(items)} samples in {key}")
        selected.extend(rng.sample(items, args.per_bucket))
    rng.shuffle(selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for item in selected:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    manifest = {"source": str(args.source), "source_sha256": hashlib.sha256(source).hexdigest(),
                "model": args.model, "max_tokens": args.max_tokens,
                "total_source_rows": len(source.splitlines()),
                "available_by_bucket": {key: len(value) for key, value in buckets.items()},
                "selected_by_bucket": {key: args.per_bucket for key in buckets},
                "selected_input_tokens": {"min": min(x["input_tokens"] for x in selected),
                                          "median": statistics.median(x["input_tokens"] for x in selected),
                                          "max": max(x["input_tokens"] for x in selected)}}
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


async def run(args):
    import aiohttp

    samples = [json.loads(line) for line in args.samples.read_text(encoding="utf-8").splitlines()]
    key = args.api_key_file.read_text().strip()
    timeout = aiohttp.ClientTimeout(total=180)
    connector = aiohttp.TCPConnector(limit=max(32, args.concurrency))
    semaphore = asyncio.Semaphore(args.concurrency)
    results = []

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        async def one(item, index):
            scheduled = time.perf_counter()
            async with semaphore:
                payload = {"model": args.model, "messages": [{"role": "user", "content": item["prompt"]}],
                           "max_tokens": args.max_tokens, "temperature": 0,
                           "stream": True, "stream_options": {"include_usage": True}}
                if args.min_tokens:
                    payload["min_tokens"] = args.min_tokens
                headers = {"Authorization": f"Bearer {key}",
                           "X-Conversation-Id": f"qasper-{args.label}-{item['id']}-{index}"}
                started = time.perf_counter()
                first_token = None
                generated = []
                usage = None
                request_id = None
                try:
                    async with session.post(args.url, json=payload, headers=headers) as response:
                        if response.status != 200:
                            return {"index": index, "id": item["id"], "success": False,
                                    "status": response.status, "error": (await response.text())[:300]}
                        async for raw_line in response.content:
                            line = raw_line.decode("utf-8", "replace").strip()
                            if not line.startswith("data: ") or line == "data: [DONE]":
                                continue
                            event = json.loads(line[6:])
                            request_id = event.get("id", request_id)
                            usage = event.get("usage") or usage
                            for choice in event.get("choices") or []:
                                token = choice.get("delta", {}).get("content") or choice.get("text")
                                if token:
                                    if first_token is None:
                                        first_token = time.perf_counter()
                                    generated.append(token)
                    ended = time.perf_counter()
                    if first_token is None:
                        return {"index": index, "id": item["id"], "success": False,
                                "status": 200, "error": "no output token"}
                    tokens = (usage or {}).get("completion_tokens") or len(generated)
                    result = {"index": index, "id": item["id"], "bucket": item["bucket"],
                            "input_tokens": item["input_tokens"], "output_tokens": tokens,
                            "output_sha256": hashlib.sha256("".join(generated).encode("utf-8")).hexdigest(),
                            "success": True, "status": 200, "request_id": request_id,
                            "client_queue_ms": round((started - scheduled) * 1000, 2),
                            "ttft_ms": round((first_token - scheduled) * 1000, 2),
                            "e2e_ms": round((ended - scheduled) * 1000, 2),
                            "tpot_ms": round((ended - first_token) * 1000 / max(tokens - 1, 1), 2)}
                    if args.capture_output:
                        result["output_text"] = "".join(generated)
                    return result
                except Exception as exc:
                    return {"index": index, "id": item["id"], "success": False,
                            "error": f"{type(exc).__name__}: {exc}"[:300]}

        start = time.perf_counter()
        tasks = []
        for index, item in enumerate(samples):
            tasks.append(asyncio.create_task(one(item, index)))
            if index + 1 < len(samples):
                await asyncio.sleep(1 / args.qps)
        results = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - start

    successful = [item for item in results if item["success"]]
    summary = {"label": args.label, "qps_target": args.qps, "wall_s": round(wall_s, 3),
               "requests": len(results), "successes": len(successful),
               "input_tokens_total": sum(item["input_tokens"] for item in successful),
               "output_tokens_total": sum(item["output_tokens"] for item in successful),
               "generated_tokens_per_s": round(sum(item["output_tokens"] for item in successful) / wall_s, 2),
               "ttft_p50_ms": percentile([item["ttft_ms"] for item in successful], .5),
               "ttft_p95_ms": percentile([item["ttft_ms"] for item in successful], .95),
               "e2e_p50_ms": percentile([item["e2e_ms"] for item in successful], .5),
               "e2e_p95_ms": percentile([item["e2e_ms"] for item in successful], .95),
               "tpot_p50_ms": percentile([item["tpot_ms"] for item in successful], .5),
               "tpot_p95_ms": percentile([item["tpot_ms"] for item in successful], .95)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "requests": results}, indent=2),
                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--model", required=True)
    prep.add_argument("--per-bucket", type=int, default=24)
    prep.add_argument("--max-tokens", type=int, default=128)
    prep.add_argument("--output", type=Path, required=True)
    test = sub.add_parser("run")
    test.add_argument("--samples", type=Path, required=True)
    test.add_argument("--model", required=True)
    test.add_argument("--url", default="http://127.0.0.1:10001/v1/chat/completions")
    test.add_argument("--api-key-file", type=Path, default=Path(".secrets/1P_2D_client.key"))
    test.add_argument("--concurrency", type=int, default=32)
    test.add_argument("--qps", type=float, required=True)
    test.add_argument("--max-tokens", type=int, default=128)
    test.add_argument("--min-tokens", type=int, default=0)
    test.add_argument("--capture-output", action="store_true")
    test.add_argument("--label", required=True)
    test.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args) if args.command == "prepare" else asyncio.run(run(args))


if __name__ == "__main__":
    main()
