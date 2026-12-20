#!/usr/bin/env python3
"""Matched three-turn ShareGPT/Qasper comparison for 3-GPU topologies."""
import argparse
import asyncio
import json
import math
import random
import statistics
import time
from pathlib import Path


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    return round(values[max(0, math.ceil(q * len(values)) - 1)], 2)


def prepare(args):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    raw = json.loads(args.sharegpt.read_text(encoding="utf-8"))
    short = []
    for item in raw:
        turns = item.get("conversations", [])[:6]
        if len(turns) != 6 or any(turns[i].get("from") != ("human" if i % 2 == 0 else "gpt") for i in range(6)):
            continue
        prompts = [turns[i].get("value", "") for i in (0, 2, 4)]
        if not all(isinstance(s, str) and 20 <= len(tokenizer.encode(s)) <= 140 for s in prompts):
            continue
        short.append({"id": f"short-{len(short)}", "source_id": item.get("id"),
                      "kind": "short", "inputs": prompts,
                      "new_input_tokens": [len(tokenizer.encode(s)) for s in prompts]})
        if len(short) >= args.count:
            break
    if len(short) < args.count:
        raise SystemExit(f"Only {len(short)} suitable short ShareGPT conversations")
    long = []
    for line in args.qasper.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        tokens = tokenizer.encode(row.get("context", ""), add_special_tokens=False)
        if len(tokens) < 4900:
            continue
        chunks = [tokenizer.decode(tokens[a:b], skip_special_tokens=True)
                  for a, b in ((0, 2400), (2400, 3600), (3600, 4800))]
        question = row.get("input", "What is the main finding?")
        inputs = ["Read this scientific paper excerpt and answer the question.\n" + chunks[0] + "\nQuestion: " + question,
                  "Continue reading the next excerpt. Answer what it adds to the earlier evidence.\n" + chunks[1],
                  "Read the final excerpt. Summarize the paper's conclusion using all three excerpts.\n" + chunks[2]]
        long.append({"id": f"long-{len(long)}", "source_id": row.get("_id"),
                     "kind": "long", "inputs": inputs,
                     "new_input_tokens": [len(tokenizer.encode(s)) for s in inputs]})
        if len(long) >= args.count:
            break
    if len(long) < args.count:
        raise SystemExit(f"Only {len(long)} suitable long Qasper documents")
    result = {"seed": 42, "model": args.model, "turns": 3, "output_tokens_per_turn": 128,
              "sources": {"short": str(args.sharegpt), "long": str(args.qasper)},
              "short": short, "long": long}
    args.workload.parent.mkdir(parents=True, exist_ok=True)
    args.workload.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"short": len(short), "long": len(long),
                      "short_new_tokens": [min(t[i] for t in [c["new_input_tokens"] for c in short]) for i in range(3)],
                      "long_new_tokens_median": [statistics.median(c["new_input_tokens"][i] for c in long) for i in range(3)]}), flush=True)


async def run(args):
    import aiohttp
    data = json.loads(args.workload.read_text(encoding="utf-8"))
    key = args.client_key.read_text().strip()
    headers = {"Authorization": f"Bearer {key}"}
    connector = aiohttp.TCPConnector(limit=256, limit_per_host=256)
    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        groups = [("mixed", None)] if args.interleaved else [(k, data[k]) for k in args.kinds]
        for kind, conversations in groups:
            if kind == "mixed":
                conversations = list(data["short"]) + list(data["long"])
                random.Random(args.seed).shuffle(conversations)
            for qps in args.qps:
                rng = random.Random(args.seed)
                arrivals = []
                t = 0.0
                for _ in conversations:
                    t += rng.expovariate(qps)
                    arrivals.append(t)
                start = time.perf_counter()
                records = []

                async def conversation(case, arrival):
                    await asyncio.sleep(max(0, start + arrival - time.perf_counter()))
                    history = ""
                    for turn, human in enumerate(case["inputs"], 1):
                        prompt = (history + "\n" if history else "") + f"User: {human}\nAssistant:"
                        begin = time.perf_counter()
                        payload = {"model": args.model, "prompt": prompt, "max_tokens": 128,
                                   "min_tokens": 128, "temperature": 0, "stream": True,
                                   "stream_options": {"include_usage": True}}
                        first = None
                        prev_tok = None
                        chunk_gaps_ms = []
                        output = []
                        usage = None
                        status = None
                        error = None
                        done = False
                        try:
                            prec_tier = "high" if (args.high_precision_ratio > 0 and (hash(f"{kind}-{case['id']}") % 100) < int(round(args.high_precision_ratio * 100))) else "auto"
                            req_headers = {**headers, "X-Conversation-Id": f"paperlike-{args.seed}-{kind}-{qps}-{case['id']}"}
                            if args.high_precision_ratio > 0:
                                req_headers["X-PPD-Precision"] = prec_tier
                            async with session.post(args.url, json=payload,
                                                    headers=req_headers) as response:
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
                                            usage = event.get("usage") or usage
                                            for choice in event.get("choices") or []:
                                                chunk = choice.get("text", "")
                                                if chunk:
                                                    now_tok = time.perf_counter()
                                                    if first is None:
                                                        first = now_tok
                                                    elif prev_tok is not None:
                                                        chunk_gaps_ms.append((now_tok - prev_tok) * 1000.0)
                                                    prev_tok = now_tok
                                                    output.append(chunk)
                        except Exception as exc:
                            error = f"{type(exc).__name__}: {exc}"[:200]
                        end = time.perf_counter()
                        tokens = (usage or {}).get("completion_tokens", 0)
                        success = status == 200 and done and first is not None and tokens > 1
                        ttft_ms = round((first-begin)*1000, 2) if first else None
                        tpot_ms = round((end-first)*1000/(tokens-1), 2) if first and tokens > 1 else None
                        case_kind = case["kind"]
                        ttft_budget = (args.short_ttft_slo_ms if case_kind == "short"
                                       else args.long_ttft_slo_ms)
                        records.append({"id": case["id"], "kind": case_kind, "turn": turn, "precision": prec_tier,
                                        "scheduled_arrival_s": round(arrival, 3), "started_s": round(begin-start, 3),
                                        "ended_s": round(end-start, 3), "success": success,
                                        "status": status, "error": error, "prompt_tokens": (usage or {}).get("prompt_tokens"),
                                        "new_input_tokens": case["new_input_tokens"][turn-1], "output_tokens": tokens,
                                        "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
                                        "ttft_ms": ttft_ms, "tpot_ms": tpot_ms,
                                        "chunk_gap_p99_ms": percentile(chunk_gaps_ms, .99),
                                        "chunk_gap_max_ms": round(max(chunk_gaps_ms), 2) if chunk_gaps_ms else None,
                                        "slo_pass": bool(success and ttft_ms <= ttft_budget
                                                         and tpot_ms <= args.tpot_slo_ms),
                                        "e2e_ms": round((end-begin)*1000, 2)})
                        if not success:
                            break
                        history = prompt + "".join(output)

                await asyncio.gather(*(conversation(case, arrival) for case, arrival in zip(conversations, arrivals)))
                duration = time.perf_counter() - start
                good = [r for r in records if r["success"]]
                later = [r for r in good if r["turn"] > 1]
                slo_good = [r for r in records if r["slo_pass"]]
                def stats(rows):
                    return {"count": len(rows), "ttft_p50_ms": percentile([r["ttft_ms"] for r in rows], .5),
                            "ttft_p99_ms": percentile([r["ttft_ms"] for r in rows], .99),
                            "tpot_avg_ms": round(statistics.mean(r["tpot_ms"] for r in rows), 2) if rows else None,
                            "tpot_p99_ms": percentile([r["tpot_ms"] for r in rows], .99),
                            "chunk_gap_p99_ms": percentile([r["chunk_gap_p99_ms"] for r in rows if r.get("chunk_gap_p99_ms") is not None], .99),
                            "chunk_gap_max_ms": round(max((r["chunk_gap_max_ms"] for r in rows if r.get("chunk_gap_max_ms") is not None), default=0.0), 2) if rows else None,
                            "prompt_tokens_median": statistics.median(r["prompt_tokens"] for r in rows if r["prompt_tokens"] is not None) if rows else None}
                summary = {"config": args.config, "kind": kind, "conversation_qps": qps,
                           "url": args.url,
                           "ttft_slo_ms": ({"short": args.short_ttft_slo_ms, "long": args.long_ttft_slo_ms}
                                           if kind == "mixed"
                                           else (args.short_ttft_slo_ms if kind == "short" else args.long_ttft_slo_ms)),
                           "tpot_slo_ms": args.tpot_slo_ms,
                           "conversations": len(conversations), "expected_requests": len(conversations)*3,
                           "successful_requests": len(good), "duration_sec": round(duration, 2),
                           "slo_good_requests": len(slo_good),
                           "slo_goodput_rps": round(len(slo_good)/duration, 3),
                           "turn2plus_slo_goodput_rps": round(
                               sum(r["turn"] > 1 for r in slo_good)/duration, 3),
                           "request_qps": round(len(good)/duration, 3),
                           "output_tokens_per_sec": round(sum(r["output_tokens"] for r in good)/duration, 2),
                           "turn2plus_request_qps": round(len(later)/duration, 3),
                           "turn2plus_output_tokens_per_sec": round(
                               sum(r["output_tokens"] for r in later)/duration, 2),
                           "turn1": stats([r for r in good if r["turn"] == 1]), "turn2plus": stats(later)}
                if kind == "mixed":
                    for sub in ("short", "long"):
                        sub_rows = [r for r in records if r["kind"] == sub]
                        sub_good = [r for r in sub_rows if r["success"]]
                        sub_slo = [r for r in sub_rows if r["slo_pass"]]
                        summary[sub] = {
                            "slo_good_requests": len(sub_slo),
                            "expected_requests": len(sub_rows),
                            "slo_goodput_rps": round(len(sub_slo)/duration, 3),
                            "turn1": stats([r for r in sub_good if r["turn"] == 1]),
                            "turn2plus": stats([r for r in sub_good if r["turn"] > 1]),
                        }
                path = args.output_dir / f"{args.config}_{kind}_qps{qps:g}.json"
                path.write_text(json.dumps({"summary": summary, "requests": records}, indent=2), encoding="utf-8")
                print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "run"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--sharegpt", type=Path)
    parser.add_argument("--qasper", type=Path)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--config")
    parser.add_argument("--url", default="http://127.0.0.1:10001/v1/completions")
    parser.add_argument("--short-ttft-slo-ms", type=float, default=500)
    parser.add_argument("--long-ttft-slo-ms", type=float, default=3000)
    parser.add_argument("--tpot-slo-ms", type=float, default=50)
    parser.add_argument("--client-key", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--qps", type=float, nargs="+", default=[2, 4])
    parser.add_argument("--interleaved", action="store_true",
                        help="Interleave short and long conversations in one Poisson stream")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--high-precision-ratio", type=float, default=0.0)
    parser.add_argument("--kinds", nargs="+", choices=("short", "long"), default=["short", "long"])
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args)
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
