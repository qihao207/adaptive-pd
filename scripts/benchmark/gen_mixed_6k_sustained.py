#!/usr/bin/env python3
"""Generate a 10-phase (10-min) multi-turn (2-4 turns, mean 3) mixed 6K RAG + ShareGPT Chat workload.

Preserves the exact balanced phase ratios from mixed_6k_balanced while scaling
conversation arrival rates to keep total request/decode/prefill pressure aligned
across 2-4 turn multi-turn conversations:
  - Odd phases  (rag_heavy, 60s):    long=3.50 conv/s (out=128) + short=2.80 conv/s (out=256)  [55.6% : 44.4%]
  - Even phases (decode_heavy, 60s): long=1.60 conv/s (out=128) + short=7.70 conv/s (out=384)  [17.2% : 82.8%]
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

RAG_FOLLOWUPS = [
    "From the articles above, list 3 concrete quantitative results and their exact metrics.",
    "Summarize the main methodology differences across the cited sections in 4 bullet points.",
    "What limitations or failure modes are explicitly noted in the experiments above?",
    "Compare the baseline and proposed approaches described in the text, citing key numbers.",
    "Identify the datasets and evaluation criteria used, and explain why they were chosen.",
    "Based solely on the provided text, what conclusions are strongest and which remain open?",
]


def _load_long_docs_from_balanced(balanced_path: Path) -> list[str]:
    """Extract clean ~6K-token Qasper multi-doc bodies from the verified balanced workload."""
    w = json.loads(balanced_path.read_text(encoding="utf-8"))
    bodies: list[str] = []
    seen = set()
    for c in w["conversations"]:
        if c["kind"] != "long":
            continue
        raw = c["inputs"][0]
        # Strip old "[RAG-DocID: ... | Tenant: ...]\n" header
        body = re.sub(r"^\[RAG-DocID:[^\]]+\]\n?", "", raw)
        key = body[:200]
        if key not in seen and len(body) > 15000:
            seen.add(key)
            bodies.append(body)
    if not bodies:
        raise RuntimeError(f"No long RAG documents found in {balanced_path}")
    return bodies


def _load_short_multiturn_sharegpt(sharegpt_path: Path, max_pool: int = 2000) -> list[list[str]]:
    """Extract real >=4-turn ShareGPT user prompts (concise interactive chat turns)."""
    data = json.loads(sharegpt_path.read_text(encoding="utf-8"))
    pool: list[list[str]] = []
    for item in data:
        convs = item.get("conversations") or []
        human_turns: list[str] = []
        for msg in convs:
            if msg.get("from") in ("human", "user"):
                txt = (msg.get("value") or "").strip()
                if 20 <= len(txt) <= 420:
                    human_turns.append(txt)
        if len(human_turns) >= 4:
            pool.append(human_turns[:4])
            if len(pool) >= max_pool:
                break
    if len(pool) < 100:
        raise RuntimeError(f"Insufficient >=4-turn ShareGPT conversations: {len(pool)}")
    return pool


def _sample_poisson(rng: random.Random, t0: float, dur: float, qps: float) -> list[float]:
    out = []
    t = t0
    while True:
        t += rng.expovariate(qps)
        if t >= t0 + dur:
            break
        out.append(round(t, 4))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--balanced-ref", default="results/mixed_6k_balanced_20261216/workload_mixed_6k_balanced.json")
    ap.add_argument("--sharegpt", default="data/ShareGPT_V3_unfiltered_cleaned_split.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-phases", type=int, default=10)
    ap.add_argument("--phase-sec", type=float, default=60.0)
    ap.add_argument("--rag-long-qps", type=float, default=3.50)
    ap.add_argument("--rag-short-qps", type=float, default=2.80)
    ap.add_argument("--dec-long-qps", type=float, default=1.60)
    ap.add_argument("--dec-short-qps", type=float, default=7.70)
    ap.add_argument("--seed", type=int, default=2026121699)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    long_bodies = _load_long_docs_from_balanced(Path(args.balanced_ref))
    short_pool = _load_short_multiturn_sharegpt(Path(args.sharegpt))
    rng.shuffle(long_bodies)
    rng.shuffle(short_pool)

    conversations = []
    conv_idx = 0
    for p_idx in range(1, args.num_phases + 1):
        is_rag = (p_idx % 2 == 1)
        phase_name = f"phase{p_idx:02d}_{'rag_heavy' if is_rag else 'decode_heavy'}"
        t0 = (p_idx - 1) * args.phase_sec
        long_qps = args.rag_long_qps if is_rag else args.dec_long_qps
        short_qps = args.rag_short_qps if is_rag else args.dec_short_qps
        short_out = 256 if is_rag else 384

        for at_s in _sample_poisson(rng, t0, args.phase_sec, long_qps):
            n_turns = rng.choice((2, 3, 4))
            body = long_bodies[conv_idx % len(long_bodies)]
            t1 = f"[RAG-DocID: DOC-{conv_idx:05d} | Tenant: T-{conv_idx:04d}]\n{body}"
            followups = rng.sample(RAG_FOLLOWUPS, n_turns - 1)
            conversations.append({
                "id": f"c{conv_idx:05d}_{phase_name}_l",
                "phase": phase_name,
                "kind": "long",
                "arrival_s": at_s,
                "max_tokens": 128,
                "inputs": [t1, *followups],
            })
            conv_idx += 1

        for at_s in _sample_poisson(rng, t0, args.phase_sec, short_qps):
            n_turns = rng.choice((2, 3, 4))
            raw_turns = list(short_pool[conv_idx % len(short_pool)][:n_turns])
            raw_turns[0] = f"[Session {conv_idx:05d}] [User-{conv_idx % 997:04d}] {raw_turns[0]}"
            conversations.append({
                "id": f"c{conv_idx:05d}_{phase_name}_s",
                "phase": phase_name,
                "kind": "short",
                "arrival_s": at_s,
                "max_tokens": short_out,
                "inputs": raw_turns,
            })
            conv_idx += 1

    conversations.sort(key=lambda c: c["arrival_s"])
    total_reqs = sum(len(c["inputs"]) for c in conversations)
    turn_dist = dict(sorted(collections.Counter(len(c["inputs"]) for c in conversations).items()))

    payload = {
        "seed": args.seed,
        "phase_sec": args.phase_sec,
        "num_phases": args.num_phases,
        "workload_type": "mixed_6k_rag_chat_sustained_10min_multiturn",
        "turns_per_conv": "uniform_2_3_4",
        "turn_distribution": turn_dist,
        "total_conversations": len(conversations),
        "total_requests": total_reqs,
        "rates": {
            "rag_heavy": {"long_conv_qps": args.rag_long_qps, "short_conv_qps": args.rag_short_qps, "short_max_tokens": 256},
            "decode_heavy": {"long_conv_qps": args.dec_long_qps, "short_conv_qps": args.dec_short_qps, "short_max_tokens": 384},
        },
        "conversations": conversations,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload), encoding="utf-8")

    print(f"Generated {len(conversations)} conversations / {total_reqs} requests -> {out}")
    print(f"Long doc pool={len(long_bodies)}, Short ShareGPT pool={len(short_pool)}, Turn dist={turn_dist}")
    by_ph = collections.defaultdict(lambda: {"long": 0, "short": 0, "reqs": 0})
    for c in conversations:
        by_ph[c["phase"]][c["kind"]] += 1
        by_ph[c["phase"]]["reqs"] += len(c["inputs"])
    for ph, st in by_ph.items():
        tot = st["long"] + st["short"]
        print(f"  {ph}: long={st['long']} ({st['long']/tot*100:.1f}%), short={st['short']} ({st['short']/tot*100:.1f}%), reqs={st['reqs']}")


if __name__ == "__main__":
    main()
