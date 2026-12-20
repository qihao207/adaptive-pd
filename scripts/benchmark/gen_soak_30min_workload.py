#!/usr/bin/env python3
"""Generate a 30-minute (1800s) random Decode/Prefill/Mixed phase-shift soak workload.

Targets:
- Duration: 1800s (30 minutes of arrival stream)
- Requests: >= 20,000 (~22,000-23,500 across 2 turns/conv)
- Regimes: Decode-heavy, Prefill-heavy, Mixed-Decode, Mixed-Prefill randomly varying
- Topology transitions: >= 34 cross-threshold regime flips (ensuring >= 30 actual switches)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random


def build_soak_workload(
    base_workload: Path,
    out_path: Path,
    *,
    total_sec: float = 1800.0,
    num_phases: int = 40,
    seed: int = 2026121330,
    turns_per_conv: int = 2,
) -> None:
    src = json.loads(base_workload.read_text(encoding="utf-8"))
    short_pool = src["short"]
    long_pool = src["long"]
    rng = random.Random(seed)

    # Generate 40 random-duration phases (~40-50s each, scaled exactly to total_sec).
    # Alternate high-I/O vs low-I/O regimes with random pure vs mixed flavor so that:
    #   - Every adjacent boundary flips across the 1P_2D <-> 2P_1D I/O threshold (39 flips)
    #   - Includes Decode-heavy, Prefill-heavy, and Mixed (decode-biased & prefill-biased)
    raw_durs = [rng.uniform(38.0, 52.0) for _ in range(num_phases)]
    scale = total_sec / sum(raw_durs)
    durs = [d * scale for d in raw_durs]

    # Build phase specs: start on low-I/O (1P_2D friendly) then alternate low <-> high
    # Randomly inject occasional 2-step same-side mixed phase while keeping >= 35 flips.
    # With 40 phases and 37 flips (3 random same-side mixed holdovers), we get rich variety
    # AND guaranteed >= 34 real switches even under cooldown/hysteresis.
    holdover_indices = set(rng.sample(range(4, num_phases - 2), 3))
    side = 0  # 0 = decode-side (low I/O), 1 = prefill-side (high I/O)
    phase_plan = []
    t_cur = 0.0
    flips = 0
    for idx, dur in enumerate(durs):
        if idx > 0:
            if idx not in holdover_indices:
                side = 1 - side
                flips += 1
        # Choose pure vs mixed within side
        if side == 0:
            # 65% pure decode, 35% mixed (decode-biased: 80% short / 20% long)
            if idx == 0 or rng.random() < 0.65:
                kind_mode = "decode"
                qps = round(rng.uniform(6.0, 6.7), 2)
                long_prob = 0.0
            else:
                kind_mode = "mixed_decode"
                qps = round(rng.uniform(6.0, 6.6), 2)
                long_prob = round(rng.uniform(0.15, 0.25), 2)
        else:
            # 65% pure prefill, 35% mixed (prefill-biased: 78-88% long / 12-22% short)
            if rng.random() < 0.65:
                kind_mode = "prefill"
                qps = round(rng.uniform(5.7, 6.4), 2)
                long_prob = 1.0
            else:
                kind_mode = "mixed_prefill"
                qps = round(rng.uniform(5.8, 6.4), 2)
                long_prob = round(rng.uniform(0.78, 0.88), 2)

        phase_name = f"p{idx+1:02d}_{kind_mode}"
        phase_plan.append({
            "phase": phase_name,
            "mode": kind_mode,
            "side": "decode" if side == 0 else "prefill",
            "t_start": round(t_cur, 2),
            "duration_s": round(dur, 2),
            "conv_qps": qps,
            "long_prob": long_prob,
        })
        t_cur += dur

    conversations = []
    conv_idx = 0
    for spec in phase_plan:
        t = spec["t_start"]
        t_end = spec["t_start"] + spec["duration_s"]
        qps = spec["conv_qps"]
        long_prob = spec["long_prob"]
        while True:
            t += rng.expovariate(qps)
            if t >= t_end or t >= total_sec:
                break
            is_long = rng.random() < long_prob
            kind = "long" if is_long else "short"
            pool = long_pool if is_long else short_pool
            max_toks = 128 if is_long else 384
            base = pool[(conv_idx + rng.randint(0, len(pool) - 1)) % len(pool)]
            inputs = []
            for t_i in range(turns_per_conv):
                raw_in = base["inputs"][t_i % len(base["inputs"])]
                if t_i == 0:
                    raw_in = f"[Soak-{conv_idx:05d}] {raw_in}"
                inputs.append(raw_in)
            conversations.append({
                "id": f"{spec['phase']}-{conv_idx:05d}",
                "phase": spec["phase"],
                "kind": kind,
                "arrival_s": round(t, 4),
                "max_tokens": max_toks,
                "inputs": inputs,
            })
            conv_idx += 1

    payload = {
        "seed": seed,
        "total_sec": total_sec,
        "num_phases": num_phases,
        "planned_regime_flips": flips,
        "turns_per_conv": turns_per_conv,
        "phase_plan": phase_plan,
        "conversations": conversations,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")

    mode_counts: dict[str, int] = {}
    kind_counts = {"short": 0, "long": 0}
    for sp in phase_plan:
        mode_counts[sp["mode"]] = mode_counts.get(sp["mode"], 0) + 1
    for c in conversations:
        kind_counts[c["kind"]] += 1

    print(
        f"Generated soak workload: {len(conversations)} convs "
        f"({len(conversations) * turns_per_conv} reqs), "
        f"max_arrival={conversations[-1]['arrival_s']:.1f}s, "
        f"phases={num_phases}, planned_flips={flips}, "
        f"modes={mode_counts}, kinds={kind_counts} -> {out_path}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--total-sec", type=float, default=1800.0)
    ap.add_argument("--num-phases", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026121330)
    args = ap.parse_args()
    build_soak_workload(
        args.base,
        args.out,
        total_sec=args.total_sec,
        num_phases=args.num_phases,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

