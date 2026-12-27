"""Test one-layer expert prefetch and fit a static placement on a loop-2 route trace."""
import argparse
from pathlib import Path

import numpy as np

from layout import allocate
from replay import ORDER, SIZE, batches


def simulate(prompt, decode, slots, probe=False):
    score = np.zeros((40, 256), dtype=np.float32)
    resident = np.arange(256) < np.asarray(slots)[:, None]
    for batch in prompt:
        for layer, rows in batch["ids"].items():
            physical = layer if layer < 40 else layer - 28
            hits = np.bincount(rows.ravel(), minlength=256)
            score[physical] = 0.25 * score[physical] + 1.5 * hits * (64 / len(rows))

    fills = np.zeros((len(decode), 40), dtype=np.int64)
    # Keep speculative candidates out of the cache to measure precision without pollution.
    history = [{} for _ in ORDER]
    attempts = np.zeros((3, 2), dtype=np.int64)
    for t, batch in enumerate(decode):
        previous = None
        for layer, rows in batch["ids"].items():
            physical = layer if layer < 40 else layer - 28
            priority, live = score[physical], resident[physical]
            if probe and previous is not None:
                table = history[layer]
                keys = [row[:3].tobytes() for row in previous]
                candidates = [set(), set(), set()]
                candidates[0].add(int(np.argmax(np.where(live, -1, priority))))
                for key, row in zip(keys, previous):
                    if key in table:
                        old, future = table[key]
                        cold = [e for e in future if not live[e]]
                        candidates[1].update(cold)
                        if set(old) == set(row):
                            candidates[2].update(cold)

            hits = np.bincount(rows.ravel(), minlength=256)
            missing = np.flatnonzero((hits > 0) & ~live)
            if probe and previous is not None:
                for i, choice in enumerate(candidates):
                    if choice:
                        expert = max(choice, key=lambda e: (priority[e], -int(e)))
                        attempts[i, int(hits[expert] > 0)] += 1
                table.update(zip(keys, zip(previous, rows)))
            previous = rows
            fills[t, physical] += len(missing)
            priority[:] = 0.8649 * priority + 1.93 * hits
            if len(missing):
                # Approximate CUDA slot-order tie breaks with expert ID order.
                victims = np.argsort(np.where(live & (hits == 0), priority, np.inf), kind="stable")
                live[victims[:len(missing)]] = False
                live[missing] = True
    return fills, attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--budget", type=int, choices=(160, 192), required=True)
    parser.add_argument("--train", type=int, default=350)
    parser.add_argument("--prompt-tokens", type=int, default=122083)
    args = parser.parse_args()
    data = list(batches(args.trace))
    start = next((i for i, b in enumerate(data) if b["n"] > 8), len(data))
    split = next((i for i in range(start, len(data)) if data[i]["n"] == 8), len(data))
    prompt, decode = data[start:split], data[split:]
    if not 0 < args.train < len(decode) or sum(b["n"] for b in prompt) != args.prompt_tokens:
        parser.error("expected a complete prompt and verifier rounds after training")
    if any(list(b["ids"]) not in (list(range(40)), ORDER) for b in prompt):
        parser.error("unexpected prefill layer order")
    if any(list(b["ids"]) != ORDER or not 1 <= b["n"] <= 8 or
           any(len(rows) != b["n"] for rows in b["ids"].values()) for b in decode):
        parser.error("expected loop-2 verifier rounds")
    slots = args.budget + 32
    base, attempts = simulate(prompt, decode, np.full(40, slots), True)
    layout = allocate(base[:args.train].sum(axis=0), slots)
    tuned, _ = simulate(prompt, decode, layout)
    print("Total demand fills:", base.sum())
    for name, (wrong, right) in zip(("Highest score", "Top three", "Top three and same set"), attempts):
        print(f"{name}: {right} useful of {wrong + right} one-layer predictions")
    for name, values in (("Uniform", base), ("Profiled", tuned)):
        print(f"{name} held-out MiB per GPU: {values[args.train:].sum(axis=0) @ SIZE / 2**20:.2f}")
    print(",".join(map(str, layout)))


if __name__ == "__main__":
    main()
