#!/usr/bin/env python3
"""Check L40 reuse on a dedicated fresh Muse server with -np 1 --cache-prompt -b 2048."""

import argparse
import hashlib
import json
import time
import urllib.request


def prompt(count, order, first):
    records = {
        int(count * 0.12): f"ALPHA={first}",
        int(count * 0.48): "BETA=CobaltWren892",
        int(count * 0.82): "GAMMA=AmberPike534",
    }
    notes = []
    for i in range(count):
        note = (
            f"Design review note {i+1:04d}, revision {(i*17)%31+1}. "
            f"Module queue_{i%19} coordinates worker_{i%12+1} with cap {64*(i%7+1)} in sector {i%9+1}. "
            "Validate producer and consumer memory ordering independently before publishing a slot. "
            "During shutdown drain all published items and emit read-only diagnostics. "
            "Cover empty transition, full transition, wraparound, and restart recovery."
        )
        if i in records:
            note += f" Record validation token {records[i]}."
        notes.append(note)
    question = f"Output the exact values of {order} from the notes above, one per line. Nothing else."
    return "\n\n".join(["Read these engineering review notes carefully.", *notes, question])


def run(args, name, order, first="CedarLynx417", cache=True):
    body = {
        "messages": [{"role": "user", "content": prompt(args.blocks, order, first)}],
        "max_tokens": 2048, "temperature": 0, "cache_prompt": cache,
    }
    request = urllib.request.Request(args.url.rstrip("/") + "/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=900) as response:
        result = json.load(response)
    choice = result["choices"][0]
    message = choice["message"]
    timings = result["timings"]
    digest = hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()[:16]
    print(json.dumps(dict(case=name, wall_s=round(time.perf_counter() - start, 2), digest=digest, **timings)), flush=True)
    values = {"ALPHA": first, "BETA": "CobaltWren892", "GAMMA": "AmberPike534"}
    content = message.get("content") or ""
    expected = [values[key] for key in order.replace("and ", "").split(", ")]
    if choice["finish_reason"] != "stop" or any(value not in content for value in expected):
        raise RuntimeError(f"{name} failed retrieval: {content!r}")
    positions = [content.index(value) for value in expected]
    if positions != sorted(positions) or (first != "CedarLynx417" and "CedarLynx417" in content):
        raise RuntimeError(f"{name} returned stale or misordered values: {content!r}")
    return timings["cache_n"], message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--blocks", type=int, default=380)
    args = parser.parse_args()
    original = "ALPHA, BETA, and GAMMA"
    changed = "GAMMA, BETA, and ALPHA"
    run(args, "seed", original)
    reused, warm = run(args, "followup", changed)
    invalidated, _ = run(args, "edit", original, first="EmeraldHorse615")
    cold_count, cold = run(args, "control", changed, cache=False)
    if reused <= 0 or invalidated or cold_count or warm != cold:
        raise RuntimeError("check reuse counts and message hashes above")


if __name__ == "__main__":
    main()
