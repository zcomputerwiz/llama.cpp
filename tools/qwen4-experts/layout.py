"""Allocate Qwen4 expert slots from a uniform cache run's cumulative CUDA0 counters."""
import argparse
import re
from pathlib import Path

import numpy as np

from replay import DOWN, GATE_UP, SIZE


def cost(slots):
    tail = 256 - slots
    return slots @ SIZE + (tail * GATE_UP).max() + (tail * DOWN).max()


def allocate(fills, slots):
    fills = np.asarray(fills, dtype=float)
    if fills.shape != (40,) or not np.isfinite(fills).all() or fills.min() < 0 or fills.max() == 0:
        raise ValueError("expected 40 nonnegative layer counts and at least one fill")
    if slots not in (192, 224):
        raise ValueError("expected 192 or 224 actual slots")
    budget = cost(np.full(40, slots))
    # Misses were roughly proportional to the square of the nonresident count.
    # Equalize the estimated marginal savings per byte, including staging in the budget.
    weights = np.maximum(fills, 0.5)
    lo, hi = 0, 256 * weights.max()

    def layout(scale):
        return np.clip(256 - scale / weights, slots - 32, min(slots + 32, 252)).astype(int)

    for _ in range(48):
        mid = (lo + hi) / 2
        if cost(layout(mid)) > budget:
            lo = mid
        else:
            hi = mid
    return layout(hi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--skip", type=int, default=0, help="exclude the first N requests, e.g. warmup")
    args = parser.parse_args()
    log = args.log.read_text(errors="replace")
    sizes = re.findall(r"CUDA0 expert cache: 40 layers, (192|224) slots", log)
    counts = re.findall(r"CUDA0 expert layer fills: ([0-9,]+)", log)
    if len(sizes) != 1 or "CUDA0 expert layout:" in log or not 0 <= args.skip < len(counts):
        parser.error("use one uniform server log with stats and at least one unskipped response")
    last = np.array(counts[-1].split(","), dtype=np.int64)
    if args.skip:
        last -= np.array(counts[args.skip - 1].split(","), dtype=np.int64)
    print(",".join(map(str, allocate(last, int(sizes[0])))))


if __name__ == "__main__":
    main()
