"""Replay Qwen4-35B-A3B loop-2 expert routes. Requires NumPy and the predictor tool."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

ORDER = list(range(28)) + list(range(40, 56)) + list(range(28, 40))
# UD-Q4_K_XL gate/up and down block sizes. Each rank owns half of each projection.
GATE_UP = np.array([144]*24 + [176]*16) * 4096
DOWN = np.array([176]*16 + [210]*24) * 2048
SIZE = GATE_UP + DOWN


def records(path):
    data = path.read_bytes()
    pos = 0
    while pos < len(data):
        layer, n = struct.unpack_from("<II", data, pos)
        pos += 8
        if not 0 < n <= 65536:
            raise ValueError("invalid batch size")
        if layer >> 31:
            row = np.frombuffer(data, "<f4", 2048, pos)
            if not np.isfinite(row).all():
                raise ValueError("non-finite hidden tap")
            yield layer & 0x7fffffff, n, None, row
            pos += 8192
        else:
            ids = np.frombuffer(data, "u1", n*8, pos).reshape(n, 8)
            if not (np.diff(np.sort(ids, axis=1), axis=1) > 0).all():
                raise ValueError("duplicate top-k ID")
            yield layer, n, ids, None
            pos += n*8


def batches(path):
    batch = None
    for layer, n, ids, hidden in records(path):
        if layer == 0:
            if batch:
                yield batch
            batch = {"n": n, "taps": {}, "ids": {}, "accepted": 0}
        if batch is None:
            continue
        if hidden is not None:
            batch["taps"][layer] = hidden
        elif layer == 56:
            batch["accepted"] += n
        else:
            if layer in batch["ids"]:
                raise ValueError("duplicate layer")
            batch["ids"][layer] = ids
    if batch:
        yield batch


def update(maps, table, count, prompt):
    for layer in range(40):
        rows = table[layer][:count]
        ids = rows.ravel()
        hits = np.bincount(ids, minlength=256)
        if prompt:
            maps[2:4, layer] += hits
        else:
            maps[5, layer] += hits
        for i, half in ((0, 64), (1, 512), (6, 32), (7, 8)):
            if prompt and i >= 6:
                continue
            maps[i, layer] *= 0.5**(len(rows)/half)
            w = np.exp2(-np.arange(len(rows)-1, -1, -1)/half)
            maps[i, layer] += np.bincount(ids, weights=w.repeat(8), minlength=256)


def predict(args, prompt, decode):
    maps = np.zeros((8, 40, 256), dtype="<f4")
    for b in prompt:
        update(maps, b["ids"], b["n"], True)
    with tempfile.TemporaryDirectory() as tmp:
        features = Path(tmp)/"features.bin"
        predictions = Path(tmp)/"predictions.bin"
        t = 0
        due = 0
        epochs = []
        with features.open("wb") as f:
            for i, b in enumerate(decode[:-1]):
                accepted = b["accepted"]
                if not 1 <= accepted <= b["n"]:
                    raise ValueError("expected deferred MTP catch-up after each verifier")
                if t >= due:
                    # Predict after this round, starting with its known anchor. Apply no earlier than next round.
                    anchor = maps.copy()
                    update(anchor, b["ids"], 1, False)
                    f.write(struct.pack("<i", t+1))
                    anchor.tofile(f)
                    for layer in (13, 26):
                        b["taps"][layer].tofile(f)
                    epochs.append(i+1)
                    due = t + 16
                update(maps, b["ids"], accepted, False)
                t += accepted
        subprocess.run([args.tool, "--replay", args.predictor, features, predictions], check=True)
        result = np.fromfile(predictions, dtype="<f4").reshape(-1, 40, 256)
        if len(result) != 1 + 2*len(epochs) or not np.isfinite(result).all() or not np.allclose(result.sum(2), 1):
            raise ValueError("invalid prediction output")
        return result[0], dict(zip(epochs, result[1:].reshape(-1, 2, 40, 256)))


def hot(scores, k):
    mask = np.zeros_like(scores, dtype=bool)
    np.put_along_axis(mask, np.argsort(-scores, axis=-1, kind="stable")[..., :k], True, axis=-1)
    return mask


def histogram(b, order):
    return np.array([np.bincount(b["ids"][i].ravel(), minlength=256) for i in order], dtype=np.int32)


def reuse_spares(free, old, active, resident):
    # Lease first-pass hits before selecting victims. Keep leases until both passes finish.
    leased = old.copy()
    transfers = np.zeros_like(old)
    for i, virtual in enumerate(ORDER):
        layer = virtual if virtual < 40 else virtual - 28
        demand = np.flatnonzero(active[i] & ~leased[layer])
        slots = free[layer]
        if len(demand) > len(slots):
            raise ValueError("spare budget exceeded at virtual layer %d" % virtual)
        for e in demand:
            if e in slots:
                slots.remove(e)
            else:
                transfers[layer, e] = True
        del slots[:int(transfers[layer, demand].sum())]
        leased[layer, demand] = True
    if (resident & ~leased).any():
        raise ValueError("admission needs unavailable expert")
    for layer, e in zip(*np.nonzero(leased & ~resident)):
        free[layer].append(e)
    return transfers


def replay(decode, prior, forecasts, k, schedule=None, spares=0):
    counts = np.stack([histogram(b, ORDER) for b in decode])
    active = counts != 0
    total = counts.sum()
    merged = counts[:, :40].copy()
    merged[:, 28:40] = counts[:, 44:56]
    merged[:, 12:28] = counts[:, 12:28] + counts[:, 28:44]
    overlap = active[:, 12:28] & active[:, 28:44]
    print("Second-pass distinct experts also in first pass: %.2f%%" % (100*overlap.sum()/active[:, 28:44].sum()))
    print("Decode distinct physical experts:", np.count_nonzero(merged.sum(0)))
    print("Fixed slots/layer %d, resident GiB/rank %.3f" % (k, k*SIZE.sum()/2**30))
    print("Policy                     hit%  cold MiB/rank/round  refill MiB/rank/round   p95 total MiB")
    free = [[-1]*spares for _ in range(40)]
    uploads = []
    lost = 0
    for mode in ("static", "recent", "predict128", "predict512", "predict128 capped", "admit recent", "admit hybrid", "oracle fixed"):
        resident = hot(merged.sum(0) if mode == "oracle fixed" else prior, k)
        score = prior.copy()
        hits = 0
        prediction = prior
        misses, updates = [], []
        for i, batch in enumerate(merged):
            old = resident
            cold = (batch > 0) & ~old
            if mode == "recent" and i in forecasts:
                resident = hot(score, k)
            elif mode.startswith("predict") and i in forecasts:
                score = forecasts[i][int(mode == "predict512")]
                resident = hot(score, k)
                if mode.endswith("capped"):
                    # Limit churn to the 32 most profitable in-layer exchanges per prediction.
                    take = np.argsort(-np.where(resident & ~old, score, -np.inf), axis=1)[:, :32]
                    drop = np.argsort(np.where(old & ~resident, score, np.inf), axis=1)[:, :32]
                    gain = np.take_along_axis(score, take, 1) - np.take_along_axis(score, drop, 1)
                    gain[~np.take_along_axis(resident & ~old, take, 1)] = 0
                    l, j = np.unravel_index(np.argsort(-gain.ravel())[:32], gain.shape)
                    good = gain[l, j] > 0
                    l, j = l[good], j[good]
                    resident = old.copy()
                    resident[l, take[l, j]] = True
                    resident[l, drop[l, j]] = False
            if mode == "recent":
                score = score * 0.93 + batch/64
            if mode.startswith("admit"):
                # Keep only experts already present or fetched on demand. A miss can become resident by
                # swapping its scratch-slot index with the victim, without another host transfer.
                hits += (old * batch).sum()
                misses.append(cold.sum(1) @ SIZE / 2**20)
                updates.append(0)
                score = score * 0.93 + batch/64
                if i in forecasts:
                    prediction = forecasts[i][0]
                rank = score if mode == "admit recent" else score + 8*prediction
                resident = hot(np.where(old | cold, rank, -np.inf), k)
                if spares and mode == "admit hybrid":
                    sent = reuse_spares(free, old, active[i], resident)
                    uploads.append(sent.sum(1))
                    lost += (sent * batch).sum()
                if schedule and mode == "admit hybrid":
                    for mask in (old, cold, resident):
                        schedule.write(np.packbits(mask, bitorder="little").tobytes())
                continue
            hits += (resident * batch).sum()
            # One upload for repeated rows and passes. Assumes enough temporary space for all misses in a round.
            misses.append(((batch > 0) & ~resident).sum(1) @ SIZE / 2**20)
            updates.append((resident & ~old).sum(1) @ SIZE / 2**20)
        print("%-23s %7.2f %17.2f %22.2f %19.2f" %
              (mode, 100*hits/total, np.mean(misses), np.mean(updates), np.percentile(np.add(misses, updates), 95)))
    if uploads:
        transfers = np.array(uploads)
        mib = transfers @ SIZE / 2**20
        print("Hybrid + %d spares in pass order: %.2f%% hits, %.2f MiB/rank/round, p95 %.2f MiB, %.2f layers with uploads/round" %
              (spares, 100*(1-lost/total), mib.mean(), np.percentile(mib, 95), (transfers > 0).sum(1).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("predictor")
    parser.add_argument("--tool", default="llama-moe-predictor-check")
    parser.add_argument("--slots", type=int, default=[128], nargs="+")
    parser.add_argument("--spares", type=int, default=0, help="simulate spare reuse in router order for hybrid admission")
    parser.add_argument("--prompt-tokens", type=int, default=122083)
    parser.add_argument("--schedule", type=Path, help="emit hybrid cache transitions for dual-rank transfer replay")
    args = parser.parse_args()
    if not 0 <= args.spares <= 256:
        parser.error("spares must be in 0..256")
    data = list(batches(Path(args.trace)))
    start = next(i for i, b in enumerate(data) if b["n"] > 8)
    split = next(i for i in range(start, len(data)) if data[i]["n"] == 8)
    prompt, decode = data[start:split], data[split:]
    if sum(b["n"] for b in prompt) != args.prompt_tokens:
        raise ValueError("incomplete prompt")
    for b in prompt + decode:
        if sorted(b["ids"]) not in (list(range(40)), list(range(56))):
            raise ValueError("incomplete target layer set")
        if set(b["taps"]) != {13, 26}:
            raise ValueError("missing predictor tap")
    for b in decode:
        if list(b["ids"]) != ORDER or any(len(ids) != b["n"] for ids in b["ids"].values()):
            raise ValueError("expected loop-2 verifier")
    print("Prompt batches:", len(prompt), "verifier rounds:", len(decode))
    pp = sum(histogram(b, range(40)) for b in prompt)
    print("Prefill unique first-pass experts:", np.count_nonzero(pp))
    prior, forecasts = predict(args, prompt, decode)
    for k in args.slots:
        if not 1 <= k <= 256:
            parser.error("slots must be in 1..256")
        if args.schedule:
            if len(args.slots) != 1:
                parser.error("schedule requires one slot count")
            with args.schedule.open("xb") as f:
                f.write(struct.pack("<4sII", b"Q4EC", k, len(decode)))
                replay(decode, prior, forecasts, k, f, args.spares)
        else:
            replay(decode, prior, forecasts, k, spares=args.spares)


if __name__ == "__main__":
    main()
