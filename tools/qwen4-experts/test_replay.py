import contextlib
import io
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from replay import ORDER, hot, records, replay, reuse_spares
from layout import allocate, cost
from lookahead import simulate


class ReplayTest(unittest.TestCase):
    def test_causal_lookahead(self):
        # The middle batch forces eviction so the last batch can use the first prediction.
        anchor = np.arange(8, dtype=np.uint8)[None, :]
        match = {"ids": {0: anchor, 1: anchor + 8}}
        other = {"ids": {0: anchor + 1, 1: anchor}}
        fills, attempts = simulate([], [match, other, match], np.full(40, 8), True)
        np.testing.assert_array_equal(fills[:, 1], [8, 8, 8])
        np.testing.assert_array_equal(attempts[1:], [[0, 1], [0, 1]])
        control, _ = simulate([], [match, other, match], np.full(40, 8))
        np.testing.assert_array_equal(fills, control)

    def test_layer_layout(self):
        for slots in (192, 224):
            uniform = np.full(40, slots)
            np.testing.assert_array_equal(allocate(np.ones(40), slots), uniform)
            for fills in (np.arange(40), np.eye(40)[0], np.arange(40)[::-1]):
                result = allocate(fills, slots)
                self.assertTrue(((result >= 160) & (result <= 252)).all())
                self.assertLessEqual(cost(result), cost(uniform))
                self.assertGreater(result[fills.argmax()], result[fills.argmin()])

    def test_invalid_layout_input(self):
        for fills in (np.zeros(40), np.ones(39), np.full(40, -1), np.full(40, np.nan)):
            with self.assertRaises(ValueError):
                allocate(fills, 192)
        with self.assertRaises(ValueError):
            allocate(np.ones(40), 256)

    def test_spare_leases(self):
        free = [[-1]*3 for _ in range(40)]
        free[12] = [200, 201, 202]
        old = np.zeros((40, 256), dtype=bool)
        old[:, 0] = True
        active = np.zeros((56, 256), dtype=bool)
        active[ORDER.index(12), [100, 200]] = True
        active[ORDER.index(40), [100, 201]] = True
        # Reserve 200 before overwriting 201. Pass two can reuse 100 but must reload 201.
        after = old.copy()
        after[12, [0, 100]] = [False, True]
        sent = reuse_spares(free, old, active, after)
        self.assertEqual(np.flatnonzero(sent[12]).tolist(), [100, 201])
        self.assertEqual(free[12], [0, 200, 201])
        active[ORDER.index(40), 203] = True
        with self.assertRaisesRegex(ValueError, "spare budget"):
            reuse_spares(free, old, active, after)

    def test_route_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"trace"
            p.write_bytes(struct.pack("<II", 0x8000000d, 8) + bytes(8192) +
                          struct.pack("<II", 40, 1) + bytes(range(8)))
            tap, route = records(p)
            self.assertEqual(tap[0], 13)
            self.assertEqual(route[0], 40)
            self.assertEqual(route[2].tolist(), [list(range(8))])
            p.write_bytes(struct.pack("<II", 12, 1) + bytes(8))
            with self.assertRaises(ValueError):
                list(records(p))

    def test_admit_without_duplicate_transfers(self):
        # Start with 0..127. One shared miss in both passes and one second-pass-only miss.
        prior = np.full((40, 256), 1/256, dtype=np.float32)
        ids = {l: np.arange(8, dtype=np.uint8)[None, :] for l in ORDER}
        ids[12][0, 0] = 200
        ids[40][0, :2] = [200, 201]
        buf = io.BytesIO()
        with contextlib.redirect_stdout(io.StringIO()):
            replay([{"ids": ids}]*2, prior, {}, 128, buf)
        masks = np.unpackbits(np.frombuffer(buf.getvalue(), "u1"), bitorder="little").reshape(2, 3, 40, 256)
        np.testing.assert_array_equal(masks[0, 0], hot(prior, 128))
        self.assertEqual(masks[0, 1].sum(), 2)
        self.assertEqual(masks[0, 1, 12, 200:202].sum(), 2)
        np.testing.assert_array_equal(masks[0, 2], masks[1, 0])
        self.assertEqual(masks[1, 1].sum(), 0)
        self.assertTrue((masks[:, 2].sum(axis=2) == 128).all())


if __name__ == "__main__":
    unittest.main()
